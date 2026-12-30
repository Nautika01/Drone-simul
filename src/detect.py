#!/usr/bin/env python3
"""시뮬레이션 카메라 영상에서 객체를 탐지·추적하고, 물체 단위 이벤트로 기록한다.

같은 물체는 프레임마다 따로 기록하지 않고 추적으로 묶어 '이벤트 한 건'으로 만든다.
물체가 화면에서 사라지면 이벤트를 닫으면서 상태를 정한다.
  - confirmed : 확정 (초록)
  - review    : 담당자 검토 필요 (주황) - 이유는 events.jsonl 의 reasons 참고
  - noise     : 잠깐 스친 약한 탐지 (전달 대상 아님)
이벤트는 물체가 사라진 뒤에 닫히므로, 그 전에 물체가 1초 안에 10번 잡히는 즉시 '알림'을 먼저 낸다.

시뮬레이션에 정답 센서가 켜져 있으면(기본) 탐지 결과를 정답과 비교해 채점도 한다.
  - 정탐: 정답 물체를 맞게 탐지 / 미탐: 보이는데 못 잡음 / 오탐: 정답에 없는 것을 탐지

출력 (runs/<시작시각>/):
  - events.jsonl : 물체 한 개당 한 줄 (담당자에게 넘길 단위)
  - alerts.jsonl, alerts/ : 물체를 처음 포착한 순간의 빠른 알림과 그 장면
  - frames.jsonl : 프레임별 원본 탐지 기록 (분석용)
  - truth.jsonl  : 프레임별 채점 결과 (정답 센서가 있을 때)
  - objects.json : 이 실행에 쓴 물체 설정 사본 (거리 분석 src/range_report.py 가 읽는다)
  - drift.jsonl  : 10초 구간별 환경 판정 (모델의 기준이 baselines/ 에 있을 때. src/drift.py 참고)
  - review/, confirmed/ : 각 이벤트에서 신뢰도가 가장 높았던 순간의 이미지
  - missed/, false_alarm/ : 미탐·오탐 장면 이미지 (정답 센서가 있을 때)

사용 예:
  python3 src/detect.py
  python3 src/detect.py --conf-high 0.7 --no-show
  python3 src/detect.py --fly                  # 자동 비행을 함께 시작하고, 비행이 끝나면 자동 종료
  python3 src/detect.py --fly --save-dataset sim   # 비행하며 학습 데이터도 저장
  python3 src/detect.py --model models/sim/weights/best.pt --fly   # 학습한 모델로 같은 경로 평가
  python3 src/detect.py --source 영상.mp4      # 시뮬 대신 영상 파일로 시험
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from drift import LEVEL_KO, Monitor, baseline_name, baseline_path, describe, load_profile
from events import Rules, TrackAggregator, suppress_contained
from gz_camera import run_and_exit
from ranges import angles_from_pixel
from truth import CONFIG as OBJECTS_CONFIG
from truth import TruthStats, group_names, load_objects, match_frame

GREEN, ORANGE, GRAY = (60, 200, 60), (0, 150, 255), (160, 160, 160)
RED, MAGENTA, CYAN = (40, 40, 230), (200, 60, 200), (200, 200, 0)
STATUS_KO = {"confirmed": "확정", "review": "검토", "noise": "노이즈"}
FP_KIND_KO = {"duplicate": "중복", "wrong_class": "종류 틀림", "background": "배경"}
REPO = Path(__file__).resolve().parents[1]


class VideoSource:
    """영상 파일을 카메라처럼 읽는다 (시뮬 없이 시험할 때 사용)."""

    def __init__(self, path: str):
        self.topic = path
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise SystemExit(f"영상을 열 수 없습니다: {path}")
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.ended = False

    def read(self, last_count: int = 0, timeout: float = 5.0):
        ok, frame = self._cap.read()
        if not ok:
            self.ended = True
            return None, 0.0, last_count
        count = last_count + 1
        return frame, count / self._fps, count


class FileTruth:
    """파일에 저장된 정답을 읽는다 (시험·재현용). 한 줄 형식: {"t": 초, "boxes": [{"label", "box"}]}"""

    def __init__(self, path: str):
        self.topic = path
        self._items = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        self.received = len(self._items)

    def nearest(self, sim_t: float, tolerance: float = 0.11):
        if not self._items:
            return None, float("inf")
        item = min(self._items, key=lambda it: abs(it["t"] - sim_t))
        dt = abs(item["t"] - sim_t)
        return (item["boxes"] if dt <= tolerance else None), dt


class Sampler:
    """미탐·오탐 장면 이미지를 너무 많이 쌓지 않도록 같은 대상은 일정 간격으로만 저장한다."""

    def __init__(self, run_dir: Path, interval: float, limit: int = 200):
        self.run_dir, self.interval, self.limit = run_dir, interval, limit
        self._last: dict[tuple, float] = {}
        self.saved = 0

    def save(self, folder: str, key, sim_t: float, frame, box, text: str, color) -> None:
        last = self._last.get((folder, key))
        if self.saved >= self.limit or (last is not None and 0 <= sim_t - last < self.interval):
            return
        self._last[(folder, key)] = sim_t
        self.saved += 1
        img = frame.copy()
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        cv2.putText(img, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        out_dir = self.run_dir / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"t{sim_t:08.1f}_{key}.jpg"), img)


def save_event_image(event: dict, run_dir: Path) -> str | None:
    """이벤트의 대표 이미지를 저장하고 경로를 돌려준다."""
    frame = event.pop("_payload", None)
    if frame is None or event["status"] == "noise":
        return None
    x1, y1, x2, y2 = event["best_box"]
    color = GREEN if event["status"] == "confirmed" else ORANGE
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    label = f"#{event['event_id']} {event['class']} {event['max_conf']:.2f}"
    cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    out_dir = run_dir / event["status"]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"event_{event['event_id']:04d}_{event['class']}.jpg"
    cv2.imwrite(str(path), frame)
    return str(path)


def open_truth(args):
    """정답 소스를 연다. 쓸 수 없으면 None."""
    if args.no_truth:
        return None
    if args.truth_file:
        return FileTruth(args.truth_file)
    if args.source:
        return None
    from gz_camera import GtBoxes, find_truth_topic
    topic = find_truth_topic()
    for _ in range(10):   # 카메라보다 정답 센서가 조금 늦게 뜨는 경우가 있어 잠깐 기다려 본다
        if topic is not None:
            break
        time.sleep(0.5)
        topic = find_truth_topic()
    if topic is None:
        print("정답 센서 없음 -> 정답 비교는 생략합니다 (시뮬을 GT=0 으로 켰거나 예전 방식으로 실행한 경우)")
        return None
    return GtBoxes(topic)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", help="카메라 토픽 (생략하면 자동 탐색)")
    ap.add_argument("--source", help="시뮬 대신 사용할 영상 파일 경로")
    ap.add_argument("--model", default="yolov8n.pt", help="Ultralytics 모델 이름 또는 가중치 경로")
    ap.add_argument("--tracker", default=str(REPO / "config" / "tracker.yaml"),
                    help="추적기 설정 파일 (기본: config/tracker.yaml. Ultralytics 의 botsort.yaml, bytetrack.yaml 도 된다)")
    ap.add_argument("--classes", default="auto",
                    help="대상 클래스 이름(쉼표 구분). auto=물체 배치 파일의 groups 에 있는 것, all=전부")
    ap.add_argument("--conf-low", type=float, default=0.25, help="이 값 미만 탐지는 버림")
    ap.add_argument("--conf-high", type=float, default=0.60, help="확정 기준 신뢰도")
    ap.add_argument("--min-frames", type=int, default=5, help="이보다 적게 보인 물체는 short_track")
    ap.add_argument("--timeout", type=float, default=6.0, help="이 시간(초) 안 보이면 이벤트 종료")
    ap.add_argument("--merge-contained", type=float, default=0.9,
                    help="다른 박스에 이 비율 이상 포함된 같은 종류의 약한 탐지를 버림 (0=끔)")
    ap.add_argument("--max-fps", type=float, default=15.0, help="초당 처리 프레임 상한 (0=제한 없음)")
    ap.add_argument("--imgsz", type=int, help="모델에 넣을 사진 크기 (생략하면 학습할 때의 크기). 작은 표적이 많으면 1280")
    ap.add_argument("--max-box", type=float, default=0.3,
                    help="가로나 세로가 화면의 이 비율보다 큰 탐지는 버림 (1=끔). 풍경 전체를 비행기로 보는 오탐을 막는다")
    ap.add_argument("--no-truth", action="store_true", help="정답 비교를 하지 않음")
    ap.add_argument("--truth-file", help="정답 센서 대신 파일에서 정답을 읽음 (시험용)")
    ap.add_argument("--iou", type=float, default=0.3, help="탐지와 정답을 같은 물체로 볼 최소 겹침 비율")
    ap.add_argument("--truth-tolerance", type=float, default=0.02,
                    help="영상과 정답의 시각 차이 허용치(초). 넘는 프레임은 채점하지 않음")
    ap.add_argument("--truth-wait", type=float, default=0.5,
                    help="정답이 영상보다 늦게 도착할 때 기다려 줄 최대 시간(실제 초). 0=기다리지 않음")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="이만큼(시뮬 초) 지나면 스스로 종료. 0=끄지 않음 (Ctrl+C 또는 --fly 가 끝날 때까지)")
    ap.add_argument("--sample-interval", type=float, default=5.0, help="미탐·오탐 이미지 저장 간격(초)")
    ap.add_argument("--fly", nargs="?", const="config/route.json", metavar="ROUTE",
                    help="자동 비행(scripts/fly_route.py)을 함께 시작하고 비행이 끝나면 종료")
    ap.add_argument("--save-dataset", metavar="NAME", help="정답 박스를 학습 데이터로 저장 (datasets/NAME/)")
    ap.add_argument("--dataset-interval", type=float, default=0.5, help="학습 데이터 저장 간격(초)")
    ap.add_argument("--dataset-min-box", type=int, default=6,
                    help="학습 데이터에서 긴 변이 이보다 작은(픽셀) 정답 박스는 라벨에 넣지 않음")
    ap.add_argument("--baseline", default="auto",
                    help="환경 변화 감지에 쓸 기준 이름 또는 파일. auto=모델 이름으로 찾음, none=끔")
    ap.add_argument("--label", help="이 실행에 붙일 메모 (예: 기본모델, 학습후). 결과 요약에 기록됨")
    ap.add_argument("--out", default="runs", help="결과 폴더")
    ap.add_argument("--no-show", action="store_true", help="창을 띄우지 않음")
    args = ap.parse_args()

    from ultralytics import YOLO  # 무거운 import 는 인자 확인 뒤에

    import tracking
    tracking.install()

    by_label, class_group = load_objects()
    model = YOLO(args.model)
    names = model.names
    # 추적기는 앞 프레임과 이어지지 않는 탐지를 버린다. 채점은 모델이 찾은 것 전부로 해야 하므로, 추적기보다 먼저 불려 원본을 챙긴다
    raw = {"boxes": None}

    def before_tracking(predictor) -> None:
        result = predictor.results[0]
        size = result.boxes.xywhn[:, 2:]
        predictor.results[0] = result[(size <= args.max_box).all(1)]
        raw["boxes"] = predictor.results[0].boxes

    model.add_callback("on_predict_postprocess_end", before_tracking)
    class_ids = None
    if args.classes != "all":
        wanted = set(class_group) if args.classes == "auto" else {c.strip() for c in args.classes.split(",")}
        class_ids = [i for i, n in names.items() if n in wanted]
        if not class_ids:
            raise SystemExit(f"모델에 대상 클래스가 없습니다. 모델 클래스: {list(names.values())[:10]} ...")

    if args.source:
        cam = VideoSource(args.source)
    else:
        from gz_camera import GzCamera
        cam = GzCamera(args.topic)

    truth_src = open_truth(args)
    stats = TruthStats(by_label)
    truth_missing = 0
    tracked_hits = 0

    rules = Rules(conf_high=args.conf_high, min_frames=args.min_frames, timeout=args.timeout)
    agg = TrackAggregator(rules)

    monitor = None
    if args.baseline != "none":
        wanted_base = baseline_name(args.model) if args.baseline == "auto" else args.baseline
        profile = load_profile(wanted_base)
        if profile is not None:
            monitor = Monitor(profile)
        elif args.baseline != "auto":
            raise SystemExit(f"기준 파일이 없습니다: {baseline_path(wanted_base)}")

    run_dir = Path(args.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    sky_camera = None
    if OBJECTS_CONFIG.is_file() and not args.source:
        sky_camera = json.loads(OBJECTS_CONFIG.read_text(encoding="utf-8")).get("camera")
    # 이번 실행에 쓴 물체 설정을 남긴다 (나중에 시뮬을 다른 배치로 다시 켜도 이 실행을 분석할 수 있게)
    if OBJECTS_CONFIG.is_file():
        (run_dir / "objects.json").write_text(OBJECTS_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    sampler = Sampler(run_dir, args.sample_interval)

    dataset = None
    if args.save_dataset:
        if truth_src is None:
            raise SystemExit("--save-dataset 은 정답 센서가 필요합니다 (시뮬을 GT=0 없이 실행).")
        from dataset import DatasetWriter
        dataset = DatasetWriter(REPO / "datasets" / args.save_dataset, group_names(), run_dir.name,
                                interval=args.dataset_interval, min_size=args.dataset_min_box)

    flight = None
    if args.fly:
        route = Path(args.fly) if Path(args.fly).is_absolute() else REPO / args.fly
        flight = subprocess.Popen([sys.executable, str(REPO / "scripts" / "fly_route.py"), "--route", str(route)])
    flight_done_at = None
    flight_failed = False
    events_path = run_dir / "events.jsonl"
    print(f"입력: {cam.topic}\n모델: {args.model} / 추적기: {args.tracker}")
    print(f"정답: {truth_src.topic if truth_src else '사용 안 함'}")
    if monitor is not None:
        print(f"환경 변화 감지: 기준 '{monitor.profile['name']}' 사용")
    else:
        print("환경 변화 감지: 이 모델의 기준이 없어 생략 (만드는 법: python3 src/drift.py baseline <잘 동작한 실행 폴더>)")
    print(f"기록: {run_dir}/")

    totals = {"confirmed": 0, "review": 0, "noise": 0}
    min_period = 1.0 / args.max_fps if args.max_fps > 0 and not args.source else 0.0
    count = 0
    processed = 0  # 실제로 탐지를 돌린 프레임 순번 (추적 깜빡임을 셀 때 쓴다)
    first_t = None  # 첫 프레임의 시뮬 시각 (--duration 계산용)
    last_frame_wall = time.time()  # 마지막으로 프레임을 받은 실제 시각
    first_wall = first_sim = last_sim = None  # 시뮬 속도(실제 시간 대비)를 재기 위한 기록

    def env_report(windows: list[dict], drift_log) -> None:
        """환경 판정 구간을 기록하고, 주의·경고면 화면에 알린다."""
        for w in windows:
            drift_log.write(json.dumps(w, ensure_ascii=False) + "\n")
            drift_log.flush()
            if w["level"] in ("caution", "warning"):
                why = "; ".join(describe(a) for a in w["abnormal"])
                print(f"[환경 {LEVEL_KO[w['level']]}] {w['t0']:.0f}~{w['t1']:.0f}초 구간이 평소와 다름 -> "
                      f"이 구간의 탐지 결과는 덜 믿을 것 | {why}")

    def report(closed: list[dict], events_log) -> None:
        for ev in closed:
            image = save_event_image(ev, run_dir)
            if image:
                ev["image"] = image
            totals[ev["status"]] += 1
            events_log.write(json.dumps(ev, ensure_ascii=False) + "\n")
            events_log.flush()
            if ev["status"] == "noise":
                continue
            why = f" ({', '.join(ev['reasons'])})" if ev["reasons"] else ""
            answer = ""
            if "truth" in ev:
                obj = ev["truth"]["object"]
                kind = FP_KIND_KO.get(ev["truth"].get("kind"), "")
                answer = f" -> 정답: {obj}" if obj else f" -> 오탐({kind})" if kind else " -> 오탐"
            print(f"[이벤트 #{ev['event_id']}] {ev['class']} {STATUS_KO[ev['status']]}{why} | "
                  f"{ev['duration']:.1f}초 관측, {ev['frames']}프레임, 최고 {ev['max_conf']:.2f}{answer}")

    def notify(alert: dict, alerts_log) -> None:
        """물체를 처음 포착한 순간의 빠른 알림."""
        image = alert.pop("_payload", None)
        if image is not None:
            x1, y1, x2, y2 = alert["box"]
            color = GREEN if alert["level"] == "confirmed" else ORANGE
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
            out_dir = run_dir / "alerts"
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"alert_{alert['alert_id']:04d}_{alert['class']}.jpg"
            cv2.imwrite(str(path), image)
            alert["image"] = str(path)
        alert["wall_time"] = datetime.now().isoformat(timespec="milliseconds")
        where = ""
        if sky_camera is not None:   # 지상 고정 카메라면 표적이 보이는 방향을 함께 알린다
            x1, y1, x2, y2 = alert["box"]
            bearing, elevation = angles_from_pixel(sky_camera, (x1 + x2) / 2, (y1 + y2) / 2)
            alert["bearing_deg"], alert["elevation_deg"] = round(bearing, 1), round(elevation, 1)
            side = "정면" if abs(bearing) < 1 else f"{'왼쪽' if bearing > 0 else '오른쪽'} {abs(bearing):.0f}도"
            where = f" · 방향 {side}, 올려다보는 각 {elevation:.0f}도"
        if monitor is not None:
            alert["env_level"] = monitor.level  # 이 알림이 나온 시점의 환경 판정
        alerts_log.write(json.dumps(alert, ensure_ascii=False) + "\n")
        alerts_log.flush()
        level = "확정 수준" if alert["level"] == "confirmed" else "검토 필요"
        env = f" · 환경 {LEVEL_KO[alert['env_level']]} 상태" if alert.get("env_level") in ("caution", "warning") else ""
        print(f"[알림 #{alert['alert_id']}] {alert['class']} 포착 · 신뢰도 {alert['max_conf']:.2f} · {level}{env}{where} "
              f"(처음 보인 뒤 {alert['seconds_since_first_seen']:.1f}초)")

    with events_path.open("a", encoding="utf-8") as events_log, \
            (run_dir / "alerts.jsonl").open("a", encoding="utf-8") as alerts_log, \
            (run_dir / "frames.jsonl").open("a", encoding="utf-8") as frames_log, \
            (run_dir / "truth.jsonl").open("a", encoding="utf-8") as truth_log, \
            (run_dir / "drift.jsonl").open("a", encoding="utf-8") as drift_log:
        try:
            while True:
                t0 = time.time()
                frame, sim_t, count = cam.read(count)
                if frame is None:
                    if getattr(cam, "ended", False):
                        break
                    if args.duration > 0 and time.time() - last_frame_wall > 120:
                        print("2분 동안 새 프레임이 없어 종료합니다 (시뮬레이션이 멈췄거나 꺼졌습니다)")
                        break
                    print("프레임 대기 중...")
                    continue
                last_frame_wall = time.time()
                if first_wall is None:
                    first_wall, first_sim = last_frame_wall, sim_t
                last_sim = sim_t

                # agnostic_nms: 한 물체에 클래스만 다른 박스가 겹쳐 나오는 것을 하나로 합친다
                result = model.track(frame, persist=True, tracker=args.tracker, conf=args.conf_low, **({"imgsz": args.imgsz} if args.imgsz else {}),
                                     classes=class_ids, agnostic_nms=True, verbose=False)[0]
                detections = []
                boxes = result.boxes
                if boxes is not None and boxes.id is not None:
                    for xyxy, conf, cls, tid in zip(boxes.xyxy.tolist(), boxes.conf.tolist(),
                                                    boxes.cls.tolist(), boxes.id.tolist()):
                        detections.append({"track_id": int(tid), "class": names[int(cls)],
                                           "conf": round(float(conf), 3),
                                           "box": [int(v) for v in xyxy]})
                detections = suppress_contained(detections, lambda c: class_group.get(c, c), args.merge_contained)
                found = [{"track_id": None, "class": names[int(cls)], "conf": round(float(conf), 3), "box": [int(v) for v in xyxy]}
                         for xyxy, conf, cls in zip(raw["boxes"].xyxy.tolist(), raw["boxes"].conf.tolist(), raw["boxes"].cls.tolist())]
                found = suppress_contained(found, lambda c: class_group.get(c, c), args.merge_contained)
                processed += 1
                if monitor is not None:
                    env_report(monitor.update(sim_t, detections, processed), drift_log)

                # 정답 비교 (탐지를 끝낸 뒤에 조회해야 같은 시각의 정답이 도착해 있다)
                scored = None
                if truth_src is not None:
                    # 드론이 움직이거나 도는 중에는 0.03초 차이로도 박스가 어긋난다.
                    # 시각이 거의 일치하는 프레임만 채점하고, 나머지는 탐지·이벤트에만 쓴다.
                    if args.truth_wait > 0 and hasattr(truth_src, "wait_nearest"):
                        gt, gt_dt = truth_src.wait_nearest(sim_t, args.truth_tolerance, args.truth_wait)
                    else:
                        gt, gt_dt = truth_src.nearest(sim_t, args.truth_tolerance)
                    if gt is None:
                        truth_missing += 1
                    else:
                        if dataset is not None:
                            dataset.maybe_save(frame, sim_t, count, gt, gt_dt, by_label)
                        scored = match_frame(gt, found, by_label, class_group, iou_min=args.iou)
                        stats.add(scored)
                        # 이벤트에는 추적된 탐지만 쓰이므로, 그 정답 여부는 따로 맞춰 본다
                        tracked = match_frame(gt, detections, by_label, class_group, iou_min=args.iou)
                        tracked_hits += len(tracked["tp"])
                        for e in tracked["tp"]:
                            detections[e["det"]]["truth"] = e["name"]
                        for e in tracked["fp"]:
                            detections[e["det"]]["truth"] = None
                            detections[e["det"]]["fp_kind"] = e["kind"]
                        for e in scored["fp"]:
                            sampler.save("false_alarm", f"{e['class']}_{e['overlaps'] or 'background'}", sim_t, frame,
                                         e["box"], f"FALSE ALARM {e['class']} {e['conf']:.2f} ({e['kind']})", MAGENTA)
                        for e in scored["fn"]:
                            sampler.save("missed", e["name"], sim_t, frame, e["box"], f"MISSED {e['name']}", RED)
                        truth_log.write(json.dumps({"sim_time": round(sim_t, 3), "frame": count, **scored},
                                                   ensure_ascii=False) + "\n")

                closed = agg.update(count, sim_t, detections, payload_fn=lambda det: frame.copy())
                for alert in agg.take_alerts():
                    notify(alert, alerts_log)
                report(closed, events_log)

                if detections:
                    frames_log.write(json.dumps({"sim_time": round(sim_t, 3), "frame": count, "n": processed,
                                                 "detections": detections}, ensure_ascii=False) + "\n")

                if not args.no_show:
                    view = frame.copy()
                    if scored is not None:
                        # 정답 박스: 맞힌 물체는 하늘색 가는 선, 놓친 물체는 빨간 굵은 선
                        for e in scored["tp"]:
                            x1, y1, x2, y2 = e["gt_box"]
                            cv2.rectangle(view, (x1, y1), (x2, y2), CYAN, 1)
                        for t in scored["fn"]:
                            x1, y1, x2, y2 = t["box"]
                            cv2.rectangle(view, (x1, y1), (x2, y2), RED, 3)
                            cv2.putText(view, f"MISSED {t['name']}", (x1, y2 + 20),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
                    for d in detections:
                        x1, y1, x2, y2 = d["box"]
                        color = GREEN if d["conf"] >= args.conf_high else ORANGE
                        if "truth" in d and d["truth"] is None:
                            color = MAGENTA
                        cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
                        tag = f"id{d['track_id']} {d['class']} {d['conf']:.2f}"
                        if "truth" in d:
                            tag += f" = {d['truth']}" if d["truth"] else " = FALSE ALARM"
                        cv2.putText(view, tag, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    status = f"tracking {agg.active} | confirmed {totals['confirmed']} review {totals['review']}"
                    if truth_src is not None:
                        status += f" | truth frames {stats.frames}"
                    cv2.putText(view, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GRAY, 2)
                    if monitor is not None and monitor.level in ("caution", "warning"):
                        text = "ENV WARNING: results less reliable" if monitor.level == "warning" else "ENV CAUTION"
                        cv2.putText(view, text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                    RED if monitor.level == "warning" else ORANGE, 2)
                    cv2.imshow("detections (q: quit)", view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                if first_t is None:
                    first_t = sim_t
                if args.duration > 0 and sim_t - first_t >= args.duration:
                    print(f"{args.duration:.0f}초가 지나 탐지를 종료합니다")
                    break

                if flight is not None and flight.poll() is not None:
                    if flight.returncode != 0:
                        print("자동 비행이 실패했습니다 (위의 [비행] 메시지 확인). 탐지를 종료합니다.")
                        flight_failed = True
                        break
                    if flight_done_at is None:
                        flight_done_at = time.time()
                    elif time.time() - flight_done_at > 3.0:
                        print("비행이 끝나 탐지를 종료합니다")
                        break

                sleep = min_period - (time.time() - t0)
                if sleep > 0:
                    time.sleep(sleep)
        except KeyboardInterrupt:
            print("\n중단됨 - 진행 중이던 이벤트를 마무리합니다")
        finally:
            report(agg.flush(), events_log)
            if monitor is not None:
                env_report(monitor.flush(), drift_log)
            if flight is not None and flight.poll() is None:
                # 탐지를 먼저 끝냈으면 드론은 출발점으로 복귀시킨다
                flight.send_signal(signal.SIGINT)
                try:
                    flight.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    flight.terminate()

    print(f"\n종료. 확정 {totals['confirmed']}건, 검토 {totals['review']}건, 노이즈 {totals['noise']}건")
    meta = {"model": args.model, "label": args.label, "conf_low": args.conf_low, "conf_high": args.conf_high,
            "route": args.fly, "flight_failed": flight_failed, "input": cam.topic, "frames": count,
            "events": totals, "timeout": args.timeout, "truth_tolerance": args.truth_tolerance,
            "truth_frames": stats.frames if truth_src is not None else None,
            "processed": processed, "sim_seconds": round(last_sim - first_sim, 2) if first_wall else None,
            "wall_seconds": round(last_frame_wall - first_wall, 2) if first_wall else None,
            "baseline": monitor.profile["name"] if monitor is not None else None,
            "env_windows": dict(monitor.counts) if monitor is not None else None}
    (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if dataset is not None:
        print(dataset.summary())
    if monitor is not None:
        print(monitor.summary())
    if truth_src is not None:
        if stats.frames == 0:
            print("정답 센서에서 받은 데이터로 채점한 프레임이 없습니다. "
                  f"(정답 메시지 {truth_src.received}개 수신, 시각이 안 맞은 프레임 {truth_missing}개)\n"
                  "정답 메시지는 오는데 채점이 0이면 --truth-tolerance 0.05 로 다시 실행해 보세요.")
        else:
            print("\n" + stats.summary())
            print(f"  맞힌 탐지 {sum(stats.detected.values())}건 중 추적까지 이어진 것 {tracked_hits}건 (알림과 이벤트는 추적된 것만 쓴다)")
            if truth_missing:
                print(f"  (정답과 시각이 {args.truth_tolerance}초 넘게 차이 나 채점에서 뺀 프레임 {truth_missing}개. "
                      "정답 센서가 카메라보다 느리게 갱신되므로 정상이다)")
            print(f"\n기준값별 분석: python3 src/analyze.py {run_dir}")
    print(f"기록: {run_dir}/")


if __name__ == "__main__":
    run_and_exit(main)
