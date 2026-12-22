#!/usr/bin/env python3
"""시뮬레이션 카메라 영상에서 객체를 탐지·추적하고, 물체 단위 이벤트로 기록한다.

같은 물체는 프레임마다 따로 기록하지 않고 추적으로 묶어 '이벤트 한 건'으로 만든다.
물체가 화면에서 사라지면 이벤트를 닫으면서 상태를 정한다.
  - confirmed : 확정 (초록)
  - review    : 담당자 검토 필요 (주황) - 이유는 events.jsonl 의 reasons 참고
  - noise     : 잠깐 스친 약한 탐지 (전달 대상 아님)

출력 (runs/<시작시각>/):
  - events.jsonl : 물체 한 개당 한 줄 (담당자에게 넘길 단위)
  - frames.jsonl : 프레임별 원본 탐지 기록 (분석용)
  - review/, confirmed/ : 각 이벤트에서 신뢰도가 가장 높았던 순간의 이미지

사용 예:
  python3 src/detect.py
  python3 src/detect.py --conf-high 0.7 --no-show
  python3 src/detect.py --source 영상.mp4      # 시뮬 대신 영상 파일로 시험
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2

from events import Rules, TrackAggregator

GREEN, ORANGE, GRAY = (60, 200, 60), (0, 150, 255), (160, 160, 160)
STATUS_KO = {"confirmed": "확정", "review": "검토", "noise": "노이즈"}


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", help="카메라 토픽 (생략하면 자동 탐색)")
    ap.add_argument("--source", help="시뮬 대신 사용할 영상 파일 경로")
    ap.add_argument("--model", default="yolo11n.pt", help="Ultralytics 모델 이름 또는 가중치 경로")
    ap.add_argument("--tracker", default="botsort.yaml", help="추적기 설정 (botsort.yaml / bytetrack.yaml)")
    ap.add_argument("--classes", default="person,car,truck,bus,motorcycle,bicycle",
                    help="대상 클래스 이름(쉼표 구분). 'all' 이면 전부")
    ap.add_argument("--conf-low", type=float, default=0.25, help="이 값 미만 탐지는 버림")
    ap.add_argument("--conf-high", type=float, default=0.60, help="확정 기준 신뢰도")
    ap.add_argument("--min-frames", type=int, default=5, help="이보다 적게 보인 물체는 short_track")
    ap.add_argument("--timeout", type=float, default=3.0, help="이 시간(초) 안 보이면 이벤트 종료")
    ap.add_argument("--max-fps", type=float, default=5.0, help="초당 처리 프레임 상한 (0=제한 없음)")
    ap.add_argument("--out", default="runs", help="결과 폴더")
    ap.add_argument("--no-show", action="store_true", help="창을 띄우지 않음")
    args = ap.parse_args()

    from ultralytics import YOLO  # 무거운 import 는 인자 확인 뒤에

    model = YOLO(args.model)
    names = model.names
    class_ids = None
    if args.classes != "all":
        wanted = {c.strip() for c in args.classes.split(",")}
        class_ids = [i for i, n in names.items() if n in wanted]

    if args.source:
        cam = VideoSource(args.source)
    else:
        from gz_camera import GzCamera
        cam = GzCamera(args.topic)

    rules = Rules(conf_high=args.conf_high, min_frames=args.min_frames, timeout=args.timeout)
    agg = TrackAggregator(rules)

    run_dir = Path(args.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    events_path, frames_path = run_dir / "events.jsonl", run_dir / "frames.jsonl"
    print(f"입력: {cam.topic}\n모델: {args.model} / 추적기: {args.tracker}\n기록: {run_dir}/")

    totals = {"confirmed": 0, "review": 0, "noise": 0}
    min_period = 1.0 / args.max_fps if args.max_fps > 0 and not args.source else 0.0
    count = 0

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
            print(f"[이벤트 #{ev['event_id']}] {ev['class']} {STATUS_KO[ev['status']]}{why} | "
                  f"{ev['duration']:.1f}초 관측, {ev['frames']}프레임, 최고 {ev['max_conf']:.2f}")

    with events_path.open("a", encoding="utf-8") as events_log, \
            frames_path.open("a", encoding="utf-8") as frames_log:
        try:
            while True:
                t0 = time.time()
                frame, sim_t, count = cam.read(count)
                if frame is None:
                    if getattr(cam, "ended", False):
                        break
                    print("프레임 대기 중...")
                    continue

                # agnostic_nms: 한 물체에 클래스만 다른 박스가 겹쳐 나오는 것을 하나로 합친다
                result = model.track(frame, persist=True, tracker=args.tracker, conf=args.conf_low,
                                     classes=class_ids, agnostic_nms=True, verbose=False)[0]
                detections = []
                boxes = result.boxes
                if boxes is not None and boxes.id is not None:
                    for xyxy, conf, cls, tid in zip(boxes.xyxy.tolist(), boxes.conf.tolist(),
                                                    boxes.cls.tolist(), boxes.id.tolist()):
                        detections.append({"track_id": int(tid), "class": names[int(cls)],
                                           "conf": round(float(conf), 3),
                                           "box": [int(v) for v in xyxy]})

                closed = agg.update(count, sim_t, detections, payload_fn=lambda det: frame.copy())
                report(closed, events_log)

                if detections:
                    frames_log.write(json.dumps({"sim_time": round(sim_t, 3), "frame": count,
                                                 "detections": detections}, ensure_ascii=False) + "\n")

                if not args.no_show:
                    view = frame.copy()
                    for d in detections:
                        x1, y1, x2, y2 = d["box"]
                        color = GREEN if d["conf"] >= args.conf_high else ORANGE
                        cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(view, f"id{d['track_id']} {d['class']} {d['conf']:.2f}",
                                    (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    cv2.putText(view, f"tracking {agg.active} | confirmed {totals['confirmed']} "
                                      f"review {totals['review']}", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, GRAY, 2)
                    cv2.imshow("detections (q: quit)", view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                sleep = min_period - (time.time() - t0)
                if sleep > 0:
                    time.sleep(sleep)
        except KeyboardInterrupt:
            print("\n중단됨 - 진행 중이던 이벤트를 마무리합니다")
        finally:
            report(agg.flush(), events_log)

    print(f"\n종료. 확정 {totals['confirmed']}건, 검토 {totals['review']}건, "
          f"노이즈 {totals['noise']}건\n기록: {events_path}")


if __name__ == "__main__":
    main()
