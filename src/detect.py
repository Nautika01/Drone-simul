#!/usr/bin/env python3
"""시뮬레이션 카메라 영상에 객체 탐지를 돌리고, 결과를 기록한다.

탐지 결과를 신뢰도에 따라 두 가지로 나눈다.
  - confirmed : 신뢰도 >= --conf-high            (초록 박스)
  - review    : --conf-low <= 신뢰도 < --conf-high (주황 박스, 담당자 검토 대상)

출력 (runs/<시작시각>/):
  - events.jsonl : 탐지가 있었던 프레임마다 한 줄
  - review/      : 검토 대상이 포함된 프레임 이미지 (박스 표시)

사용 예:
  python3 src/detect.py
  python3 src/detect.py --conf-high 0.7 --max-fps 3 --no-show
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2

from gz_camera import GzCamera

GREEN, ORANGE = (60, 200, 60), (0, 150, 255)


def classify(conf: float, conf_high: float) -> str:
    return "confirmed" if conf >= conf_high else "review"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", help="카메라 토픽 (생략하면 자동 탐색)")
    ap.add_argument("--model", default="yolo11n.pt", help="Ultralytics 모델 이름 또는 가중치 경로")
    ap.add_argument("--classes", default="person,car,truck,bus,motorcycle,bicycle",
                    help="기록할 클래스 이름(쉼표 구분). 'all' 이면 전부")
    ap.add_argument("--conf-low", type=float, default=0.25, help="이 값 미만 탐지는 버림")
    ap.add_argument("--conf-high", type=float, default=0.60, help="이 값 이상이면 confirmed")
    ap.add_argument("--max-fps", type=float, default=5.0, help="초당 처리 프레임 상한")
    ap.add_argument("--review-interval", type=float, default=2.0, help="검토 이미지 저장 최소 간격(초)")
    ap.add_argument("--out", default="runs", help="결과 폴더")
    ap.add_argument("--no-show", action="store_true", help="창을 띄우지 않음")
    args = ap.parse_args()

    from ultralytics import YOLO  # 무거운 import 는 인자 확인 뒤에

    model = YOLO(args.model)
    names = model.names
    wanted = None if args.classes == "all" else {c.strip() for c in args.classes.split(",")}

    cam = GzCamera(args.topic)
    run_dir = Path(args.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    review_dir = run_dir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "events.jsonl"
    print(f"카메라: {cam.topic}\n모델: {args.model}\n기록: {log_path}")

    count, last_review_saved = 0, 0.0
    min_period = 1.0 / args.max_fps if args.max_fps > 0 else 0.0
    totals = {"confirmed": 0, "review": 0}

    with log_path.open("a", encoding="utf-8") as log:
        while True:
            t0 = time.time()
            frame, sim_t, count = cam.read(count)
            if frame is None:
                print("프레임 대기 중...")
                continue

            result = model.predict(frame, conf=args.conf_low, verbose=False)[0]
            detections = []
            view = frame.copy()
            for box in result.boxes:
                name = names[int(box.cls)]
                if wanted is not None and name not in wanted:
                    continue
                conf = float(box.conf)
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                status = classify(conf, args.conf_high)
                totals[status] += 1
                detections.append({"class": name, "conf": round(conf, 3),
                                   "box": [x1, y1, x2, y2], "status": status})
                color = GREEN if status == "confirmed" else ORANGE
                cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
                cv2.putText(view, f"{name} {conf:.2f}", (x1, max(15, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if detections:
                event = {"wall_time": datetime.now().isoformat(timespec="milliseconds"),
                         "sim_time": round(sim_t, 3), "frame": count, "detections": detections}
                needs_review = any(d["status"] == "review" for d in detections)
                if needs_review and time.time() - last_review_saved >= args.review_interval:
                    img_path = review_dir / f"frame_{count:06d}.jpg"
                    cv2.imwrite(str(img_path), view)
                    event["review_image"] = str(img_path)
                    last_review_saved = time.time()
                log.write(json.dumps(event, ensure_ascii=False) + "\n")
                log.flush()
                summary = ", ".join(f"{d['class']}({d['conf']:.2f},{d['status']})" for d in detections)
                print(f"[sim {sim_t:7.1f}s] {summary}")

            if not args.no_show:
                cv2.imshow("detections (q: quit)", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            sleep = min_period - (time.time() - t0)
            if sleep > 0:
                time.sleep(sleep)

    print(f"종료. confirmed={totals['confirmed']}, review={totals['review']}, 기록={log_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n중단됨")
