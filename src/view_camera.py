#!/usr/bin/env python3
"""시뮬레이션 드론 카메라 영상을 확인한다.

사용 예:
  python3 src/view_camera.py --list          # 카메라 토픽 목록만 출력
  python3 src/view_camera.py                 # 창으로 영상 보기 (q 로 종료)
  python3 src/view_camera.py --save 30       # 30프레임마다 captures/ 에 저장
  python3 src/view_camera.py --no-show --save 30   # 창 없이 저장만
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from gz_camera import GzCamera, list_image_topics, run_and_exit


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", help="카메라 토픽 (생략하면 자동 탐색)")
    ap.add_argument("--list", action="store_true", help="카메라 토픽 목록만 출력하고 종료")
    ap.add_argument("--save", type=int, default=0, metavar="N", help="N프레임마다 이미지 저장 (0=저장 안 함)")
    ap.add_argument("--out", default="captures", help="저장 폴더")
    ap.add_argument("--no-show", action="store_true", help="창을 띄우지 않음")
    args = ap.parse_args()

    if args.list:
        topics = list_image_topics()
        print("\n".join(topics) if topics else "카메라 토픽 없음 (시뮬레이션 실행 여부 확인)")
        return

    cam = GzCamera(args.topic)
    print(f"구독 중: {cam.topic}")
    out_dir = Path(args.out)
    if args.save:
        out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    while True:
        frame, stamp, count = cam.read(count)
        if frame is None:
            print("프레임 대기 중... (Gazebo가 일시정지 상태인지 확인)")
            continue
        if args.save and count % args.save == 0:
            path = out_dir / f"frame_{count:06d}.jpg"
            cv2.imwrite(str(path), frame)
            print(f"저장: {path}  (sim t={stamp:.1f}s, {frame.shape[1]}x{frame.shape[0]})")
        if not args.no_show:
            cv2.imshow("drone camera (q: quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break


if __name__ == "__main__":
    run_and_exit(main)
