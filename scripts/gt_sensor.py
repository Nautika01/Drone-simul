#!/usr/bin/env python3
"""드론 카메라 옆에 '정답 센서'(Gazebo 바운딩박스 카메라)를 추가하거나 제거한다.

정답 센서는 실제 카메라와 같은 위치·화각·해상도로 장면을 보면서,
라벨이 붙은 물체의 화면상 위치(박스)와 라벨 번호를 /gt_boxes 토픽으로 내보낸다.
탐지 모델은 이 정보를 보지 않는다. 탐지 결과를 채점하는 데만 쓴다.

PX4 의 카메라 모델 파일(Tools/simulation/gz/models/mono_cam/model.sdf)을 직접 고치므로
원본은 model.sdf.orig 로 한 번 백업해 둔다. 여러 번 실행해도 안전하다.

사용 예:
  python3 scripts/gt_sensor.py            # 추가
  python3 scripts/gt_sensor.py --remove   # 제거 (원래대로)
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

BEGIN = "<!-- Drone-simul:gt-sensor begin -->"
END = "<!-- Drone-simul:gt-sensor end -->"
TOPIC = "gt_boxes"

CAMERA_RE = re.compile(r'<sensor name="camera" type="camera">.*?</sensor>', re.S)
BLOCK_RE = re.compile(r"\s*" + re.escape(BEGIN) + r".*?" + re.escape(END), re.S)


def _tag(block: str, name: str, default: str) -> str:
    m = re.search(rf"<{name}>\s*([^<]+?)\s*</{name}>", block)
    return m.group(1) if m else default


def add(text: str, rate: int) -> str:
    m = CAMERA_RE.search(text)
    if not m:
        raise SystemExit("mono_cam 모델에서 카메라 센서를 찾지 못했습니다. PX4 버전의 model.sdf 형식을 확인하세요.")
    cam = m.group(0)
    fov = _tag(cam, "horizontal_fov", "1.74")
    width, height = _tag(cam, "width", "1280"), _tag(cam, "height", "960")
    near, far = _tag(cam, "near", "0.1"), _tag(cam, "far", "3000")
    pose = _tag(cam, "pose", "0 0 0 0 0 0")
    block = f"""
      {BEGIN}
      <sensor name="gt_boxes" type="boundingbox_camera">
        <topic>{TOPIC}</topic>
        <pose>{pose}</pose>
        <camera>
          <box_type>visible_2d</box_type>
          <horizontal_fov>{fov}</horizontal_fov>
          <image>
            <width>{width}</width>
            <height>{height}</height>
          </image>
          <clip>
            <near>{near}</near>
            <far>{far}</far>
          </clip>
        </camera>
        <always_on>1</always_on>
        <update_rate>{rate}</update_rate>
        <visualize>false</visualize>
      </sensor>
      {END}"""
    return text[: m.end()] + block + text[m.end():]


def set_forward(text: str, meters: float) -> str:
    """카메라를 앞으로 옮긴다 (0 이면 PX4 원래 자리). 원래 자리에서는 우리 드론의 프로펠러가 화면에 걸린다."""
    m = CAMERA_RE.search(text)
    if not m:
        raise SystemExit("mono_cam 모델에서 카메라 센서를 찾지 못했습니다. PX4 버전의 model.sdf 형식을 확인하세요.")
    moved, n = re.subn(r"<pose>.*?</pose>", f"<pose>{meters:g} 0 0 0 0 0</pose>", m.group(0), count=1, flags=re.S)
    if not n and meters:
        raise SystemExit("mono_cam 카메라의 위치(pose) 항목을 찾지 못해 카메라를 옮길 수 없습니다.")
    return text[: m.start()] + moved + text[m.end():]


def remove(text: str) -> str:
    return BLOCK_RE.sub("", text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--px4-dir", default=str(Path.home() / "PX4-Autopilot"))
    ap.add_argument("--remove", action="store_true", help="정답 센서 제거")
    ap.add_argument("--rate", type=int, default=10, help="정답 갱신 주기(Hz)")
    ap.add_argument("--camera-forward", type=float, default=0.0, metavar="M", help="카메라를 앞으로 옮길 거리(m)")
    args = ap.parse_args()

    path = Path(args.px4_dir) / "Tools" / "simulation" / "gz" / "models" / "mono_cam" / "model.sdf"
    if not path.is_file():
        raise SystemExit(f"카메라 모델을 찾지 못했습니다: {path}")

    text = path.read_text(encoding="utf-8")
    has = BEGIN in text
    cleaned = set_forward(remove(text), args.camera_forward)

    if args.remove:
        if cleaned != text:
            path.write_text(cleaned, encoding="utf-8")
        print("정답 센서: 제거됨" if has else "정답 센서: 원래 없음")
        return

    backup = path.with_suffix(".sdf.orig")
    if not backup.exists():
        backup.write_text(remove(text), encoding="utf-8")
    new_text = add(cleaned, args.rate)
    if new_text != text:
        path.write_text(new_text, encoding="utf-8")
    print(f"정답 센서: 사용 (토픽 /{TOPIC}, {args.rate}Hz)")


if __name__ == "__main__":
    main()
