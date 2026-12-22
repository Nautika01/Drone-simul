#!/usr/bin/env python3
"""PX4 기본 월드(default.sdf)를 복사해 탐지 대상 물체를 추가한 테스트 월드를 만든다.

PX4 버전마다 default.sdf 내용이 조금씩 달라서, 월드 파일을 통째로 들고 있지 않고
설치된 PX4의 default.sdf 에 물체만 끼워 넣는 방식을 쓴다.

사용 예:
  python3 scripts/make_world.py                 # ~/PX4-Autopilot 에 atr_test 월드 생성
  python3 scripts/make_world.py --no-fuel       # 인터넷 모델 없이 도형만 배치
"""

from __future__ import annotations

import argparse
from pathlib import Path

FUEL = "https://fuel.gazebosim.org/1.0/OpenRobotics/models"

# 드론은 원점(0,0)에서 +X 방향을 보고 생성된다. 물체는 그 앞쪽에 배치한다.
# (이름, Fuel 모델, "x y z roll pitch yaw", 라벨)  라벨: 1=차량, 2=사람, 0=기타
OBJECTS = [
    ("car_hatchback", "Hatchback blue", "12 -4 0 0 0 1.2", 1),
    ("car_pickup", "Pickup", "18 4 0 0 0 -0.6", 1),
    ("car_suv", "SUV", "26 -9 0 0 0 0.3", 1),
    ("person_randy", "Rescue Randy", "8 2.5 0 0 0 3.14", 2),
    ("tree_1", "Pine Tree", "32 10 0 0 0 0", 0),
    ("tree_2", "Pine Tree", "36 -14 0 0 0 0", 0),
    ("cone_1", "Construction Cone", "6 -1.5 0 0 0 0", 0),
]

# --no-fuel 용: 인터넷 없이도 뜨는 단순 도형 (탐지 모델은 이걸 차량/사람으로 인식하지 못한다)
PRIMITIVES = [
    ("box_red", "box", "4 2 1.5", "12 -4 0.75 0 0 1.2", "0.8 0.1 0.1 1"),
    ("box_blue", "box", "5 2 1.8", "18 4 0.9 0 0 -0.6", "0.1 0.2 0.8 1"),
    ("pole_green", "cylinder", "0.3 1.8", "8 2.5 0.9 0 0 0", "0.1 0.7 0.2 1"),
]


def fuel_xml() -> str:
    parts = []
    for name, model, pose, label in OBJECTS:
        label_xml = ""
        if label:
            label_xml = (
                '\n      <plugin filename="gz-sim-label-system" name="gz::sim::systems::Label">'
                f"\n        <label>{label}</label>\n      </plugin>"
            )
        parts.append(
            f"""    <include>
      <name>{name}</name>
      <static>true</static>
      <pose>{pose}</pose>
      <uri>{FUEL}/{model}</uri>{label_xml}
    </include>"""
        )
    return "\n".join(parts)


def primitive_xml() -> str:
    parts = []
    for name, shape, size, pose, color in PRIMITIVES:
        if shape == "box":
            geom = f"<box><size>{size}</size></box>"
        else:
            radius, length = size.split()
            geom = f"<cylinder><radius>{radius}</radius><length>{length}</length></cylinder>"
        parts.append(
            f"""    <model name="{name}">
      <static>true</static>
      <pose>{pose}</pose>
      <link name="link">
        <collision name="collision"><geometry>{geom}</geometry></collision>
        <visual name="visual">
          <geometry>{geom}</geometry>
          <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material>
        </visual>
      </link>
    </model>"""
        )
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--px4-dir", default=str(Path.home() / "PX4-Autopilot"))
    ap.add_argument("--name", default="atr_test", help="새 월드 이름")
    ap.add_argument("--no-fuel", action="store_true", help="인터넷 모델 대신 단순 도형 배치")
    args = ap.parse_args()

    worlds = Path(args.px4_dir) / "Tools" / "simulation" / "gz" / "worlds"
    src = worlds / "default.sdf"
    if not src.is_file():
        raise SystemExit(f"기본 월드를 찾지 못했습니다: {src}\nPX4 가 설치됐는지 확인하세요 (scripts/setup_px4.sh).")

    text = src.read_text(encoding="utf-8-sig")
    if '<world name="default">' not in text or "</world>" not in text:
        raise SystemExit("default.sdf 형식이 예상과 다릅니다. 파일을 열어 <world name=...> 를 확인하세요.")

    text = text.replace('<world name="default">', f'<world name="{args.name}">', 1)
    body = primitive_xml() if args.no_fuel else fuel_xml()
    head, tail = text.rsplit("</world>", 1)
    text = f"{head}\n    <!-- Drone-simul: 탐지 대상 물체 -->\n{body}\n  </world>{tail}"

    dst = worlds / f"{args.name}.sdf"
    dst.write_text(text, encoding="utf-8")
    kind = "단순 도형" if args.no_fuel else "Fuel 모델(첫 실행 시 인터넷에서 내려받음)"
    print(f"월드 생성: {dst}\n배치: {kind}")


if __name__ == "__main__":
    main()
