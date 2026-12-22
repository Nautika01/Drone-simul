#!/usr/bin/env python3
"""PX4 기본 월드(default.sdf)를 복사해 탐지 대상 물체를 추가한 테스트 월드를 만든다.

PX4 버전마다 default.sdf 내용이 조금씩 달라서, 월드 파일을 통째로 들고 있지 않고
설치된 PX4의 default.sdf 에 물체만 끼워 넣는 방식을 쓴다.
물체 목록과 정답 라벨은 config/objects.json 에서 읽는다.

사용 예:
  python3 scripts/make_world.py                 # ~/PX4-Autopilot 에 atr_test 월드 생성
  python3 scripts/make_world.py --no-fuel       # 인터넷 모델 없이 도형만 배치
  python3 scripts/make_world.py --env dusk      # 해질녘 조명 (config/environments.json 의 프리셋)

물체 항목에 model 대신 shape(box/cylinder) 과 size, color 를 주면 인터넷 모델 없이 도형으로 놓는다 (건물 등).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import environment  # noqa: E402
import location  # noqa: E402

CONFIG = Path(__file__).resolve().parents[1] / "config" / "objects.json"

# --no-fuel 용: 인터넷 없이도 뜨는 단순 도형 (탐지 모델은 이걸 차량/사람으로 인식하지 못한다)
PRIMITIVES = [
    ("box_red", "box", "4 2 1.5", "12 -4 0.75 0 0 1.2", "0.8 0.1 0.1 1"),
    ("box_blue", "box", "5 2 1.8", "18 4 0.9 0 0 -0.6", "0.1 0.2 0.8 1"),
    ("pole_green", "cylinder", "0.3 1.8", "8 2.5 0.9 0 0 0", "0.1 0.7 0.2 1"),
]


def fuel_xml(config: dict) -> str:
    """드론은 원점(0,0)에서 +X 방향을 보고 생성된다. pose 는 "x y z roll pitch yaw"."""
    base = config["fuel_base"]
    seen_labels: dict[int, str] = {}
    parts = []
    for obj in config["objects"]:
        label = int(obj.get("label", 0))
        label_xml = ""
        if label:
            if not 1 <= label <= 255:
                raise SystemExit(f"label 은 1~255 여야 합니다: {obj['name']} ({label})")
            if label in seen_labels:
                raise SystemExit(f"label {label} 이 중복됩니다: {seen_labels[label]}, {obj['name']}")
            seen_labels[label] = obj["name"]
            # 라벨은 정답(바운딩박스) 센서가 이 물체를 구분하는 번호다
            label_xml = (
                '\n      <plugin filename="gz-sim-label-system" name="gz::sim::systems::Label">'
                f"\n        <label>{label}</label>\n      </plugin>"
            )
        if obj.get("shape"):
            parts.append(shape_xml(obj, label_xml))
            continue
        parts.append(
            f"""    <include>
      <name>{obj['name']}</name>
      <static>true</static>
      <pose>{obj['pose']}</pose>
      <uri>{base}/{obj['model']}</uri>{label_xml}
    </include>"""
        )
    return "\n".join(parts)


def shape_xml(obj: dict, label_xml: str = "") -> str:
    """도형으로 된 물체 (건물, 장애물). size: box 는 [가로, 세로, 높이], cylinder 는 [반지름, 높이]."""
    size = obj["size"]
    if obj["shape"] == "box":
        geom = f"<box><size>{size[0]} {size[1]} {size[2]}</size></box>"
    elif obj["shape"] == "cylinder":
        geom = f"<cylinder><radius>{size[0]}</radius><length>{size[1]}</length></cylinder>"
    else:
        raise SystemExit(f"shape 은 box 또는 cylinder 여야 합니다: {obj['name']}")
    color = " ".join(str(v) for v in obj.get("color", [0.6, 0.6, 0.6])) + " 1"
    return f"""    <model name="{obj['name']}">
      <static>true</static>
      <pose>{obj['pose']}</pose>
      <link name="link">
        <collision name="collision"><geometry>{geom}</geometry></collision>
        <visual name="visual">
          <geometry>{geom}</geometry>
          <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material>
        </visual>
      </link>{label_xml}
    </model>"""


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
    ap.add_argument("--config", default=str(CONFIG), help="물체 목록 파일")
    ap.add_argument("--no-fuel", action="store_true", help="인터넷 모델 대신 단순 도형 배치")
    ap.add_argument("--location", default="default",
                    help=f"지도상 위치: default(PX4 기본값 그대로), {', '.join(location.names())}, 또는 위도,경도[,고도]")
    ap.add_argument("--env", default="default",
                    help=f"환경 프리셋: default(PX4 기본 그대로), {', '.join(environment.names())}")
    args = ap.parse_args()

    if args.name == "default":
        raise SystemExit("PX4 기본 월드(default)는 덮어쓰지 않습니다. 다른 이름을 쓰세요.")

    worlds = Path(args.px4_dir) / "Tools" / "simulation" / "gz" / "worlds"
    src = worlds / "default.sdf"
    if not src.is_file():
        raise SystemExit(f"기본 월드를 찾지 못했습니다: {src}\nPX4 가 설치됐는지 확인하세요 (scripts/setup_px4.sh).")

    text = src.read_text(encoding="utf-8-sig")
    if '<world name="default">' not in text or "</world>" not in text:
        raise SystemExit("default.sdf 형식이 예상과 다릅니다. 파일을 열어 <world name=...> 를 확인하세요.")

    text = text.replace('<world name="default">', f'<world name="{args.name}">', 1)
    text = location.apply(text, location.resolve(args.location))
    text, missed = environment.apply(text, environment.load(args.env))
    if missed:
        print(f"[주의] 환경 프리셋에서 적용하지 못한 항목: {', '.join(missed)} (PX4 기본 월드의 형식이 예상과 다름)")
    if args.no_fuel:
        body = primitive_xml()
    else:
        body = fuel_xml(json.loads(Path(args.config).read_text(encoding="utf-8")))
    head, tail = text.rsplit("</world>", 1)
    text = f"{head}\n    <!-- Drone-simul: 탐지 대상 물체 -->\n{body}\n  </world>{tail}"

    dst = worlds / f"{args.name}.sdf"
    dst.write_text(text, encoding="utf-8")
    kind = "단순 도형" if args.no_fuel else "Fuel 모델(첫 실행 시 인터넷에서 내려받음)"
    print(f"월드 생성: {dst}\n배치: {kind}\n환경: {args.env}")


if __name__ == "__main__":
    main()
