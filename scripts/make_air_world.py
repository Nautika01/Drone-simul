#!/usr/bin/env python3
"""드론 시점 월드를 만든다: 우리 드론(PX4)이 떠서 앞을 보고, 그 앞을 멀티콥터·고정익·VTOL 표적이 날아다닌다.

PX4 기본 월드(default.sdf)를 복사해 표적과 배경(산, 도로, 건물, 나무)을 넣고, 드론이 떠 있을 자리를 비행 경로 파일로 함께 남긴다.
표적의 고도는 우리 드론 기준이라, 우리 고도를 바꾸면 표적도 같이 올라가거나 내려간다.

사용 예:
  python3 scripts/make_air_world.py                 # config/air.json, 고도 20m
  python3 scripts/make_air_world.py --altitude 50   # 우리 드론 고도 50m

보통은 직접 실행하지 않고 scripts/run_air.sh 가 불러 쓴다.
이 파일은 표준 라이브러리만 쓴다.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import environment  # noqa: E402
import location  # noqa: E402
import scenery  # noqa: E402
from make_sky_world import build_targets  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config" / "air.json"
ACTIVE = REPO / "config" / "active.json"
ROUTE = REPO / "worlds" / "air_route.json"
MIN_ALTITUDE, MAX_ALTITUDE = 5.0, 120.0
MIN_TARGET_ALTITUDE = 3.0   # 표적이 땅에 박히지 않게


def place_targets(config: dict, altitude: float) -> list[dict]:
    """표적의 height(우리 드론 기준)를 지면 기준 고도로 바꾸고, 우리가 보는 방향 앞으로 돌려 놓는다."""
    heading = config.get("heading_deg", 0)
    c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    return [{**t, "altitude": max(MIN_TARGET_ALTITUDE, altitude + t["height"]),
             "center": [round(c * t["center"][0] - s * t["center"][1], 1), round(s * t["center"][0] + c * t["center"][1], 1)],
             "start_deg": t.get("start_deg", 0) + heading} for t in config["targets"]]


def buried_targets(targets: list[dict], data: dict) -> list[str]:
    """지나는 길에 자기보다 높은 건물이 있는 표적들. 건물을 뚫고 지나가게 된다."""
    return [t["name"] for t in targets
            if scenery.tallest_near(data, *t["center"], t["radius"] + 3) > t["altitude"] - 2]


def hover_route(altitude: float, heading: float = 0) -> dict:
    """제자리에 떠서 heading(0=동쪽, 90=북쪽) 을 보는 경로. 탐지를 끝내면(q) 돌아오므로 머무는 시간은 넉넉히 준다."""
    look = [round(1000 * math.cos(math.radians(heading)), 1), round(1000 * math.sin(math.radians(heading)), 1)]
    return {"look_at": look, "speed": 3.0,
            "legs": [{"type": "point", "east": 0, "north": 0, "alt": altitude, "hold": 3600}]}


def build(text: str, config: dict, models_dir: Path, altitude: float, env_name: str, scheme: str,
          place: dict | None, scenery_dir: Path, world: str = "air") -> tuple[str, dict]:
    """PX4 기본 월드 텍스트에 표적을 넣은 월드와, 채점에 쓸 물체 목록(active.json 내용)을 만든다."""
    if '<world name="default">' not in text or "</world>" not in text:
        raise SystemExit("default.sdf 형식이 예상과 다릅니다. 파일을 열어 <world name=...> 를 확인하세요.")
    targets = place_targets(config, altitude)
    models, objects, groups = build_targets({**config, "targets": targets}, models_dir, scheme)
    text = text.replace('<world name="default">', f'<world name="{world}">', 1)
    text = location.apply(text, place)
    preset = environment.load(env_name)
    text, missed = environment.apply(text, preset)
    # 기본 지면 그림은 500m 크기라 높이 뜨면 끝이 보인다. 지평선까지 이어지도록 넓힌다
    text, n = re.subn(r"(<plane>.*?<size>)[^<]*(</size>)", r"\g<1>6000 6000\g<2>", text, count=1, flags=re.S)
    if not n:
        missed.append("지면 크기")
    if missed:
        print(f"[주의] 적용하지 못한 항목: {', '.join(missed)} (PX4 기본 월드의 형식이 예상과 다름)")
    head, tail = text.rsplit("</world>", 1)
    data = scenery.load_map(REPO / config["scenery"].get("map", ""), place)
    if data and (buried := buried_targets(targets, data)):
        print(f"[주의] 건물보다 낮게 나는 표적이 있습니다: {', '.join(buried)}. ALT 를 높이세요.")
    background = scenery.write(config["scenery"], scenery_dir, (preset or {}).get("ground"), place, data)
    body = "\n".join([background, *models])
    text = f"{head}\n    <!-- Drone-simul: 날아다니는 표적 -->\n{body}\n  </world>{tail}"
    return text, {"world": world, "environment": env_name, "scheme": scheme, "drone_altitude": altitude,
                  "objects": objects, "groups": groups}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--px4-dir", default=str(Path.home() / "PX4-Autopilot"))
    ap.add_argument("--config", default=str(CONFIG), help="표적 설정 파일")
    ap.add_argument("--altitude", type=float, default=20.0,
                    help=f"우리 드론이 떠 있을 고도 m ({MIN_ALTITUDE:.0f}~{MAX_ALTITUDE:.0f})")
    ap.add_argument("--env", default="day", help=f"환경 프리셋: {', '.join(environment.names())}")
    ap.add_argument("--scheme", default="2class", choices=["3class", "2class"],
                    help="2class=VTOL 을 고정익형으로 채점, 3class=따로 채점")
    ap.add_argument("--around", action="store_true", help="앞쪽 표적 대신, 우리 드론 둘레를 도는 표적(설정의 around)을 띄움")
    ap.add_argument("--only", default="", help="이 이름의 표적만 띄움 (쉼표로 구분. 예: quad_far,plane_mid,bird_near)")
    ap.add_argument("--location", default="default", help="지도상 위치 (프리셋 이름 또는 위도,경도[,고도])")
    args = ap.parse_args()
    if not MIN_ALTITUDE <= args.altitude <= MAX_ALTITUDE:
        raise SystemExit(f"고도는 {MIN_ALTITUDE:.0f}~{MAX_ALTITUDE:.0f}m 사이로 정하세요: {args.altitude:g}")

    gz = Path(args.px4_dir) / "Tools" / "simulation" / "gz"
    source = gz / "worlds" / "default.sdf"
    if not source.is_file():
        raise SystemExit(f"기본 월드를 찾지 못했습니다: {source}\nPX4 가 설치됐는지 확인하세요 (scripts/setup_px4.sh).")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.around:
        config["targets"] = config["around"]
    if args.only:
        wanted = {n.strip() for n in args.only.split(",") if n.strip()}
        if unknown := wanted - {t["name"] for t in config["targets"]}:
            raise SystemExit(f"그런 표적이 없습니다: {', '.join(sorted(unknown))}\n있는 표적: {', '.join(t['name'] for t in config['targets'])}")
        config["targets"] = [t for t in config["targets"] if t["name"] in wanted]
    xml, active = build(source.read_text(encoding="utf-8-sig"), config, gz / "models", args.altitude, args.env,
                        args.scheme, location.resolve(args.location), REPO / "worlds" / "scenery")
    out = gz / "worlds" / "air.sdf"
    out.write_text(xml, encoding="utf-8")
    ACTIVE.write_text(json.dumps(active, ensure_ascii=False, indent=2), encoding="utf-8")
    ROUTE.parent.mkdir(parents=True, exist_ok=True)
    ROUTE.write_text(json.dumps(hover_route(args.altitude, config.get("heading_deg", 0)), indent=2), encoding="utf-8")
    print(f"월드 생성: {out}\n우리 드론 고도: {args.altitude:g}m / 환경: {args.env} / 분류: {args.scheme}")
    for o in active["objects"]:
        print(f"  표적 {o['name']:<10} {o['group']:<11} 고도 {o['motion']['altitude']:g}m")


if __name__ == "__main__":
    main()
