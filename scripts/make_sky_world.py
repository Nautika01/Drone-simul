#!/usr/bin/env python3
"""하늘 감시 월드를 만든다: 지상 카메라가 하늘을 올려다보고, 멀티콥터·고정익·VTOL 표적이 날아다닌다.

PX4 나 QGC 없이 Gazebo 만으로 돈다. 표적은 PX4 기체 모델의 겉모습을 빌려 오고, 정해진 원을 따라 움직인다.
카메라에는 정답 센서가 같이 달려 있어서, 표적마다 정답 박스가 나온다 (탐지 채점과 학습 데이터 저장에 쓴다).

사용 예:
  python3 scripts/make_sky_world.py                      # config/sky.json 대로
  python3 scripts/make_sky_world.py --env dusk           # 해질녘 조명
  python3 scripts/make_sky_world.py --random 8 --seed 3  # 표적 8대를 무작위로 (시드가 같으면 같은 배치)
  python3 scripts/make_sky_world.py --scheme 2class      # VTOL 을 고정익형으로 채점

보통은 직접 실행하지 않고 scripts/run_sky.sh 가 불러 쓴다.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aircraft  # noqa: E402
import bird  # noqa: E402
import environment  # noqa: E402
import location  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config" / "sky.json"
ACTIVE = REPO / "config" / "active.json"

# 무작위 배치에 쓰는 기체: (PX4 모델, 정답 분류, 속도 범위 m/s, 크기 배율 범위)
FLEET = [("x500", "multirotor", (2, 8), (1.0, 2.5)),
         ("rc_cessna", "fixed_wing", (10, 20), (1.5, 4.0)),
         ("advanced_plane", "fixed_wing", (10, 20), (1.5, 4.0)),
         ("standard_vtol", "vtol", (8, 16), (1.0, 3.0)),
         ("tiltrotor", "vtol", (8, 16), (1.0, 3.0))]


def random_targets(count: int, seed: int) -> list[dict]:
    """카메라 앞 하늘에 표적을 무작위로 배치한다. 종류가 고르게 섞이도록 차례로 고른다."""
    rng = random.Random(seed)
    order = FLEET[:]
    rng.shuffle(order)
    targets = []
    for i in range(count):
        model, group, speeds, scales = order[i % len(order)]
        speed = rng.uniform(*speeds)
        distance = rng.uniform(25, 160)                       # 원의 중심까지 거리
        bearing = math.radians(rng.uniform(-25, 25))          # 카메라 정면 기준 좌우 각도
        radius = max(rng.uniform(8, 0.45 * distance), speed * 2.0)   # 너무 급하게 돌지 않게
        elevation = math.radians(rng.uniform(8, 38))          # 올려다보는 각도
        targets.append({"name": f"t{i:02d}_{model}", "model": model, "group": group, "label": 20 + i,
                        "scale": round(rng.uniform(*scales), 2),
                        "center": [round(distance * math.cos(bearing), 1), round(distance * math.sin(bearing), 1)],
                        "radius": round(radius, 1), "altitude": round(max(4.0, distance * math.tan(elevation)), 1),
                        "speed": round(speed, 1), "start_deg": round(rng.uniform(0, 360)),
                        "clockwise": rng.random() < 0.5})
    return targets


def random_approaches(count: int, seed: int, window: float, delay: float = 30.0, first_label: int = 120) -> list[dict]:
    """카메라를 향해 곧장 다가오는 표적. 시뮬 시작 delay 초 뒤부터 window 초 동안 차례로 도착하도록 출발 거리를 정한다.

    delay 는 시뮬을 켜고 탐지를 시작하기까지 걸리는 시간을 감안한 여유다 (그 전에 지나가 버리면 측정할 수 없다).

    조기경보 시험용이다: 멀리서 점처럼 보이다가 커지며 머리 위를 지나간다.
    """
    rng = random.Random(seed * 7919 + 13)
    order = FLEET[:]
    rng.shuffle(order)
    targets = []
    for i in range(count):
        model, group, speeds, scales = order[i % len(order)]
        speed = rng.uniform(*speeds)
        arrival = delay + window * (i + 1) / (count + 1) + rng.uniform(-0.1, 0.1) * window / (count + 1)
        bearing = rng.uniform(-18, 18)
        distance = speed * arrival
        b = math.radians(bearing)
        targets.append({"name": f"in{i:02d}_{model}", "model": model, "group": group, "label": first_label + i,
                        "scale": round(rng.uniform(*scales), 2), "speed": round(speed, 1),
                        "start": [round(distance * math.cos(b), 1), round(distance * math.sin(b), 1)],
                        "heading_deg": round(bearing + 180, 1), "altitude": round(rng.uniform(12, 55), 1)})
    return targets


def camera_xml(cam: dict) -> str:
    pitch = -math.radians(cam.get("pitch_up_deg", 18))      # SDF 에서 음수 pitch 가 위를 보는 방향
    yaw = math.radians(cam.get("yaw_deg", 0))
    optics = f"""<horizontal_fov>{cam['hfov_rad']}</horizontal_fov>
          <image><width>{cam['width']}</width><height>{cam['height']}</height></image>
          <clip><near>0.1</near><far>3000</far></clip>"""
    return f"""    <model name="sky_cam">
      <static>true</static>
      <pose>0 0 {cam.get('height_m', 1.5)} 0 {pitch:.5f} {yaw:.5f}</pose>
      <link name="link">
        <visual name="mast"><pose>-0.15 0 -0.4 0 0 0</pose><geometry><box><size>0.08 0.08 0.8</size></box></geometry></visual>
        <sensor name="camera" type="camera">
          <always_on>1</always_on><update_rate>{cam.get('rate', 30)}</update_rate><topic>sky_cam/image</topic>
          <camera>{optics}</camera>
        </sensor>
        <sensor name="truth" type="boundingbox_camera">
          <always_on>1</always_on><update_rate>{cam.get('truth_rate', 10)}</update_rate><topic>gt_boxes</topic>
          <camera><box_type>visible_2d</box_type>{optics}</camera>
        </sensor>
      </link>
    </model>"""


def distractor_xml(d: dict) -> str:
    pose, linear, angular = aircraft.orbit(tuple(d["center"]), d["radius"], d["altitude"], d["speed"],
                                           d.get("start_deg", 0), d.get("clockwise", False))
    size = d.get("size", 0.5)
    geom = (f"<sphere><radius>{size}</radius></sphere>" if d.get("shape", "sphere") == "sphere"
            else f"<box><size>{size} {size} {size}</size></box>")
    color = " ".join(str(v) for v in d.get("color", [0.2, 0.2, 0.2])) + " 1"
    return f"""    <model name="{d['name']}">
      <pose>{pose}</pose>
      <link name="body">
        <gravity>false</gravity>
        <visual name="v"><geometry>{geom}</geometry><material><ambient>{color}</ambient><diffuse>{color}</diffuse></material></visual>
      </link>
      <plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl">
        <initial_linear>{linear[0]:.4f} 0 0</initial_linear><initial_angular>0 0 {angular[2]:.5f}</initial_angular>
      </plugin>
    </model>"""


def buildings_xml(b: dict | None) -> str:
    """멀리 지평선 쪽에 상자 모양 건물을 세운다. 표적이 하늘이 아닌 배경 앞을 지나는 장면을 만들기 위한 것이다."""
    if not b or not b.get("count"):
        return ""
    rng = random.Random(b.get("seed", 0))
    parts = []
    for i in range(b["count"]):
        distance = rng.uniform(b["min_distance"], b["max_distance"])
        bearing = math.radians(rng.uniform(-b["spread_deg"], b["spread_deg"]))
        w, d, h = rng.uniform(8, 30), rng.uniform(8, 30), rng.uniform(b["min_height"], b["max_height"])
        shade = rng.uniform(0.35, 0.75)
        color = f"{shade:.2f} {shade * rng.uniform(0.9, 1.0):.2f} {shade * rng.uniform(0.85, 1.0):.2f} 1"
        parts.append(f"""    <model name="building_{i}">
      <static>true</static>
      <pose>{distance * math.cos(bearing):.1f} {distance * math.sin(bearing):.1f} {h / 2:.1f} 0 0 {rng.uniform(0, 3.14):.2f}</pose>
      <link name="link"><visual name="v"><geometry><box><size>{w:.1f} {d:.1f} {h:.1f}</size></box></geometry>
        <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material></visual></link>
    </model>""")
    return "\n".join(parts)


def build_targets(config: dict, models_dir: Path, scheme: str) -> tuple[list[str], list[dict], dict]:
    """표적들의 모델 XML, 채점에 쓸 물체 목록, 정답 분류를 만든다 (드론 시점 월드 make_air_world.py 도 함께 쓴다)."""
    groups = dict(config["groups"])
    merge = {"vtol": "fixed_wing"} if scheme == "2class" else {}
    for src, dst in merge.items():
        groups[dst] = sorted(set(groups.get(dst, [])) | set(groups.pop(src, [])))

    labels, models, objects, cache = {}, [], [], {}
    for t in config["targets"]:
        label = int(t["label"])
        if not 1 <= label <= 255:
            raise SystemExit(f"label 은 1~255 여야 합니다: {t['name']} ({label})")
        if label in labels:
            raise SystemExit(f"label {label} 이 중복됩니다: {labels[label]}, {t['name']}")
        labels[label] = t["name"]
        straight = t.get("start") is not None      # start 와 heading_deg 가 있으면 직선, 없으면 원 궤도
        if not straight and (t["radius"] <= 0 or t["speed"] < 0):
            raise SystemExit(f"radius 는 0보다 크고 speed 는 0 이상이어야 합니다: {t['name']}")
        if t["model"] == "bird":
            if straight or t["speed"] <= 0:
                raise SystemExit(f"새는 원 궤도(center, radius, speed)로만 날 수 있습니다: {t['name']}")
        elif t["model"] not in cache:
            cache[t["model"]] = aircraft.collect_visuals(models_dir, t["model"])
            if not cache[t["model"]]:
                raise SystemExit(f"기체 모델에 보이는 부분이 없습니다: {t['model']}")
        # 고정익과 VTOL 은 선회할 때 기울고, 멀티콥터는 수평을 유지한다 (bank 로 직접 지정할 수도 있다)
        if straight:
            pose, linear, angular = aircraft.line(tuple(t["start"]), t["heading_deg"], t["altitude"], t["speed"])
            motion = {"type": "line", "start": list(t["start"]), "heading_deg": t["heading_deg"],
                      "altitude": t["altitude"], "speed": t["speed"]}
        else:
            bank = bool(t.get("bank", t["group"] != "multirotor"))
            pose, linear, angular = aircraft.orbit(tuple(t["center"]), t["radius"], t["altitude"], t["speed"],
                                                   t.get("start_deg", 0), t.get("clockwise", False), bank)
            motion = {"type": "orbit", "center": list(t["center"]), "radius": t["radius"], "altitude": t["altitude"],
                      "speed": t["speed"], "start_deg": t.get("start_deg", 0),
                      "clockwise": bool(t.get("clockwise", False))}
        models.append(bird.actor_xml(t) if t["model"] == "bird" else
                      aircraft.flying_model_xml(t["name"], cache[t["model"]], pose, linear, angular,
                                                label, float(t.get("scale", 1.0))))
        group = merge.get(t["group"], t["group"])
        if group not in groups:
            raise SystemExit(f"group '{t['group']}' 이 groups 에 없습니다: {t['name']}")
        # 움직임 정보를 함께 남긴다: 분석할 때 시각만으로 표적의 실제 위치와 거리를 계산할 수 있다
        objects.append({"name": t["name"], "label": label, "group": group, "model": t["model"],
                        "kind": t["group"], "scale": float(t.get("scale", 1.0)), "motion": motion})
    return models, objects, groups


def build(config: dict, models_dir: Path, env_name: str, scheme: str, world: str = "sky") -> tuple[str, dict]:
    """월드 XML 과, 채점에 쓸 물체 목록(active.json 내용)을 만든다."""
    preset = environment.load(env_name) or environment.load("day")
    models, objects, groups = build_targets(config, models_dir, scheme)
    ground = environment.ground_material_xml(preset)
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!-- Drone-simul 이 만든 파일. 직접 고치지 말고 config/sky.json 을 고친 뒤 다시 만든다. -->
<sdf version="1.9">
  <world name="{world}">
    <physics type="ode">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
{environment.scene_xml(preset)}
{environment.sun_xml(preset)}
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision"><geometry><plane><normal>0 0 1</normal><size>2000 2000</size></plane></geometry></collision>
        <visual name="visual"><geometry><plane><normal>0 0 1</normal><size>2000 2000</size></plane></geometry>
          {ground}</visual>
      </link>
    </model>
{camera_xml(config['camera'])}
{buildings_xml(config.get('buildings'))}
{chr(10).join(models)}
{chr(10).join(distractor_xml(d) for d in config.get('distractors', []))}
  </world>
</sdf>
"""
    return xml, {"world": world, "environment": env_name, "scheme": scheme, "camera": config["camera"],
                 "objects": objects, "groups": groups}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIG), help="카메라·표적 설정 파일")
    ap.add_argument("--px4-dir", default=str(Path.home() / "PX4-Autopilot"))
    ap.add_argument("--models-dir", help="PX4 기체 모델 폴더 (기본: <px4-dir>/Tools/simulation/gz/models)")
    ap.add_argument("--env", default="day", help=f"환경 프리셋: {', '.join(environment.names())}")
    ap.add_argument("--scheme", default="3class", choices=["3class", "2class"],
                    help="3class=고정익/멀티콥터/VTOL, 2class=VTOL 을 고정익형으로 채점")
    ap.add_argument("--random", type=int, metavar="N", help="설정의 표적 대신 N대를 무작위로 배치")
    ap.add_argument("--seed", type=int, default=0, help="무작위 배치의 시드 (같으면 같은 배치)")
    ap.add_argument("--approach", type=int, default=0, metavar="N",
                    help="카메라를 향해 곧장 다가오는 표적 N대를 추가 (조기경보 시험용)")
    ap.add_argument("--approach-window", type=float, default=90.0,
                    help="다가오는 표적들이 이 시간(초) 안에 차례로 도착하도록 출발 거리를 정함")
    ap.add_argument("--approach-delay", type=float, default=30.0,
                    help="시뮬 시작 뒤 첫 표적이 도착하기까지의 여유(초). 탐지를 켜는 데 걸리는 시간만큼 준다")
    ap.add_argument("--location", default="default", help="지도상 위치 (프리셋 이름 또는 위도,경도[,고도])")
    ap.add_argument("--out", default=str(REPO / "worlds" / "sky.sdf"))
    ap.add_argument("--no-active", action="store_true", help="config/active.json 을 쓰지 않음 (시험용)")
    args = ap.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.random:
        config["targets"] = random_targets(args.random, args.seed)
        config["buildings"] = {**(config.get("buildings") or {}), "seed": args.seed} if config.get("buildings") else None
    if args.approach:
        config["targets"] = list(config["targets"]) + random_approaches(args.approach, args.seed, args.approach_window,
                                                                          args.approach_delay)
    models_dir = Path(args.models_dir) if args.models_dir else Path(args.px4_dir) / "Tools" / "simulation" / "gz" / "models"
    if not models_dir.is_dir():
        raise SystemExit(f"PX4 기체 모델 폴더를 찾지 못했습니다: {models_dir}\nPX4 가 설치됐는지 확인하세요 (scripts/setup_px4.sh).")

    xml, active = build(config, models_dir, args.env, args.scheme)
    place = location.resolve(args.location)
    if place:
        xml = location.apply(xml, place)
        active["location"] = place
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(xml, encoding="utf-8")
    if not args.no_active:
        ACTIVE.write_text(json.dumps(active, ensure_ascii=False, indent=2), encoding="utf-8")
    kinds = ", ".join(f"{o['name']}({o['group']})" for o in active["objects"])
    print(f"월드 생성: {out}\n환경: {args.env} / 분류: {args.scheme}\n표적 {len(active['objects'])}대: {kinds}")
    print(f"MODELS_DIR={models_dir}")


if __name__ == "__main__":
    main()
