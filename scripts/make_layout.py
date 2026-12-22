#!/usr/bin/env python3
"""물체 배치를 무작위로 다시 만든다. 시드(숫자) 하나로 서로 다른 장면을 얼마든지 만들 수 있다.

기준 배치(config/objects.json)에 있는 모델들을 재료로 써서, 위치와 방향을 새로 정한 배치 파일을 만든다.
자동 비행 경로와 부딪히지 않도록 다음 규칙을 지킨다.
  - 차량·사람(낮은 물체): 드론이 도는 원 안쪽에 놓는다. 이착륙 지점 주변은 비운다.
  - 나무·건물(높은 물체): 바깥 원보다 더 바깥에 놓는다. 배경 역할만 한다.

사용 예:
  python3 scripts/make_layout.py --seed 3                         # config/layout_seed3.json 생성
  python3 scripts/make_layout.py --seed 3 --vehicles 6 --people 3 --buildings 8
  SEED=3 bash scripts/run_sim.sh                                  # 만들고 바로 그 배치로 시뮬 실행
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CLEAR_HOME = 5.0        # 이착륙 지점(원점) 주변에 비워 둘 반경
SPACING = 6.0           # 채점 대상 물체 사이 최소 간격 (차량 길이보다 넉넉하게)
OUTER_MARGIN = 6.0      # 높은 물체는 바깥 원에서 이만큼 더 떨어뜨린다


def route_radii(route: dict) -> tuple[list[float], float]:
    radii = sorted(leg["radius"] for leg in route["legs"] if leg["type"] == "circle")
    return radii, (radii[-1] if radii else 30.0)


def generate(base: dict, route: dict, seed: int, vehicles: int | None = None, people: int | None = None,
             trees: int | None = None, buildings: int = 0) -> dict:
    rng = random.Random(seed)
    cx, cy = route["look_at"]
    radii, outer = route_radii(route)
    # 재료는 인터넷 모델(model)이 있는 물체만 쓴다. 이전에 만든 배치를 기준으로 줘도 건물(도형)은 새로 만든다
    usable = [o for o in base["objects"] if o.get("model")]
    targets = [o for o in usable if o.get("group")]
    scenery = [o for o in usable if not o.get("group") and "tree" in o["name"].lower()]
    small = [o for o in usable if not o.get("group") and "tree" not in o["name"].lower()]
    if not targets:
        raise SystemExit("기준 배치에 채점 대상(group 이 있는 물체)이 없습니다.")
    pools = {}
    for o in targets:
        pools.setdefault(o["group"], []).append(o["model"])
    wanted = {"vehicle": vehicles, "person": people}

    placed: list[tuple[float, float]] = []

    def free_spot(r_min: float, r_max: float, spacing: float) -> tuple[float, float]:
        for _ in range(2000):
            r, a = math.sqrt(rng.uniform(r_min ** 2, r_max ** 2)), rng.uniform(0, 2 * math.pi)
            x, y = cx + r * math.cos(a), cy + r * math.sin(a)
            if math.hypot(x, y) < CLEAR_HOME:
                continue
            if all(math.hypot(x - px, y - py) >= spacing for px, py in placed):
                placed.append((x, y))
                return x, y
        raise SystemExit("물체를 놓을 자리를 찾지 못했습니다. 개수를 줄이세요.")

    objects, label = [], 10
    for group, models in pools.items():
        count = wanted.get(group) if wanted.get(group) is not None else len(models)
        for i in range(count):
            x, y = free_spot(2.0, outer - 3.0, SPACING)
            label += 1
            objects.append({"name": f"{group}_{i + 1}", "model": models[i % len(models)] if i < len(models) else rng.choice(models),
                            "pose": f"{x:.1f} {y:.1f} 0 0 0 {rng.uniform(-3.14, 3.14):.2f}", "label": label, "group": group})
    for o in small:   # 원뿔 같은 작은 소품
        x, y = free_spot(2.0, outer - 3.0, 2.0)
        objects.append({"name": o["name"], "model": o["model"], "pose": f"{x:.1f} {y:.1f} 0 0 0 0"})

    tree_models = [o["model"] for o in scenery]
    for i in range(trees if trees is not None else len(tree_models)):
        if not tree_models:
            break
        x, y = free_spot(outer + OUTER_MARGIN, outer + 45.0, 5.0)
        objects.append({"name": f"tree_{i + 1}", "model": tree_models[i % len(tree_models)],
                        "pose": f"{x:.1f} {y:.1f} 0 0 0 {rng.uniform(-3.14, 3.14):.2f}"})
    for i in range(buildings):
        w, d, h = rng.uniform(6, 16), rng.uniform(6, 16), rng.uniform(4, 18)
        x, y = free_spot(outer + OUTER_MARGIN + 10.0, outer + 70.0, 14.0)
        shade = rng.uniform(0.45, 0.8)
        objects.append({"name": f"building_{i + 1}", "shape": "box", "size": [round(w, 1), round(d, 1), round(h, 1)],
                        "pose": f"{x:.1f} {y:.1f} {h / 2:.1f} 0 0 {rng.uniform(0, 3.14):.2f}",
                        "color": [round(shade, 2), round(shade * 0.96, 2), round(shade * 0.9, 2)]})

    return {"_설명": f"make_layout.py 가 만든 배치 (seed {seed}). 다시 만들면 덮어쓴다.",
            "seed": seed, "fuel_base": base["fuel_base"], "groups": base["groups"], "objects": objects}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True, help="같은 숫자면 같은 배치가 나온다")
    ap.add_argument("--base", default=str(REPO / "config" / "objects.json"), help="재료로 쓸 기준 배치")
    ap.add_argument("--route", default=str(REPO / "config" / "route.json"), help="피해야 할 비행 경로")
    ap.add_argument("--vehicles", type=int, help="차량 수 (기본: 기준 배치와 같게)")
    ap.add_argument("--people", type=int, help="사람 수 (기본: 기준 배치와 같게)")
    ap.add_argument("--trees", type=int, help="나무 수 (기본: 기준 배치와 같게)")
    ap.add_argument("--buildings", type=int, default=4, help="상자 모양 건물 수")
    ap.add_argument("--out", help="저장할 파일 (기본: config/layout_seed<숫자>.json)")
    args = ap.parse_args()

    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    route = json.loads(Path(args.route).read_text(encoding="utf-8"))
    layout = generate(base, route, args.seed, args.vehicles, args.people, args.trees, args.buildings)
    out = Path(args.out) if args.out else REPO / "config" / f"layout_seed{args.seed}.json"
    out.write_text(json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8")
    counted = {}
    for o in layout["objects"]:
        key = o.get("group") or ("건물" if o.get("shape") else "배경")
        counted[key] = counted.get(key, 0) + 1
    print(f"배치 생성: {out}  ({', '.join(f'{k} {v}' for k, v in counted.items())})")


if __name__ == "__main__":
    main()
