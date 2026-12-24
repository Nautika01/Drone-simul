"""시험환경의 배경(산, 도로, 건물, 나무)을 만든다. 드론 시점 월드(make_air_world.py)가 불러 쓴다.

같은 재질끼리 도형을 하나의 OBJ 파일로 합친다. 나무 수백 그루를 따로 넣으면 느려지지만, 합치면 몇 개를 그리는 비용으로 끝난다.
겉모습만 있고 충돌은 없다. 외부 모델을 내려받지 않으며, 설정(config/air.json 의 scenery)과 시드가 같으면 항상 같은 장면이 나온다.

이 파일은 표준 라이브러리만 쓴다.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

COLORS = {
    "road": (0.20, 0.20, 0.21), "marking": (0.85, 0.85, 0.80), "trunk": (0.30, 0.22, 0.15),
    "leaf_dark": (0.13, 0.27, 0.11), "leaf_light": (0.24, 0.38, 0.15),
    "building_white": (0.78, 0.77, 0.74), "building_gray": (0.50, 0.51, 0.53),
    "building_brick": (0.52, 0.36, 0.29), "building_beige": (0.68, 0.61, 0.50),
}


class Mesh:
    """삼각형을 모아 OBJ 로 쓰는 그릇."""

    def __init__(self) -> None:
        self.triangles: list[tuple] = []

    def quad(self, a, b, c, d) -> None:
        self.triangles += [(a, b, c), (a, c, d)]

    def box(self, x: float, y: float, z: float, w: float, d: float, h: float, yaw: float = 0.0) -> None:
        """바닥 중심이 (x, y, z) 인 상자. 바닥면은 보이지 않으므로 만들지 않는다."""
        c, s = math.cos(yaw), math.sin(yaw)
        low = [(x + c * u - s * v, y + s * u + c * v, z)
               for u, v in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2))]
        top = [(px, py, z + h) for px, py, _ in low]
        self.quad(*top)
        for i in range(4):
            j = (i + 1) % 4
            self.quad(low[i], low[j], top[j], top[i])

    def cone(self, x: float, y: float, z: float, r0: float, r1: float, h: float, sides: int) -> None:
        """아래 반지름 r0, 위 반지름 r1 인 원뿔대."""
        ring = [(math.cos(2 * math.pi * i / sides), math.sin(2 * math.pi * i / sides)) for i in range(sides + 1)]
        for (c0, s0), (c1, s1) in zip(ring, ring[1:]):
            a, b = (x + r0 * c0, y + r0 * s0, z), (x + r0 * c1, y + r0 * s1, z)
            c, d = (x + r1 * c1, y + r1 * s1, z + h), (x + r1 * c0, y + r1 * s0, z + h)
            self.triangles.append((a, b, c))
            if r1 > 0:
                self.triangles.append((a, c, d))

    def write(self, path: Path) -> None:
        lines = []
        for i, (a, b, c) in enumerate(self.triangles):
            u, v = [b[k] - a[k] for k in range(3)], [c[k] - a[k] for k in range(3)]
            n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            size = math.sqrt(sum(t * t for t in n)) or 1.0
            lines += [f"v {p[0]:.2f} {p[1]:.2f} {p[2]:.2f}" for p in (a, b, c)]
            lines.append(f"vn {n[0] / size:.3f} {n[1] / size:.3f} {n[2] / size:.3f}")
            lines.append(f"f {3 * i + 1}//{i + 1} {3 * i + 2}//{i + 1} {3 * i + 3}//{i + 1}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def hills(cfg: dict, seed: int) -> Mesh:
    """시험장을 둘러싼 산. 가운데는 평지로 두고, inner 부터 솟아 outer 에서 끝난다."""
    rng = random.Random(seed)
    waves = [(rng.randint(2, 5), rng.uniform(0, 6.28), 1.0), (rng.randint(6, 11), rng.uniform(0, 6.28), 0.5),
             (rng.randint(13, 23), rng.uniform(0, 6.28), 0.25)]
    inner, outer, top, around, rings = cfg["inner"], cfg["outer"], cfg["height"], 160, 14

    def point(i: int, j: int) -> tuple[float, float, float]:
        t, a = j / rings, 2 * math.pi * (i % around) / around
        ridge = sum(w * math.sin(n * a + p + 2.2 * t * k) for k, (n, p, w) in enumerate(waves)) / 1.75
        z = top * math.sin(math.pi * t) * (0.55 + 0.45 * ridge) - 1.0    # 가장자리는 땅속에 묻어 틈을 없앤다
        r = inner + (outer - inner) * t
        return r * math.cos(a), r * math.sin(a), z

    mesh = Mesh()
    for j in range(rings):
        for i in range(around):
            mesh.quad(point(i, j), point(i, j + 1), point(i + 1, j + 1), point(i + 1, j))
    return mesh


def town(cfg: dict, seed: int) -> dict[str, Mesh]:
    """바둑판 도로와 그 사이의 건물·나무. 표적이 나는 clear 원 안에는 건물과 나무를 두지 않는다."""
    rng = random.Random(seed)
    mesh = {name: Mesh() for name in COLORS}
    size, width, half = cfg["block"], cfg["road_width"], cfg["blocks"] * cfg["block"] / 2
    cx, cy, clear = cfg["clear"]
    # 이륙 지점(원점)이 도로 위가 아니라 구역 한가운데가 되도록 도로는 구역 경계에 놓인다
    lines = [-half + size * i for i in range(cfg["blocks"] + 1)]
    low, high = cfg["building_height"]

    def is_clear(x: float, y: float, margin: float) -> bool:
        return math.hypot(x - cx, y - cy) < clear + margin

    def tree(x: float, y: float) -> None:
        if is_clear(x, y, 4):
            return
        h, r = rng.uniform(5, 10), rng.uniform(1.6, 2.8)
        mesh["trunk"].cone(x, y, 0, 0.22, 0.16, h * 0.35, 5)
        leaf = mesh[rng.choice(("leaf_dark", "leaf_light"))]
        if rng.random() < 0.35:                                 # 침엽수
            leaf.cone(x, y, h * 0.2, r, 0, h * 0.8, 7)
        else:                                                   # 활엽수: 가운데가 부푼 모양
            leaf.cone(x, y, h * 0.3, r * 0.55, r, h * 0.25, 7)
            leaf.cone(x, y, h * 0.55, r, r * 0.6, h * 0.28, 7)
            leaf.cone(x, y, h * 0.83, r * 0.6, 0, h * 0.17, 7)

    for k, line in enumerate(lines):
        # 교차로에서 두 도로가 같은 높이로 겹치면 깜빡이므로 한쪽을 조금 높인다
        mesh["road"].box(0, line, 0, 2 * half + width, width, 0.06)
        mesh["road"].box(line, 0, 0, width, 2 * half + width, 0.10)
        s = -half + 6
        while s < half:
            if min(abs(s - other) for other in lines) > width:  # 교차로 안에는 차선을 긋지 않는다
                mesh["marking"].box(s, line, 0.06, 4, 0.25, 0.05)
                mesh["marking"].box(line, s, 0.10, 0.25, 4, 0.05)
            s += 12
        s = -half + 10
        while s < half:
            for side in (-1, 1):
                offset = line + side * (width / 2 + 3)
                if min(abs(s - other) for other in lines) > width and rng.random() < cfg["roadside_trees"]:
                    tree(s, offset)
                    tree(offset, s)
            s += 13

    lots = 3
    step = (size - width - 14) / lots
    walls = [name for name in COLORS if name.startswith("building_")]
    for bx in lines[:-1]:
        for by in lines[:-1]:
            tall = rng.uniform(0.35, 1.0)                       # 구역마다 높은 곳과 낮은 곳이 있게
            for i in range(lots * lots):
                x = bx + size / 2 + (i % lots - 1) * step
                y = by + size / 2 + (i // lots - 1) * step
                if is_clear(x, y, step):
                    continue
                if rng.random() < cfg["green_ratio"]:           # 녹지
                    for _ in range(9):
                        tree(x + rng.uniform(-0.45, 0.45) * step, y + rng.uniform(-0.45, 0.45) * step)
                    continue
                w, d = rng.uniform(0.45, 0.8) * step, rng.uniform(0.45, 0.8) * step
                h = low + (high - low) * tall * rng.random()
                wall = rng.choice(walls)
                mesh[wall].box(x, y, 0, w, d, h)
                mesh[wall].box(x + 0.15 * w, y, h, 0.3 * w, 0.35 * d, 3)     # 옥탑
    return mesh


def write(cfg: dict, folder: Path, ground: list[float] | None) -> str:
    """OBJ 파일들을 folder 에 쓰고, 월드에 넣을 XML 을 돌려준다. ground 는 지면 색 (산을 같은 계열로 칠한다)."""
    folder.mkdir(parents=True, exist_ok=True)
    seed = cfg.get("seed", 0)
    colors = {**COLORS, "hills": tuple(0.75 * v for v in (ground or (0.4, 0.48, 0.34)))}
    visuals = []
    for name, mesh in {**town(cfg, seed), "hills": hills(cfg["hills"], seed)}.items():
        if not mesh.triangles:
            continue
        path = (folder / f"{name}.obj").resolve()
        mesh.write(path)
        color = " ".join(f"{v:.3f}" for v in colors[name]) + " 1"
        visuals.append(f"""        <visual name="{name}">
          <geometry><mesh><uri>file://{path}</uri></mesh></geometry>
          <material><ambient>{color}</ambient><diffuse>{color}</diffuse><specular>0 0 0 1</specular></material>
        </visual>""")
    return ('    <model name="scenery">\n      <static>true</static>\n      <link name="link">\n'
            + "\n".join(visuals) + "\n      </link>\n    </model>")
