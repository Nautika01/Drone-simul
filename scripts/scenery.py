"""시험환경의 배경(산, 도로, 건물, 나무)을 만든다. 드론 시점 월드(make_air_world.py)가 불러 쓴다.

서울시청처럼 지도 파일(config/maps/, make_map.py 로 만듦)이 있는 곳은 실제 건물과 도로를 그대로 세우고,
없는 곳은 바둑판 모양의 가상 마을을 만든다. 같은 재질끼리 도형을 하나의 OBJ 파일로 합친다. 나무 수백 그루를 따로 넣으면 느려지지만, 합치면 몇 개를 그리는 비용으로 끝난다.
겉모습만 있고 충돌은 없다. 외부 모델을 내려받지 않으며, 설정(config/air.json 의 scenery)과 시드가 같으면 항상 같은 장면이 나온다.

이 파일은 표준 라이브러리만 쓴다.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

MAP_RANGE = 500     # 지도 중심에서 이 거리(m) 안에서 이륙할 때만 그 지도를 쓴다
KX, KY = 111320, 110950     # 경도(적도 기준)·위도 1도의 길이 (m)

COLORS = {
    "road": (0.20, 0.20, 0.21), "marking": (0.85, 0.85, 0.80), "trunk": (0.30, 0.22, 0.15),
    "leaf_dark": (0.13, 0.27, 0.11), "leaf_light": (0.24, 0.38, 0.15),
    "green": (0.30, 0.40, 0.20), "water": (0.16, 0.27, 0.32),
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

    def polygon(self, outline: list, z: float) -> None:
        """위를 보는 평평한 다각형. outline 은 반시계 방향이어야 한다."""
        rest = list(outline)
        while len(rest) >= 3:
            for i in range(len(rest)):
                a, b, c = rest[i - 1], rest[i], rest[(i + 1) % len(rest)]
                if turn(a, b, c) > 0 and not any(
                        turn(a, b, p) >= 0 and turn(b, c, p) >= 0 and turn(c, a, p) >= 0
                        for p in rest if p not in (a, b, c)):
                    self.triangles.append(tuple((p[0], p[1], z) for p in (a, b, c)))
                    rest.pop(i)
                    break
            else:
                return          # 선이 스스로 꼬인 도형. 남은 부분은 포기한다

    def prism(self, outline: list, base: float, top: float) -> None:
        """다각형 바닥을 가진 건물."""
        for a, b in zip(outline, outline[1:] + outline[:1]):
            self.quad((*a, base), (*b, base), (*b, top), (*a, top))
        self.polygon(outline, top)

    def strip(self, line: list, width: float, z: float) -> None:
        """꺾인 선을 따라가는 띠(도로). 이음매는 팔각형으로 메운다."""
        for (ax, ay), (bx, by) in zip(line, line[1:]):
            size = math.hypot(bx - ax, by - ay)
            if size:
                nx, ny = -(by - ay) / size * width / 2, (bx - ax) / size * width / 2
                self.quad((ax - nx, ay - ny, z), (bx - nx, by - ny, z), (bx + nx, by + ny, z), (ax + nx, ay + ny, z))
        for x, y in line[1:-1]:
            self.polygon([(x + width / 2 * math.cos(k * math.pi / 4), y + width / 2 * math.sin(k * math.pi / 4))
                          for k in range(8)], z)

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


def turn(a, b, c) -> float:
    """a -> b -> c 가 왼쪽으로 돌면 양수."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def counterclockwise(outline: list) -> list:
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(outline, outline[1:] + outline[:1]))
    return outline if area > 0 else outline[::-1]


def inside(x: float, y: float, outline: list) -> bool:
    hit = False
    for (ax, ay), (bx, by) in zip(outline, outline[1:] + outline[:1]):
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            hit = not hit
    return hit


def distance(x: float, y: float, outline: list) -> float:
    """점에서 다각형까지의 거리. 안에 있으면 0."""
    if inside(x, y, outline):
        return 0.0
    best = math.inf
    for (ax, ay), (bx, by) in zip(outline, outline[1:] + outline[:1]):
        size = (bx - ax) ** 2 + (by - ay) ** 2
        t = max(0.0, min(1.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / size)) if size else 0.0
        best = min(best, math.hypot(ax + t * (bx - ax) - x, ay + t * (by - ay) - y))
    return best


def load_map(path: Path, place: dict | None) -> dict | None:
    """지도 파일을 읽어 이륙 지점이 원점이 되도록 옮긴다. 지도에서 먼 곳이면 None."""
    if not place or not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    kx = KX * math.cos(math.radians(data["lat"]))
    dx, dy = (place["lon"] - data["lon"]) * kx, (place["lat"] - data["lat"]) * KY
    if math.hypot(dx, dy) > MAP_RANGE:
        return None

    def move(points: list) -> list:
        return [(round(x - dx, 2), round(y - dy, 2)) for x, y in points]

    return {"radius": data["radius"], "trees": move(data["trees"]),
            "buildings": [{**b, "outline": counterclockwise(move(b["outline"]))} for b in data["buildings"]],
            "roads": [{**r, "line": move(r["line"])} for r in data["roads"]],
            "green": [counterclockwise(move(g)) for g in data["green"]],
            "water": [counterclockwise(move(w)) for w in data["water"]]}


def tallest_near(data: dict, x: float, y: float, radius: float) -> float:
    """원 안에 걸치는 가장 높은 건물의 높이. 표적이 건물에 파묻히지 않는지 볼 때 쓴다."""
    return max((b["height"] for b in data["buildings"] if distance(x, y, b["outline"]) < radius), default=0.0)


def add_tree(mesh: dict[str, Mesh], rng: random.Random, x: float, y: float) -> None:
    h, r = rng.uniform(5, 10), rng.uniform(1.6, 2.8)
    mesh["trunk"].cone(x, y, 0, 0.22, 0.16, h * 0.35, 5)
    leaf = mesh[rng.choice(("leaf_dark", "leaf_light"))]
    if rng.random() < 0.35:                                     # 침엽수
        leaf.cone(x, y, h * 0.2, r, 0, h * 0.8, 7)
    else:                                                       # 활엽수: 가운데가 부푼 모양
        leaf.cone(x, y, h * 0.3, r * 0.55, r, h * 0.25, 7)
        leaf.cone(x, y, h * 0.55, r, r * 0.6, h * 0.28, 7)
        leaf.cone(x, y, h * 0.83, r * 0.6, 0, h * 0.17, 7)


def city(data: dict, seed: int, open_radius: float = 40) -> dict[str, Mesh]:
    """지도대로 세운 도시. 이륙 지점에서 open_radius 안에는 나무를 두지 않는다."""
    rng = random.Random(seed)
    mesh = {name: Mesh() for name in COLORS}
    walls = [name for name in COLORS if name.startswith("building_")]
    boxes = []
    for b in data["buildings"]:
        mesh[rng.choice(walls)].prism(b["outline"], b["base"], b["height"])
        xs, ys = [p[0] for p in b["outline"]], [p[1] for p in b["outline"]]
        boxes.append((min(xs), max(xs), min(ys), max(ys), b["outline"]))
    for r in data["roads"]:
        mesh["road"].strip(r["line"], r["width"], 0.08)
        if r["width"] >= 11:                                    # 큰길에는 가운데 점선을 긋는다
            for (ax, ay), (bx, by) in zip(r["line"], r["line"][1:]):
                size, s = math.hypot(bx - ax, by - ay), 4.0
                while s + 4 < size:
                    ux, uy = (bx - ax) / size, (by - ay) / size
                    mesh["marking"].strip([(ax + ux * s, ay + uy * s), (ax + ux * (s + 4), ay + uy * (s + 4))], 0.25, 0.12)
                    s += 12
    for kind, z in (("green", 0.03), ("water", 0.05)):
        for outline in data[kind]:
            mesh[kind].polygon(outline, z)

    def free(x: float, y: float) -> bool:
        return math.hypot(x, y) > open_radius and not any(
            x0 < x < x1 and y0 < y < y1 and inside(x, y, o) for x0, x1, y0, y1, o in boxes)

    spots = list(data["trees"])
    for outline in data["green"]:                               # 녹지에는 100㎡ 에 한 그루꼴로 심는다
        xs, ys = [p[0] for p in outline], [p[1] for p in outline]
        for _ in range(int((max(xs) - min(xs)) * (max(ys) - min(ys)) / 100)):
            x, y = rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))
            if math.hypot(x, y) < data["radius"] and inside(x, y, outline):
                spots.append((x, y))
    for x, y in spots:
        if free(x, y):
            add_tree(mesh, rng, x, y)
    return mesh


def peaks(cfg: dict, place: dict, inner: float) -> Mesh:
    """실제 위치와 높이에 세운 산봉우리. 모양은 둥글게 단순화했다. inner(지도 범위) 안쪽은 평지로 둔다."""
    kx, step, reach = KX * math.cos(math.radians(place["lat"])), 100, 45
    tops = [((p["lon"] - place["lon"]) * kx, (p["lat"] - place["lat"]) * KY, p["height"] - place["alt"], p["spread"])
            for p in cfg]

    def point(i: int, j: int) -> tuple[float, float, float]:
        x, y = i * step, j * step
        z = max(h * math.exp(-((x - px) ** 2 + (y - py) ** 2) / (2 * s * s)) for px, py, h, s in tops)
        edge = max(0.0, min(1.0, (math.hypot(x, y) - inner - 150) / 400))
        return x, y, z * edge * edge * (3 - 2 * edge) - 6

    mesh = Mesh()
    grid = {(i, j): point(i, j) for i in range(-reach, reach + 1) for j in range(-reach, reach + 1)}
    for i in range(-reach, reach):
        for j in range(-reach, reach):
            corners = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
            if max(c[2] for c in corners) > 0:
                mesh.quad(*corners)
    return mesh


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
        add_tree(mesh, rng, x, y)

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


def write(cfg: dict, folder: Path, ground: list[float] | None, place: dict | None = None,
          data: dict | None = None) -> str:
    """OBJ 파일들을 folder 에 쓰고, 월드에 넣을 XML 을 돌려준다.

    ground 는 지면 색 (산을 같은 계열로 칠한다). data 는 load_map 의 결과이고, 없으면 가상 마을을 만든다."""
    folder.mkdir(parents=True, exist_ok=True)
    seed = cfg.get("seed", 0)
    colors = {**COLORS, "hills": tuple(0.75 * v for v in (ground or (0.4, 0.48, 0.34)))}
    visuals = []
    if data:
        meshes = {**city(data, seed), "hills": peaks(cfg["peaks"], place, data["radius"])}
    else:
        meshes = {**town(cfg, seed), "hills": hills(cfg["hills"], seed)}
    for name, mesh in meshes.items():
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
