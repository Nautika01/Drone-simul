"""표적으로 쓸 갈매기 모양을 만든다. 날개 자세가 세 가지다: bird_up(올림), bird_glide(폄), bird_down(내림).

날갯짓은 하지 않는다. 모델은 사진을 한 장씩 보므로, 자세가 다른 새를 섞어 날려 여러 장면을 만든다.
크기는 실제 큰 갈매기에 맞췄다: 날개폭 약 1.4m(폈을 때), 몸길이 약 0.6m. 앞이 +X, 왼쪽이 +Y, 위가 +Z.
이 파일은 표준 라이브러리만 쓴다.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "worlds" / "birds"
WINGS = {"bird_up": (42, 24), "bird_glide": (10, -4), "bird_down": (-16, -38)}   # 안쪽, 바깥쪽 날개가 들린 각도
COLORS = {"body": "0.92 0.92 0.90", "wing": "0.45 0.47 0.50", "tip": "0.08 0.08 0.09", "beak": "0.85 0.60 0.15"}

# 몸통 단면: (x, 반지름 y, 반지름 z, 가운데 높이)
BODY = [(-0.20, 0.018, 0.012, 0.012), (-0.12, 0.045, 0.040, 0.005), (0.00, 0.066, 0.064, 0.000), (0.10, 0.062, 0.062, 0.004),
        (0.17, 0.043, 0.045, 0.018), (0.22, 0.037, 0.038, 0.026), (0.26, 0.026, 0.027, 0.025), (0.28, 0.010, 0.012, 0.022)]
BEAK = [(0.275, 0.011, 0.012, 0.022), (0.33, 0.002, 0.002, 0.014)]
TAIL = [(-0.31, 0.085, 0.003, 0.010), (-0.24, 0.050, 0.006, 0.012), (-0.16, 0.034, 0.020, 0.008)]
# 날개 단면: (몸에서 날개를 따라 잰 거리, 앞전 x, 폭)
WRIST = 0.28
WING = [(0.00, 0.085, 0.17), (0.14, 0.115, 0.18), (WRIST, 0.130, 0.165), (0.42, 0.095, 0.125), (0.52, 0.050, 0.095), (0.66, -0.045, 0.02)]
TIP_FROM = 0.52
AIRFOIL = [(0.0, 0.0), (0.12, 0.055), (0.4, 0.065), (1.0, 0.0), (0.4, -0.03), (0.12, -0.04)]   # (앞전에서부터, 두께)


def _loft(rings: list[list[tuple]]) -> list[tuple]:
    """단면들을 이어 붙이고 양 끝을 막는다. 면은 바깥을 본다."""
    n, tris = len(rings[0]), []
    for a, b in zip(rings, rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            tris += [(a[i], b[i], b[j]), (a[i], b[j], a[j])]
    for i in range(1, n - 1):
        tris += [(rings[0][0], rings[0][i], rings[0][i + 1]), (rings[-1][0], rings[-1][i + 1], rings[-1][i])]
    volume = sum(a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
                 for a, b, c in tris)
    return tris if volume > 0 else [(a, c, b) for a, b, c in tris]


def _tube(sections: list[tuple], sides: int = 14) -> list[tuple]:
    return _loft([[(x, ry * math.cos(2 * math.pi * k / sides), z + rz * math.sin(2 * math.pi * k / sides)) for k in range(sides)]
                  for x, ry, rz, z in sections])


def _wing(side: int, inner: float, outer: float, start: float, end: float) -> list[tuple]:
    rings = []
    for s, lead, chord in WING:
        if not start <= s <= end:
            continue
        a, b = math.radians(inner), math.radians(outer)
        y = 0.03 + min(s, WRIST) * math.cos(a) + max(0.0, s - WRIST) * math.cos(b)
        z = 0.03 + min(s, WRIST) * math.sin(a) + max(0.0, s - WRIST) * math.sin(b)
        rings.append([(lead - u * chord, side * y, z + t * chord) for u, t in AIRFOIL])
    return _loft(rings)


def meshes(pose: str) -> dict[str, list[tuple]]:
    """색깔별 삼각형 목록."""
    inner, outer = WINGS[pose]
    wing = lambda start, end: _wing(1, inner, outer, start, end) + _wing(-1, inner, outer, start, end)  # noqa: E731
    return {"body": _tube(BODY) + _tube(TAIL), "wing": wing(0.0, TIP_FROM), "tip": wing(TIP_FROM, 1.0), "beak": _tube(BEAK)}


def visuals(pose: str, folder: Path = FOLDER) -> list[dict]:
    """모양 파일을 만들고, aircraft.collect_visuals 와 같은 형식으로 돌려준다."""
    from aircraft import IDENTITY
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for part, tris in meshes(pose).items():
        lines = []
        for n, (a, b, c) in enumerate(tris):
            u, v = [b[i] - a[i] for i in range(3)], [c[i] - a[i] for i in range(3)]
            normal = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            size = math.sqrt(sum(k * k for k in normal)) or 1.0
            lines += [f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" for p in (a, b, c)]
            lines += ["vn " + " ".join(f"{k / size:.4f}" for k in normal), "f " + " ".join(f"{3 * n + k}//{n + 1}" for k in (1, 2, 3))]
        path = (folder / f"{pose}_{part}.obj").resolve()
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        color = f"{COLORS[part]} 1"
        out.append({"pose": IDENTITY, "geometry": ET.fromstring(f"<geometry><mesh><uri>file://{path}</uri></mesh></geometry>"),
                    "material": ET.fromstring(f"<material><ambient>{color}</ambient><diffuse>{color}</diffuse></material>")})
    return out
