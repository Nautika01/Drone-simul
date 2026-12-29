"""표적으로 쓸, 날갯짓하는 갈매기를 만든다. Gazebo 의 actor(뼈대 애니메이션)로 원을 그리며 난다.

날개는 어깨와 손목 두 곳에서 꺾인다. FLAPS 번 날갯짓하고 GLIDE 초 동안 활공하기를 되풀이한다.
크기는 실제 큰 갈매기에 맞췄다: 날개폭 약 1.4m, 몸길이 약 0.6m. 앞이 +X, 왼쪽이 +Y, 위가 +Z.

색과 뼈마다 메시를 따로 나눈다. 한 메시에 뼈가 여러 개면 정답 센서(boundingbox_camera)가 뼈를 헷갈려
정답 박스가 실제보다 커진다 (Gazebo Harmonic 8.16 에서 확인).
이 파일은 표준 라이브러리만 쓴다.
"""

from __future__ import annotations

import math
from pathlib import Path

import aircraft

FOLDER = Path(__file__).resolve().parents[1] / "worlds" / "birds"
FLAPS, GLIDE = 5, 1.0
FLAP_STEPS = 16      # 날갯짓 한 번을 나누는 장면 수
ORBIT_STEPS = 48     # 원 한 바퀴를 나누는 점의 수
COLORS = {"body": "0.92 0.92 0.90", "wing": "0.45 0.47 0.50", "tip": "0.08 0.08 0.09", "beak": "0.85 0.60 0.15"}

# 몸통 단면: (x, 반지름 y, 반지름 z, 가운데 높이)
BODY = [(-0.20, 0.018, 0.012, 0.012), (-0.12, 0.045, 0.040, 0.005), (0.00, 0.066, 0.064, 0.000), (0.10, 0.062, 0.062, 0.004),
        (0.17, 0.043, 0.045, 0.018), (0.22, 0.037, 0.038, 0.026), (0.26, 0.026, 0.027, 0.025), (0.28, 0.010, 0.012, 0.022)]
BEAK = [(0.275, 0.011, 0.012, 0.022), (0.33, 0.002, 0.002, 0.014)]
TAIL = [(-0.31, 0.085, 0.003, 0.010), (-0.24, 0.050, 0.006, 0.012), (-0.16, 0.034, 0.020, 0.008)]
# 날개 단면: (어깨에서 날개를 따라 잰 거리, 앞전 x, 폭)
SHOULDER = (0.03, 0.03)   # 몸 가운데에서 옆으로, 위로
WRIST, TIP = 0.28, 0.52   # 손목과, 검은 날개 끝이 시작되는 곳
WING = [(0.00, 0.085, 0.17), (0.14, 0.115, 0.18), (WRIST, 0.130, 0.165), (0.42, 0.095, 0.125), (TIP, 0.050, 0.095), (0.66, -0.045, 0.02)]
AIRFOIL = [(0.0, 0.0), (0.12, 0.055), (0.4, 0.065), (1.0, 0.0), (0.4, -0.03), (0.12, -0.04)]   # (앞전에서부터, 두께)
BONES = ("body", "in_l", "out_l", "in_r", "out_r")
IDENTITY = (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)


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


def _wing(side: int, start: float, end: float) -> list[tuple]:
    """수평으로 편 날개의 한 토막."""
    return _loft([[(lead - u * chord, side * (SHOULDER[0] + s), SHOULDER[1] + t * chord) for u, t in AIRFOIL]
                  for s, lead, chord in WING if start <= s <= end])


def meshes() -> dict[tuple[str, str], list[tuple]]:
    """날개를 편 자세의 삼각형 목록. 열쇠는 (색, 뼈)."""
    out = {("body", "body"): _tube(BODY) + _tube(TAIL), ("beak", "body"): _tube(BEAK)}
    for name, side in (("l", 1), ("r", -1)):
        out["wing", f"in_{name}"] = _wing(side, 0.0, WRIST)
        out["wing", f"out_{name}"] = _wing(side, WRIST, TIP)
        out["tip", f"out_{name}"] = _wing(side, TIP, 1.0)
    return out


GLIDE_ANGLES = (8.0, -12.0)   # 활공할 때. (안쪽 날개가 들린 각도, 바깥 날개가 안쪽보다 더 들린 각도)


def wing_angles(phase: float) -> tuple[float, float]:
    """날갯짓 한 번 안의 위치(0~1)에 따른 날개 각도. 바깥 날개는 조금 늦게 따라가서, 올릴 때는 처지고 내릴 때는 펴진다."""
    w = 2 * math.pi * phase
    return 8.0 + 34.0 * math.sin(w), -12.0 + 12.0 * math.sin(w) - 20.0 * math.cos(w)


def keyframes(flap_hz: float) -> list[tuple[float, tuple[float, float]]]:
    """(시각, 날개 각도) 목록. 날갯짓한 뒤 활공하고, 처음 자세로 돌아와 이어진다."""
    steps = FLAPS * FLAP_STEPS
    frames = [(i / FLAP_STEPS / flap_hz, wing_angles(i / FLAP_STEPS)) for i in range(steps + 1)]
    end = FLAPS / flap_hz
    return [*frames, (end + 0.15, GLIDE_ANGLES), (end + GLIDE - 0.15, GLIDE_ANGLES), (end + GLIDE, wing_angles(0))]


def _bone_matrix(bone: str, angles: tuple[float, float], scale: float) -> tuple:
    """부모 뼈 기준 위치와 회전 (4x4, 행 우선)."""
    if bone == "body":
        return IDENTITY
    side = 1 if bone.endswith("l") else -1
    inner = bone.startswith("in")
    a = math.radians(side * angles[0 if inner else 1])
    y, z = (side * SHOULDER[0], SHOULDER[1]) if inner else (side * WRIST, 0.0)
    return (1, 0, 0, 0, 0, math.cos(a), -math.sin(a), y * scale, 0, math.sin(a), math.cos(a), z * scale, 0, 0, 0, 1)


def _text(values) -> str:
    return " ".join(f"{v:.6g}" for v in values)


def _source(name: str, kind: str, values: str, count: int, stride: int, params: str) -> str:
    """COLLADA 의 숫자·이름 배열 하나. params 는 "이름:자료형" 을 빈칸으로 이은 것."""
    fields = "".join(f'<param name="{n}" type="{t}"/>' for n, t in (p.split(":") for p in params.split()))
    return (f'<source id="{name}"><{kind} id="{name}-a" count="{count * stride}">{values}</{kind}><technique_common>'
            f'<accessor source="#{name}-a" count="{count}" stride="{stride}">{fields}</accessor></technique_common></source>')


def collada(flap_hz: float, scale: float = 1.0) -> str:
    """모양, 뼈대, 날갯짓을 담은 .dae 파일 내용."""
    points, normals, joints, faces = [], [], [], {}
    for (color, bone), tris in meshes().items():
        index = []
        for a, b, c in tris:
            u, v = [b[i] - a[i] for i in range(3)], [c[i] - a[i] for i in range(3)]
            normal = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            size = math.sqrt(sum(k * k for k in normal)) or 1.0
            for p in (a, b, c):
                index += [len(points), len(normals)]
                points.append([k * scale for k in p])
                joints.append(BONES.index(bone))
            normals.append([k / size for k in normal])
        faces[f"{color}-{bone}"] = (color, index)

    origin = {"body": (0.0, 0.0)}
    for name, side in (("l", 1), ("r", -1)):
        origin[f"in_{name}"] = (side * SHOULDER[0], SHOULDER[1])
        origin[f"out_{name}"] = (side * (SHOULDER[0] + WRIST), SHOULDER[1])
    unbind = [(1, 0, 0, 0, 0, 1, 0, -origin[b][0] * scale, 0, 0, 1, -origin[b][1] * scale, 0, 0, 0, 1) for b in BONES]
    frames = keyframes(flap_hz)

    def animation(bone: str) -> str:
        n = len(frames)
        return (f'<animation id="a-{bone}">' + _source(f"a-{bone}-t", "float_array", _text(t for t, _ in frames), n, 1, "TIME:float")
                + _source(f"a-{bone}-m", "float_array", " ".join(_text(_bone_matrix(bone, a, scale)) for _, a in frames), n, 16,
                          "TRANSFORM:float4x4")
                + _source(f"a-{bone}-i", "Name_array", " ".join(["LINEAR"] * n), n, 1, "INTERPOLATION:name")
                + f'<sampler id="a-{bone}-s"><input semantic="INPUT" source="#a-{bone}-t"/><input semantic="OUTPUT" source="#a-{bone}-m"/>'
                  f'<input semantic="INTERPOLATION" source="#a-{bone}-i"/></sampler>'
                  f'<channel source="#a-{bone}-s" target="{bone}/transform"/></animation>')

    def node(bone: str, children: str = "") -> str:
        return (f'<node id="{bone}" name="{bone}" sid="{bone}" type="JOINT"><matrix sid="transform">'
                f'{_text(_bone_matrix(bone, frames[0][1], scale))}</matrix>{children}</node>')

    effects = "".join(f'<effect id="{c}-fx"><profile_COMMON><technique sid="common"><lambert><ambient><color>{rgb} 1</color></ambient>'
                      f'<diffuse><color>{rgb} 1</color></diffuse></lambert></technique></profile_COMMON></effect>' for c, rgb in COLORS.items())
    materials = "".join(f'<material id="{f}-m" name="{f}"><instance_effect url="#{c}-fx"/></material>' for f, (c, _) in faces.items())
    triangles = "".join(f'<triangles material="{f}-s" count="{len(ix) // 6}"><input semantic="VERTEX" source="#g-v" offset="0"/>'
                        f'<input semantic="NORMAL" source="#g-n" offset="1"/><p>{_text(ix)}</p></triangles>' for f, (_, ix) in faces.items())
    binding = "".join(f'<instance_material symbol="{f}-s" target="#{f}-m"/>' for f in faces)
    n, xyz = len(points), "X:float Y:float Z:float"
    return f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
<library_effects>{effects}</library_effects>
<library_materials>{materials}</library_materials>
<library_geometries><geometry id="g" name="bird"><mesh>
{_source("g-p", "float_array", _text(k for p in points for k in p), n, 3, xyz)}
{_source("g-n", "float_array", _text(k for p in normals for k in p), len(normals), 3, xyz)}
<vertices id="g-v"><input semantic="POSITION" source="#g-p"/></vertices>
{triangles}</mesh></geometry></library_geometries>
<library_controllers><controller id="c" name="Armature"><skin source="#g"><bind_shape_matrix>{_text(IDENTITY)}</bind_shape_matrix>
{_source("c-j", "Name_array", " ".join(BONES), len(BONES), 1, "JOINT:name")}
{_source("c-b", "float_array", " ".join(_text(m) for m in unbind), len(BONES), 16, "TRANSFORM:float4x4")}
{_source("c-w", "float_array", "1", 1, 1, "WEIGHT:float")}
<joints><input semantic="JOINT" source="#c-j"/><input semantic="INV_BIND_MATRIX" source="#c-b"/></joints>
<vertex_weights count="{n}"><input semantic="JOINT" source="#c-j" offset="0"/><input semantic="WEIGHT" source="#c-w" offset="1"/>
<vcount>{" ".join(["1"] * n)}</vcount><v>{" ".join(f"{j} 0" for j in joints)}</v></vertex_weights></skin></controller></library_controllers>
<library_animations>{"".join(animation(b) for b in BONES)}</library_animations>
<library_visual_scenes><visual_scene id="s" name="s"><node id="Armature" name="Armature" type="NODE">
{node("body", node("in_l", node("out_l")) + node("in_r", node("out_r")))}
<node id="mesh" name="mesh" type="NODE"><instance_controller url="#c"><skeleton>#body</skeleton><bind_material><technique_common>{binding}</technique_common></bind_material></instance_controller></node>
</node></visual_scene></library_visual_scenes><scene><instance_visual_scene url="#s"/></scene></COLLADA>
"""


def actor_xml(t: dict, folder: Path = FOLDER) -> str:
    """표적 설정(center, radius, altitude, speed, flap_hz ...)대로 원을 도는 새. 모양 파일도 만든다."""
    folder.mkdir(parents=True, exist_ok=True)
    path = (folder / f"{t['name']}.dae").resolve()
    path.write_text(collada(float(t.get("flap_hz", 3.0)), float(t.get("scale", 1.0))), encoding="utf-8")
    lap = 2 * math.pi * t["radius"] / t["speed"]
    turn = -360 if t.get("clockwise") else 360
    points = []
    for i in range(ORBIT_STEPS + 1):
        pose, _, _ = aircraft.orbit(tuple(t["center"]), t["radius"], t["altitude"], t["speed"],
                                    t.get("start_deg", 0) + turn * i / ORBIT_STEPS, t.get("clockwise", False), bank=True)
        points.append(f"          <waypoint><time>{lap * i / ORBIT_STEPS:.4f}</time><pose>{pose}</pose></waypoint>")
    return f"""    <actor name="{t['name']}">
      <skin><filename>file://{path}</filename></skin>
      <animation name="fly"><filename>file://{path}</filename></animation>
      <script>
        <loop>true</loop>
        <auto_start>true</auto_start>
        <trajectory id="0" type="fly">
{chr(10).join(points)}
        </trajectory>
      </script>
      <plugin filename="gz-sim-label-system" name="gz::sim::systems::Label"><label>{t['label']}</label></plugin>
    </actor>"""
