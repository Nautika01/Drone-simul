"""PX4 기체 모델에서 '겉모습'만 뽑아, 조종 장치 없이 하늘을 나는 표적 모델을 만든다.

PX4 의 기체 모델(x500, rc_cessna, standard_vtol ...)은 모터·센서·조종 플러그인이 붙어 있어 PX4 없이는 날지 못한다.
탐지 표적으로는 모양만 있으면 되므로, 모델 파일에서 보이는 부분(visual)만 모아 하나의 덩어리로 합치고,
정해진 속도로 움직이게 하는 플러그인(VelocityControl)을 붙인다. 중력은 끈다.

이 파일은 표준 라이브러리만 쓴다 (run_sim.sh / run_sky.sh 가 가상환경 밖에서 실행하기 때문).
"""

from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path

Pose = tuple[list[float], list[list[float]]]  # (위치, 3x3 회전행렬)
IDENTITY: Pose = ([0.0, 0.0, 0.0], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def rotation(roll: float, pitch: float, yaw: float) -> list[list[float]]:
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def to_rpy(r: list[list[float]]) -> tuple[float, float, float]:
    pitch = -math.asin(max(-1.0, min(1.0, r[2][0])))
    if abs(r[2][0]) > 0.999999:   # 위나 아래를 똑바로 볼 때
        return 0.0, pitch, math.atan2(-r[0][1], r[1][1])
    return math.atan2(r[2][1], r[2][2]), pitch, math.atan2(r[1][0], r[0][0])


def parse_pose(text: str | None, degrees: bool = False) -> Pose:
    values = [float(v) for v in (text or "").split()] + [0.0] * 6
    x, y, z, roll, pitch, yaw = values[:6]
    if degrees:
        roll, pitch, yaw = (math.radians(v) for v in (roll, pitch, yaw))
    return [x, y, z], rotation(roll, pitch, yaw)


def compose(a: Pose, b: Pose) -> Pose:
    """a 좌표계 안에 놓인 b 를 바깥 좌표계로 옮긴다."""
    (pa, ra), (pb, rb) = a, b
    pos = [pa[i] + sum(ra[i][k] * pb[k] for k in range(3)) for i in range(3)]
    rot = [[sum(ra[i][k] * rb[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return pos, rot


def pose_text(pose: Pose, scale: float = 1.0) -> str:
    pos, rot = pose
    return " ".join(f"{v:.5f}" for v in [*(p * scale for p in pos), *to_rpy(rot)])


def _element_pose(element: ET.Element) -> tuple[Pose, str | None]:
    node = element.find("pose")
    if node is None:
        return IDENTITY, None
    return parse_pose(node.text, node.get("degrees") == "true"), node.get("relative_to")


def _find_model(models_dir: Path, uri: str) -> Path | None:
    if not uri.startswith("model://"):
        return None
    path = models_dir / uri[len("model://"):] / "model.sdf"
    return path if path.is_file() else None


def collect_visuals(models_dir: str | Path, name: str, _base: Pose = IDENTITY, _depth: int = 0) -> list[dict]:
    """모델과 그 안에 포함된 모델에서 보이는 부분을 모두 모은다. 각 항목: {"pose", "geometry", "material"}"""
    models_dir = Path(models_dir)
    path = models_dir / name / "model.sdf"
    if not path.is_file():
        raise SystemExit(f"기체 모델을 찾지 못했습니다: {path}")
    model = ET.parse(path).getroot().find("model")
    if model is None or _depth > 4:
        return []

    out: list[dict] = []
    for include in model.findall("include"):
        target = _find_model(models_dir, (include.findtext("uri") or "").strip())
        if target is not None:
            pose, _ = _element_pose(include)
            out += collect_visuals(models_dir, target.parent.name, compose(_base, pose), _depth + 1)

    # 링크와 관절의 위치를 모델 기준으로 푼다 (pose 의 relative_to 를 따라간다)
    frames = {}
    for kind in ("link", "joint", "frame"):
        for el in model.findall(kind):
            pose, relative = _element_pose(el)
            if kind == "joint" and relative is None:
                relative = (el.findtext("child") or "").strip() or None
            frames[el.get("name")] = (pose, relative)

    def resolve(frame: str, seen: tuple = ()) -> Pose:
        if frame not in frames or frame in seen:
            return IDENTITY
        pose, relative = frames[frame]
        return compose(resolve(relative, (*seen, frame)), pose) if relative else pose

    for link in model.findall("link"):
        link_pose = compose(_base, resolve(link.get("name")))
        for visual in link.findall("visual"):
            geometry = visual.find("geometry")
            if geometry is None:
                continue
            pose, _ = _element_pose(visual)
            geometry = copy.deepcopy(geometry)
            for uri in geometry.iter("uri"):
                # 모델 폴더 기준의 상대 경로는 월드 파일에 옮겨 적으면 못 찾으므로 모델 이름을 붙여 준다
                if uri.text and "://" not in uri.text and not uri.text.startswith("/"):
                    uri.text = f"model://{name}/{uri.text.strip()}"
            material = visual.find("material")
            if material is not None:
                material = copy.deepcopy(material)
                for script in material.findall("script"):   # 옛 Gazebo 재질 스크립트는 지금 버전에서 못 읽는다
                    material.remove(script)
            out.append({"pose": compose(link_pose, pose), "geometry": geometry, "material": material})
    return out


def _scaled_geometry(geometry: ET.Element, scale: float) -> str:
    geometry = copy.deepcopy(geometry)
    if scale != 1.0:
        mesh = geometry.find("mesh")
        if mesh is not None:
            node = mesh.find("scale")
            if node is None:
                node = ET.SubElement(mesh, "scale")
                node.text = "1 1 1"
            node.text = " ".join(f"{float(v) * scale:.6g}" for v in node.text.split())
        for tag, fields in (("box", ["size"]), ("cylinder", ["radius", "length"]), ("sphere", ["radius"]),
                            ("capsule", ["radius", "length"]), ("ellipsoid", ["radii"])):
            shape = geometry.find(tag)
            if shape is not None:
                for field in fields:
                    node = shape.find(field)
                    if node is not None and node.text:
                        node.text = " ".join(f"{float(v) * scale:.6g}" for v in node.text.split())
    return ET.tostring(geometry, encoding="unicode").strip()


def flying_model_xml(name: str, visuals: list[dict], pose: str, linear: tuple[float, float, float],
                     angular: tuple[float, float, float], label: int = 0, scale: float = 1.0) -> str:
    """보이는 부분만 가진 모델을 만든다. linear 와 angular 는 기체 기준(앞, 왼쪽, 위 축)의 속도와 회전 속도(rad/s)."""
    parts = []
    for i, v in enumerate(visuals):
        material = ET.tostring(v["material"], encoding="unicode").strip() if v["material"] is not None else ""
        parts.append(f"""        <visual name="v{i}">
          <pose>{pose_text(v['pose'], scale)}</pose>
          {_scaled_geometry(v['geometry'], scale)}
          {material}
        </visual>""")
    label_xml = ""
    if label:
        label_xml = (f'\n      <plugin filename="gz-sim-label-system" name="gz::sim::systems::Label">'
                     f"<label>{label}</label></plugin>")
    return f"""    <model name="{name}">
      <pose>{pose}</pose>
      <link name="body">
        <gravity>false</gravity>
        <inertial><mass>1</mass><inertia><ixx>1</ixx><iyy>1</iyy><izz>1</izz></inertia></inertial>
{chr(10).join(parts)}
      </link>
      <plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl">
        <initial_linear>{linear[0]:.4f} {linear[1]:.4f} {linear[2]:.4f}</initial_linear>
        <initial_angular>{angular[0]:.5f} {angular[1]:.5f} {angular[2]:.5f}</initial_angular>
      </plugin>{label_xml}
    </model>"""


def line(start: tuple[float, float], heading_deg: float, altitude: float,
         speed: float) -> tuple[str, tuple[float, float, float], tuple[float, float, float]]:
    """한 방향으로 곧게 나는 움직임. (처음 자세, 기체 기준 속도, 회전 속도) 를 돌려준다."""
    return (f"{start[0]:.3f} {start[1]:.3f} {altitude:.3f} 0 0 {math.radians(heading_deg):.5f}",
            (speed, 0.0, 0.0), (0.0, 0.0, 0.0))


MAX_BANK = math.radians(50)


def bank_angle(speed: float, radius: float) -> float:
    """수평 선회에 필요한 기울기(rad). 빠르고 급하게 돌수록 크다."""
    return min(MAX_BANK, math.atan2(speed * speed, 9.81 * radius))


def orbit(center: tuple[float, float], radius: float, altitude: float, speed: float, start_deg: float = 0.0,
          clockwise: bool = False, bank: bool = False) -> tuple[str, tuple[float, float, float], tuple[float, float, float]]:
    """원을 그리며 도는 움직임. (처음 자세, 기체 기준 속도, 기체 기준 회전 속도) 를 돌려준다.

    bank 를 켜면 선회 방향으로 기체를 기울인다(고정익처럼). 기울어진 채로 수평 원을 유지하도록
    회전 속도를 기체 축으로 나눠 준다: 위에서 본 회전 w 는 기체 기준으로 (0, w·sin(기울기), w·cos(기울기)).
    """
    a = math.radians(start_deg)
    x, y = center[0] + radius * math.cos(a), center[1] + radius * math.sin(a)
    heading = a + (-math.pi / 2 if clockwise else math.pi / 2)   # 원의 접선 방향
    yaw_rate = (-1 if clockwise else 1) * speed / radius
    # 왼쪽으로 돌 때(yaw_rate > 0) 왼쪽 날개가 내려가야 한다. SDF 의 roll 은 양수일 때 오른쪽 날개가 내려간다
    roll = -math.copysign(bank_angle(speed, radius), yaw_rate) if bank and speed > 0 else 0.0
    angular = (0.0, yaw_rate * math.sin(roll), yaw_rate * math.cos(roll))
    return f"{x:.3f} {y:.3f} {altitude:.3f} {roll:.5f} 0 {heading:.5f}", (speed, 0.0, 0.0), angular
