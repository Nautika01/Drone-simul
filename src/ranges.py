"""하늘 감시 월드에서 표적의 실제 위치·거리와, 그 위치가 화면 어디에 보이는지를 계산한다.

표적은 정해진 원을 일정한 속도로 돌기 때문에, 시뮬 시각만 알면 위치를 계산할 수 있다 (정답 센서 없이도).
이것으로 '몇 m 거리에서 처음 탐지했는가' 같은 조기경보 지표를 낸다.

좌표: x 는 카메라 정면(동쪽), y 는 왼쪽(북쪽), z 는 위. 카메라는 원점 위 height_m 에 있다.
이 파일은 표준 라이브러리만 쓴다.
"""

from __future__ import annotations

import math


def position(motion: dict, t: float) -> tuple[float, float, float]:
    """시뮬 시각 t(초)의 표적 위치. 원을 도는 표적과 직선으로 나는 표적(type: line)을 다룬다."""
    if motion.get("type") == "line":
        heading = math.radians(motion["heading_deg"])
        x0, y0 = motion["start"]
        return (x0 + motion["speed"] * t * math.cos(heading), y0 + motion["speed"] * t * math.sin(heading),
                motion["altitude"])
    rate = motion["speed"] / motion["radius"] * (-1 if motion.get("clockwise") else 1)
    a = math.radians(motion.get("start_deg", 0)) + rate * t
    cx, cy = motion["center"]
    return cx + motion["radius"] * math.cos(a), cy + motion["radius"] * math.sin(a), motion["altitude"]


def time_of_closest(motion: dict, camera: dict, after: float) -> float:
    """after 이후에 표적이 카메라에 가장 가까워지는 시각.

    화면 밖으로 나간 뒤의 일이라도 움직임을 알고 있으므로 계산할 수 있다 (경보 시간을 재는 데 쓴다).
    """
    if motion.get("type") == "line":
        if motion["speed"] <= 0:
            return after
        heading = math.radians(motion["heading_deg"])
        x0, y0 = motion["start"]
        # 진행 방향으로 카메라 바로 옆(또는 위)을 지나는 순간
        t = -(x0 * math.cos(heading) + y0 * math.sin(heading)) / motion["speed"]
        return max(after, t)
    rate = motion["speed"] / motion["radius"] * (-1 if motion.get("clockwise") else 1)
    if rate == 0:
        return after
    cx, cy = motion["center"]
    toward_camera = math.atan2(-cy, -cx)                    # 원 위에서 카메라에 가장 가까운 지점의 각도
    period = 2 * math.pi / abs(rate)
    t = (toward_camera - math.radians(motion.get("start_deg", 0))) / rate
    return t + math.ceil((after - t) / period - 1e-9) * period


def camera_position(camera: dict) -> tuple[float, float, float]:
    return 0.0, 0.0, float(camera.get("height_m", 1.5))


def distance(camera: dict, point: tuple[float, float, float]) -> float:
    cx, cy, cz = camera_position(camera)
    return math.sqrt((point[0] - cx) ** 2 + (point[1] - cy) ** 2 + (point[2] - cz) ** 2)


def project(camera: dict, point: tuple[float, float, float]) -> tuple[float, float] | None:
    """실제 위치가 화면의 어느 픽셀에 보이는지. 카메라 뒤쪽이면 None."""
    cx, cy, cz = camera_position(camera)
    dx, dy, dz = point[0] - cx, point[1] - cy, point[2] - cz
    yaw = math.radians(camera.get("yaw_deg", 0))
    up = math.radians(camera.get("pitch_up_deg", 0))
    # 카메라가 보는 방향으로 좌표를 돌린다: 먼저 좌우(yaw), 그다음 위아래(pitch)
    fx, fy = dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)
    forward = fx * math.cos(up) + dz * math.sin(up)
    above = -fx * math.sin(up) + dz * math.cos(up)
    if forward <= 0.1:
        return None
    focal = (camera["width"] / 2) / math.tan(camera["hfov_rad"] / 2)
    return camera["width"] / 2 - focal * fy / forward, camera["height"] / 2 - focal * above / forward


def angles_from_pixel(camera: dict, u: float, v: float) -> tuple[float, float]:
    """화면의 한 점이 가리키는 방향: 방위(도, 정면 0, 왼쪽 +)와 올려다보는 각도(도).

    카메라 한 대로는 방향만 알 수 있고 거리는 알 수 없다 (같은 방향의 가까운 작은 물체와 먼 큰 물체가 같은 점에 보인다).
    """
    focal = (camera["width"] / 2) / math.tan(camera["hfov_rad"] / 2)
    left, above = (camera["width"] / 2 - u) / focal, (camera["height"] / 2 - v) / focal
    up, yaw = math.radians(camera.get("pitch_up_deg", 0)), math.radians(camera.get("yaw_deg", 0))
    fx, dz = math.cos(up) - above * math.sin(up), math.sin(up) + above * math.cos(up)
    dx, dy = fx * math.cos(yaw) - left * math.sin(yaw), fx * math.sin(yaw) + left * math.cos(yaw)
    return math.degrees(math.atan2(dy, dx)), math.degrees(math.atan2(dz, math.hypot(dx, dy)))


def bearing_elevation(camera: dict, point: tuple[float, float, float]) -> tuple[float, float]:
    """카메라에서 본 방위(도, 정면 0, 왼쪽 +)와 올려다보는 각도(도)."""
    cx, cy, cz = camera_position(camera)
    dx, dy, dz = point[0] - cx, point[1] - cy, point[2] - cz
    return math.degrees(math.atan2(dy, dx)), math.degrees(math.atan2(dz, math.hypot(dx, dy)))
