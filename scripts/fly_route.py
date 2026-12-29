#!/usr/bin/env python3
"""정해진 경로를 자동으로 비행한다 (이륙 -> 경로 -> 출발점 복귀 -> 착륙).

매번 같은 경로를 날기 때문에, 탐지 모델이나 기준값을 바꿨을 때 전후를 공정하게 비교할 수 있다.
경로는 config/route.json 에서 바꾼다. 시뮬레이션이 켜져 있어야 하고, QGC 는 없어도 된다
(켜 두면 지도에서 비행을 볼 수 있다).

사용 예:
  python3 scripts/fly_route.py              # 기본 경로
  python3 scripts/fly_route.py --dry-run    # 날지 않고 경유 지점만 출력
  python3 scripts/fly_route.py --route config/route.json --speed 2

중간에 Ctrl+C 를 누르면 드론은 출발점으로 복귀(RTL)한다.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

ROUTE = Path(__file__).resolve().parents[1] / "config" / "route.json"
_SERVERS: list = []  # 종료할 때 정리할 연결 보조 프로세스(mavsdk_server)
EARTH_RADIUS = 6378137.0


def log(msg: str) -> None:
    print(f"[비행] {msg}", flush=True)


def build_waypoints(route: dict) -> list[dict]:
    """경로 설정을 (east, north, alt, yaw, hold) 지점 목록으로 푼다."""
    cx, cy = route["look_at"]
    points = []
    for leg in route["legs"]:
        hold = float(leg.get("hold", 1.0))
        if leg["type"] == "point":
            points.append({"east": float(leg["east"]), "north": float(leg["north"]),
                           "alt": float(leg["alt"]), "hold": hold, **({"yaw": float(leg["yaw"])} if "yaw" in leg else {})})
        elif leg["type"] == "circle":
            step = float(leg.get("step_deg", 30))
            start = float(leg.get("start_deg", 270))
            count = int(round(360 / abs(step)))
            for i in range(count + 1):  # 시작점으로 돌아와 원을 닫는다
                bearing = math.radians(start + i * step)
                points.append({"east": cx + leg["radius"] * math.sin(bearing),
                               "north": cy + leg["radius"] * math.cos(bearing),
                               "alt": float(leg["alt"]), "hold": hold})
        else:
            raise SystemExit(f"알 수 없는 경로 종류: {leg['type']}")
    for p in points:
        if "yaw" in p:      # 지점마다 볼 방향을 직접 정한 경우
            continue
        de, dn = cx - p["east"], cy - p["north"]
        # 바라볼 지점 바로 위에 있으면 동쪽을 본다. yaw 는 북쪽 기준 시계 방향 각도
        p["yaw"] = round(math.degrees(math.atan2(de, dn)), 6) % 360 if math.hypot(de, dn) > 0.5 else 90.0
    return points


def offset_to_latlon(home_lat: float, home_lon: float, east: float, north: float) -> tuple[float, float]:
    lat = home_lat + math.degrees(north / EARTH_RADIUS)
    lon = home_lon + math.degrees(east / (EARTH_RADIUS * math.cos(math.radians(home_lat))))
    return lat, lon


def latlon_to_offset(home_lat: float, home_lon: float, lat: float, lon: float) -> tuple[float, float]:
    north = math.radians(lat - home_lat) * EARTH_RADIUS
    east = math.radians(lon - home_lon) * EARTH_RADIUS * math.cos(math.radians(home_lat))
    return east, north


def start_server(address: str) -> int:
    """연결 보조 프로세스(mavsdk_server)를 별도 세션으로 띄우고 포트 번호를 돌려준다.

    라이브러리가 알아서 띄우게 두면 터미널의 Ctrl+C 가 이 프로세스까지 죽여서,
    중단할 때 '출발점으로 복귀' 명령을 드론에 보낼 수 없게 된다. 그래서 직접 띄운다.
    """
    import mavsdk
    exe = Path(mavsdk.__file__).parent / "bin" / "mavsdk_server"
    if not exe.is_file():
        raise SystemExit(f"[비행] mavsdk_server 를 찾지 못했습니다: {exe}\n  pip install -r requirements.txt 를 다시 실행하세요.")
    with socket.socket() as probe:  # 비어 있는 포트를 하나 고른다
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen([str(exe), "-p", str(port), "--sysid", "245", "--compid", "190", address],
                              stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, start_new_session=True)
    _SERVERS.append(server)
    return port


async def wait_for_port(port: int, timeout: float) -> bool:
    """보조 프로세스는 드론을 발견한 뒤에야 연결을 받기 시작한다. 그때까지 기다린다."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            await asyncio.sleep(0.5)
    return False


async def first(stream, timeout: float, what: str):
    """텔레메트리 스트림에서 값 하나를 받는다."""
    async def _get():
        async for item in stream:
            return item
    try:
        return await asyncio.wait_for(_get(), timeout)
    except asyncio.TimeoutError:
        raise SystemExit(f"[비행] 시간 초과: {what}")


async def wait_until(stream, condition, timeout: float) -> bool:
    async def _wait():
        async for item in stream:
            if condition(item):
                return True
    try:
        return await asyncio.wait_for(_wait(), timeout)
    except asyncio.TimeoutError:
        return False


async def fly(args, waypoints: list[dict], stop: asyncio.Event) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from mavsdk import System

    log(f"시뮬레이션에 연결 중 ({args.address}) ...")
    not_found = "[비행] 드론을 찾지 못했습니다. 시뮬레이션(bash scripts/run_sim.sh)이 켜져 있는지 확인하세요."
    port = start_server(args.address)
    if not await wait_for_port(port, args.connect_timeout):
        raise SystemExit(not_found)
    drone = System(mavsdk_server_address="127.0.0.1", port=port)
    await drone.connect()
    if not await wait_until(drone.core.connection_state(), lambda s: s.is_connected, args.connect_timeout):
        raise SystemExit(not_found)

    log("위치 추정이 준비될 때까지 대기 ...")
    if not await wait_until(drone.telemetry.health(),
                            lambda h: h.is_global_position_ok and h.is_home_position_ok, 90):
        raise SystemExit("[비행] 위치 추정이 준비되지 않았습니다. 시뮬레이션을 다시 실행해 보세요.")

    home = await first(drone.telemetry.home(), 15, "출발점 위치")
    log(f"출발점: {home.latitude_deg:.6f}, {home.longitude_deg:.6f}")

    async def position():
        return await first(drone.telemetry.position(), 10, "현재 위치")

    async def goto(p: dict, label: str) -> None:
        lat, lon = offset_to_latlon(home.latitude_deg, home.longitude_deg, p["east"], p["north"])
        alt_abs = home.absolute_altitude_m + p["alt"]
        await drone.action.goto_location(lat, lon, alt_abs, p["yaw"])
        deadline = time.monotonic() + args.leg_timeout
        arrived = False
        while time.monotonic() < deadline and not stop.is_set():
            pos = await position()
            east, north = latlon_to_offset(home.latitude_deg, home.longitude_deg,
                                           pos.latitude_deg, pos.longitude_deg)
            if (math.hypot(east - p["east"], north - p["north"]) < args.arrive_radius
                    and abs(pos.relative_altitude_m - p["alt"]) < 1.0):
                arrived = True
                break
            await asyncio.sleep(0.2)
        if stop.is_set():
            return
        note = "" if arrived else "  (시간 안에 도착하지 못해 다음으로 넘어감)"
        # 카메라가 목표 방향을 볼 때까지 잠깐 기다린다 (최대 6초)
        settle_until = time.monotonic() + 6.0
        while time.monotonic() < settle_until and not stop.is_set():
            heading = await first(drone.telemetry.heading(), 10, "기수 방향")
            if abs((heading.heading_deg - p["yaw"] + 180) % 360 - 180) < 8:
                break
            await asyncio.sleep(0.2)
        try:
            await asyncio.wait_for(stop.wait(), p["hold"])
        except asyncio.TimeoutError:
            pass
        heading = await first(drone.telemetry.heading(), 10, "기수 방향")
        log(f"{label}: 동 {p['east']:6.1f}m, 북 {p['north']:6.1f}m, 고도 {p['alt']:4.1f}m, "
            f"방향 {heading.heading_deg % 360:5.1f}도 (목표 {p['yaw']:5.1f}){note}")

    takeoff_alt = waypoints[0]["alt"]
    await drone.action.set_takeoff_altitude(takeoff_alt)
    log("시동 및 이륙 ...")
    try:
        await drone.action.arm()
        await drone.action.takeoff()
    except Exception as exc:  # 시동 거부 등
        raise SystemExit(f"[비행] 이륙 실패: {exc}\n시뮬 탭의 'Preflight Fail' 메시지를 확인하세요.")
    if not await wait_until(drone.telemetry.position(),
                            lambda pos: pos.relative_altitude_m > takeoff_alt * 0.8, 60):
        log("이륙 고도에 도달하지 못했지만 계속 진행합니다")
    try:
        await drone.action.set_current_speed(args.speed)
    except Exception:
        pass  # 속도 설정을 지원하지 않으면 기본 속도로 비행

    try:
        for i, p in enumerate(waypoints, 1):
            if stop.is_set():
                break
            await goto(p, f"지점 {i}/{len(waypoints)}")
    finally:
        if stop.is_set():
            log("중단 요청 - 출발점으로 복귀(RTL)합니다")
            await drone.action.return_to_launch()
        else:
            log("경로 완료 - 출발점으로 돌아가 착륙합니다")
            await goto({"east": 0.0, "north": 0.0, "alt": 5.0, "yaw": 90.0, "hold": 1.0}, "복귀")
            await drone.action.land()
            if await wait_until(drone.telemetry.in_air(), lambda in_air: not in_air, 90):
                log("착륙 완료")
            else:
                log("착륙 확인 시간 초과 (QGC 나 시뮬 탭에서 상태를 확인하세요)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--route", default=str(ROUTE), help="경로 파일")
    ap.add_argument("--speed", type=float, help="비행 속도 m/s (생략하면 경로 파일의 값)")
    ap.add_argument("--address", default="udpin://0.0.0.0:14540", help="PX4 연결 주소")
    ap.add_argument("--arrive-radius", type=float, default=1.5, help="도착으로 볼 거리(m)")
    ap.add_argument("--leg-timeout", type=float, default=90.0, help="지점 하나당 최대 대기 시간(초)")
    ap.add_argument("--connect-timeout", type=float, default=30.0, help="드론 연결 대기 시간(초)")
    ap.add_argument("--dry-run", action="store_true", help="날지 않고 경유 지점만 출력")
    args = ap.parse_args()

    route = json.loads(Path(args.route).read_text(encoding="utf-8"))
    if args.speed is None:
        args.speed = float(route.get("speed", 3.0))
    waypoints = build_waypoints(route)

    if args.dry_run:
        print(f"경유 지점 {len(waypoints)}개, 속도 {args.speed} m/s, 바라보는 지점 {route['look_at']}")
        for i, p in enumerate(waypoints, 1):
            print(f"  {i:>2}: 동 {p['east']:6.1f}  북 {p['north']:6.1f}  고도 {p['alt']:4.1f}  방향 {p['yaw']:5.1f}도")
        return

    async def runner() -> None:
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)
        await fly(args, waypoints, stop)

    code = 0
    try:
        asyncio.run(runner())
    except SystemExit as exc:
        if isinstance(exc.code, int):
            code = exc.code
        elif exc.code is not None:
            print(exc.code, flush=True)
            code = 1
    except Exception as exc:
        log(f"오류로 중단: {type(exc).__name__}: {exc}")
        code = 1
    finally:
        # 연결에 실패했거나 중간에 끝나도 보조 프로세스가 남지 않게 한다
        for server in _SERVERS:
            try:
                server.kill()
                server.wait(timeout=5)
            except Exception:
                pass
        # 파이썬의 정상 종료 절차에서 라이브러리가 내는 정리 오류를 피하려고 바로 끝낸다
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


if __name__ == "__main__":
    main()
