#!/usr/bin/env python3
"""켜져 있는 시뮬레이션을 오래 지켜보며 메모리 누수, 멈춤, 비정상 종료를 확인한다.

시뮬을 켠 탭은 그대로 두고 다른 탭에서 실행한다. 시뮬에 명령을 보내지 않고 상태만 읽는다.

사용 예:
  python3 scripts/soak.py                 # 30분
  python3 scripts/soak.py --minutes 120

판정:
  - 비정상 종료: 처음에 있던 gz 또는 px4 프로세스가 사라짐
  - 멈춤: 시뮬 시각이 30초 넘게 나아가지 않음
  - 메모리 누수: 앞 20%(준비 구간)를 뺀 나머지에서 시간당 증가량이 기준을 넘음

이 파일은 표준 라이브러리만 쓴다 (리눅스 전용).
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STALL_SECONDS = 30


def find_processes() -> dict[int, str]:
    """시뮬 프로세스 {번호: 이름}. gz 는 서버와 창이 따로 뜰 수 있어 둘 다 센다."""
    found = {}
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().decode("utf-8", "replace").split("\0")
        except OSError:
            continue
        line = " ".join(args)
        if Path(args[0]).name == "px4":
            found[int(path.parent.name)] = "px4"
        elif re.search(r"\bgz sim\b|gz-sim", line) and not Path(args[0]).name.endswith(("sh", "make", "ninja")):
            found[int(path.parent.name)] = "gz 창" if re.search(r" -g\b| gui\b", line) else "gz 서버"
    return found


def memory_mb(pid: int) -> float | None:
    """실제로 쓰는 메모리(RSS). 프로세스가 끝났으면 None."""
    try:
        m = re.search(r"VmRSS:\s+(\d+) kB", Path(f"/proc/{pid}/status").read_text())
    except OSError:
        return None
    return int(m.group(1)) / 1024 if m else None


def vram_mb() -> float | None:
    """그래픽 메모리 사용량 (PC 전체). NVIDIA 도구가 없으면 None."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.split()[0])
    except (OSError, subprocess.TimeoutExpired, IndexError, ValueError):
        return None


def sim_seconds() -> float | None:
    """시뮬 시각(초). 읽지 못하면 None."""
    try:
        out = subprocess.run(["gz", "topic", "-e", "-n", "1", "-t", "/stats"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"sim_time\s*\{(.*?)\}", out, re.S)
    if not m:
        return None
    sec, nsec = re.search(r"\bsec: (\d+)", m.group(1)), re.search(r"nsec: (\d+)", m.group(1))
    return (int(sec.group(1)) if sec else 0) + (int(nsec.group(1)) / 1e9 if nsec else 0)


def slope_per_hour(points: list[tuple[float, float]]) -> float:
    """(초, MB) 점들에 맞춘 직선의 시간당 증가량(MB). 점이 모자라면 0."""
    n = len(points)
    if n < 3:
        return 0.0
    mt, mv = sum(t for t, _ in points) / n, sum(v for _, v in points) / n
    spread = sum((t - mt) ** 2 for t, _ in points)
    return 3600 * sum((t - mt) * (v - mv) for t, v in points) / spread if spread else 0.0


def speeds(clock: list[tuple[float, float]], every: float = 300) -> list[tuple[int, float]]:
    """(실제 초, 시뮬 초) 기록에서 every 초 구간마다 (구간이 끝난 분, 시뮬 속도) 를 구한다. 갈수록 느려지는지 본다."""
    result, begin = [], None
    for now, sim in clock:
        begin = begin or (now, sim)
        if now - begin[0] >= every:
            result.append((round(now / 60), (sim - begin[1]) / (now - begin[0])))
            begin = (now, sim)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--interval", type=float, default=10, help="재는 간격(초)")
    ap.add_argument("--max-growth", type=float, default=200, metavar="MB", help="누수로 볼 시간당 증가량")
    args = ap.parse_args()

    procs = find_processes()
    if "gz 서버" not in procs.values():
        raise SystemExit("켜져 있는 시뮬레이션이 없습니다. 다른 탭에서 먼저 실행하세요 (예: bash scripts/run_air.sh).")
    print("지켜보는 프로세스: " + ", ".join(f"{name}({pid})" for pid, name in procs.items()), flush=True)

    out = REPO / "runs" / f"soak_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    history: dict[int, list[tuple[float, float]]] = {pid: [] for pid in procs}
    problems: list[str] = []
    clock: list[tuple[float, float]] = []
    start, last_sim, moved_at, first = time.time(), None, time.time(), None
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["경과(초)", "시뮬 시각(초)", *[f"{name} {pid} (MB)" for pid, name in procs.items()], "VRAM(MB)"])
        try:
            while time.time() - start < args.minutes * 60 and not problems:
                now, sim = time.time(), sim_seconds()
                memory = {pid: memory_mb(pid) for pid in procs}
                writer.writerow([round(now - start), sim, *[m and round(m) for m in memory.values()], vram_mb()])
                f.flush()
                for pid, value in memory.items():
                    if value is None:
                        problems.append(f"비정상 종료: {procs[pid]} 가 {(now - start) / 60:.1f}분 만에 꺼짐")
                    else:
                        history[pid].append((now - start, value))
                if sim is not None and sim != last_sim:
                    last_sim, moved_at = sim, now
                    first = first or (now, sim)
                    clock.append((now - start, sim))
                elif now - moved_at > STALL_SECONDS:
                    problems.append(f"멈춤: 시뮬 시각이 {STALL_SECONDS}초 넘게 나아가지 않음")
                time.sleep(max(0.0, args.interval - (time.time() - now)))
        except KeyboardInterrupt:
            print("\n중간에 멈췄습니다. 지금까지 잰 값으로 판정합니다.")

    minutes = (time.time() - start) / 60
    print(f"\n{minutes:.1f}분 동안 관찰  (기록: {out})")
    for pid, points in history.items():
        steady = points[len(points) // 5:]
        growth = slope_per_hour(steady)
        if points:
            print(f"  {procs[pid]:<6} {points[0][1]:,.0f} -> {points[-1][1]:,.0f} MB  (시간당 {growth:+,.0f} MB)")
        if growth > args.max_growth:
            problems.append(f"메모리 누수 의심: {procs[pid]} 가 시간당 {growth:,.0f}MB 씩 늘어남")
    if first and moved_at > first[0]:
        print(f"  시뮬 속도: 실제 시간의 {(last_sim - first[1]) / (moved_at - first[0]):.0%}")
        if len(parts := speeds(clock)) > 1:
            print("  5분마다: " + ", ".join(f"{minute}분 {speed:.0%}" for minute, speed in parts))
    for p in problems:
        print(f"  [문제] {p}")
    print("판정: " + ("문제 있음" if problems else "이상 없음"))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
