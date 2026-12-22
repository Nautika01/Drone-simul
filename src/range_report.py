#!/usr/bin/env python3
"""하늘 감시 월드의 실행 결과를 '거리' 기준으로 분석한다 (조기경보 지표).

표적의 실제 위치는 시뮬 시각으로 계산할 수 있으므로, 프레임마다 카메라에서 표적까지의 거리를 알 수 있다.
  - 거리 구간별 탐지율      : 멀어질수록 얼마나 놓치는가
  - 탐지 한계 거리          : 탐지율이 절반 아래로 떨어지기 직전의 거리
  - 접근할 때 처음 탐지한 거리와 경보 시간 : 다가오는 표적을 처음 잡은 뒤 가장 가까워질 때까지 남은 시간

사용 예:
  python3 src/range_report.py                       # 가장 최근 실행
  python3 src/range_report.py runs/20261222_190000
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import math

from ranges import angles_from_pixel, bearing_elevation, distance, position, time_of_closest

BUCKETS = [(0, 30), (30, 60), (60, 100), (100, 150), (150, 250), (250, 10 ** 6)]
KIND_KO = {"fixed_wing": "고정익", "multirotor": "멀티콥터", "vtol": "VTOL"}


def load_run(run: Path) -> tuple[dict, dict, list[dict]]:
    path = run / "objects.json"
    if not path.is_file():
        raise SystemExit(f"물체 설정 기록이 없습니다: {path}\n최신 코드로 탐지를 다시 실행하세요 (실행할 때 자동으로 저장됩니다).")
    config = json.loads(path.read_text(encoding="utf-8"))
    objects = {o["name"]: o for o in config.get("objects", []) if o.get("motion")}
    if not objects or "camera" not in config:
        raise SystemExit("이 실행에는 표적의 움직임 정보가 없습니다. 거리 분석은 하늘 감시 월드(scripts/run_sky.sh)에서만 됩니다.")
    truth = run / "truth.jsonl"
    rows = [json.loads(line) for line in truth.read_text(encoding="utf-8").splitlines() if line.strip()] if truth.is_file() else []
    if not rows:
        raise SystemExit(f"채점 기록이 없습니다: {truth}")
    return config["camera"], objects, rows


def observations(camera: dict, objects: dict, rows: list[dict]) -> dict[str, list[tuple[float, float, bool]]]:
    """표적별 (시각, 거리, 탐지 여부) 목록. 화면에 보인 프레임만 들어간다 (너무 작게 보인 것 포함)."""
    out = defaultdict(list)
    for r in rows:
        t = r["sim_time"]
        for key, hit in (("tp", True), ("fn", False), ("small", False)):
            for e in r.get(key, []):
                obj = objects.get(e["name"])
                if obj:
                    out[e["name"]].append((t, distance(camera, position(obj["motion"], t)), hit))
    for seq in out.values():
        seq.sort()
    return out


def direction_errors(camera: dict, objects: dict, rows: list[dict]) -> list[float]:
    """탐지 박스의 중심이 가리키는 방향과 표적의 실제 방향 사이의 각도 차이(도). 탐지한 프레임마다 하나."""
    out = []
    for r in rows:
        for e in r.get("tp", []):
            obj = objects.get(e["name"])
            if not obj:
                continue
            x1, y1, x2, y2 = e["box"]
            b1, e1 = angles_from_pixel(camera, (x1 + x2) / 2, (y1 + y2) / 2)
            b2, e2 = bearing_elevation(camera, position(obj["motion"], r["sim_time"]))
            out.append(math.hypot((b1 - b2) * math.cos(math.radians(e2)), e1 - e2))
    return out


def by_bucket(seq: list[tuple[float, float, bool]]) -> list[tuple[int, int]]:
    out = []
    for lo, hi in BUCKETS:
        inside = [hit for _, rng, hit in seq if lo <= rng < hi]
        out.append((sum(inside), len(inside)))
    return out


def limit_range(seq: list[tuple[float, float, bool]], step: float = 10.0, min_frames: int = 5) -> float | None:
    """탐지율이 50% 이상인 가장 먼 거리 구간의 바깥쪽 끝 (10m 단위). 그런 구간이 없으면 None."""
    bins = defaultdict(lambda: [0, 0])
    for _, rng, hit in seq:
        b = bins[int(rng // step)]
        b[0] += hit
        b[1] += 1
    good = [k for k, (hit, n) in bins.items() if n >= min_frames and hit / n >= 0.5]
    return (max(good) + 1) * step if good else None


def approaches(seq: list[tuple[float, float, bool]], gap: float = 2.0, min_frames: int = 5,
               min_closing: float = 5.0, motion: dict | None = None, camera: dict | None = None) -> list[dict]:
    """다가오는 구간(거리가 계속 줄어드는 동안)마다 처음 탐지한 거리와 경보 시간을 구한다.

    경보 시간 = 처음 탐지한 때부터 표적이 가장 가까워지는 때까지. motion 을 주면 가장 가까워지는 때를 움직임으로
    계산한다 (머리 위로 지나가는 표적은 그 전에 화면 위로 벗어나므로, 화면에 보인 마지막 순간으로 재면 짧게 나온다).
    """
    out, run = [], []

    def close(points):
        if len(points) < min_frames or points[0][1] - points[-1][1] < min_closing:
            return
        first = next(((t, rng) for t, rng, hit in points if hit), None)
        closest_t, closest_range = points[-1][0], points[-1][1]
        if motion is not None and camera is not None:
            closest_t = time_of_closest(motion, camera, points[0][0])
            closest_range = distance(camera, position(motion, closest_t))
        out.append({"start_range": points[0][1], "closest_range": closest_range,
                    "detected_range": first[1] if first else None,
                    "warning_time": max(0.0, closest_t - first[0]) if first else None})

    for point in seq:
        if run and (point[0] - run[-1][0] > gap or point[1] >= run[-1][1]):
            close(run)
            run = []
        run.append(point)
    close(run)
    return out


def report(run: Path) -> dict:
    camera, objects, rows = load_run(run)
    obs = observations(camera, objects, rows)
    print(f"거리 분석: {run}  (채점한 프레임 {len(rows)}개, 표적 {len(obs)}대)\n")

    kinds = defaultdict(list)
    for name, seq in obs.items():
        kinds[objects[name].get("kind", objects[name]["group"])] += seq
    labels = [f"{lo}~{hi}m" if hi < 10 ** 6 else f"{lo}m~" for lo, hi in BUCKETS]
    print("거리 구간별 탐지율 (탐지한 프레임 / 화면에 보인 프레임)")
    print(f"  {'종류':<8}" + "".join(f"{label:>13}" for label in labels))
    summary = {"by_kind": {}, "targets": {}}
    for kind in sorted(kinds):
        cells = by_bucket(kinds[kind])
        summary["by_kind"][kind] = dict(zip(labels, cells))
        print(f"  {KIND_KO.get(kind, kind):<8}" + "".join(
            f"{(f'{hit / n:.0%} ({n})' if n else '-'):>13}" for hit, n in cells))

    print("\n표적별 (크기 = 원래 기체 대비 배율)")
    print(f"  {'표적':<16} {'종류':<8} {'크기':>4} {'보인 거리':>12} {'탐지율':>6} {'탐지 한계':>9} "
          f"{'접근 횟수':>8} {'처음 잡은 거리':>12} {'경보 시간':>8} {'못 잡은 접근':>10}")
    for name in sorted(obs):
        seq, obj = obs[name], objects[name]
        hits = sum(hit for _, _, hit in seq)
        limit = limit_range(seq)
        passes = approaches(seq, motion=obj["motion"], camera=camera)
        caught = [p for p in passes if p["detected_range"] is not None]
        first = statistics.median(p["detected_range"] for p in caught) if caught else None
        warn = statistics.median(p["warning_time"] for p in caught) if caught else None
        summary["targets"][name] = {"kind": obj.get("kind"), "scale": obj.get("scale"), "frames": len(seq),
                                    "recall": hits / len(seq), "limit_range": limit, "approaches": len(passes),
                                    "missed_approaches": len(passes) - len(caught),
                                    "first_detection_range": first, "warning_time": warn}
        print(f"  {name:<16} {KIND_KO.get(obj.get('kind'), obj.get('kind') or '-'):<8} {obj.get('scale', 1):>5.1f} "
              f"{min(r for _, r, _ in seq):>5.0f}~{max(r for _, r, _ in seq):<5.0f}m {hits / len(seq):>7.0%} "
              f"{(f'{limit:.0f}m' if limit else '-'):>10} {len(passes):>9} "
              f"{(f'{first:.0f}m' if first is not None else '-'):>13} {(f'{warn:.1f}초' if warn is not None else '-'):>9} "
              f"{len(passes) - len(caught):>11}")

    errors = direction_errors(camera, objects, rows)
    if errors:
        errors.sort()
        summary["direction_error_deg"] = {"median": statistics.median(errors), "p90": errors[int(0.9 * (len(errors) - 1))]}
        print(f"\n알림에 붙는 방향의 정확도 (탐지 {len(errors)}건): 실제 방향과의 차이 중앙값 "
              f"{summary['direction_error_deg']['median']:.2f}도, 90%가 {summary['direction_error_deg']['p90']:.2f}도 이내")

    print("\n읽는 법")
    print("  탐지 한계      : 탐지율이 50% 이상인 가장 먼 거리. 이보다 멀면 놓치는 일이 더 많다")
    print("  처음 잡은 거리 : 표적이 다가올 때 처음 탐지한 거리 (접근마다 구해 중앙값)")
    print("  경보 시간      : 처음 탐지한 뒤 표적이 가장 가까워질 때까지 남은 시간. 대응할 수 있는 여유다")
    print("  원을 도는 표적의 경보 시간은 그 궤도에서의 값이다. 곧장 다가오는 표적(이름이 in 으로 시작)의 값이 실제 위협에 가깝다.")
    (run / "range_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", help="실행 폴더 (생략하면 가장 최근)")
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args()
    if args.run:
        run = Path(args.run)
    else:
        candidates = sorted(p for p in Path(args.runs).glob("*") if (p / "objects.json").is_file())
        if not candidates:
            raise SystemExit(f"{args.runs}/ 아래에 분석할 실행이 없습니다.")
        run = candidates[-1]
    report(run)


if __name__ == "__main__":
    main()
