#!/usr/bin/env python3
"""하늘 감시 월드를 여러 환경·배치로 차례로 돌려 모델 성능을 한 표로 정리한다.

환경(조명)과 시드(표적 배치)의 조합마다 시뮬을 켜고, 정해진 시간 동안 탐지·채점한 뒤, 끄고 다음으로 넘어간다.
첫 조합을 '기준 환경'으로 삼아 환경 변화 감지의 기준을 만들고, 나머지 환경에서 경고가 얼마나 뜨는지도 함께 본다.
자리를 비운 동안 돌려 둘 수 있다.

사용 예:
  python3 scripts/sweep.py --model models/aircraft_2class/weights/best.pt --scheme 2class
  python3 scripts/sweep.py --model models/aircraft_2class/weights/best.pt --scheme 2class \\
      --envs day,overcast,backlight --seeds 1,2,3 --targets 8 --duration 90

운용 범위는 낮이다. --envs 는 낮 안에서의 변화(맑음, 흐림, 순광, 역광, 옅은 하늘, 먹구름)를 돌고,
--scope-check 의 환경(기본: night)은 '범위를 벗어났을 때 경고가 뜨는지'만 보려고 마지막에 한 번 돈다.

걸리는 시간은 (조합 수) x (duration + 준비 약 30초) 를 시뮬 속도로 나눈 만큼이다.
끝나면 runs/sweep_<시각>.csv 에 표가 저장되고, 조합마다의 상세 결과는 runs/ 아래 각 실행 폴더에 남는다.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

KIND_KO = {"fixed_wing": "고정익", "multirotor": "멀티콥터", "vtol": "VTOL"}


def stop_sim(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=8)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
    # run_sky.sh 가 띄운 Gazebo 가 남아 있으면 다음 조합이 뜨지 않는다
    subprocess.run(["pkill", "-f", "gz sim"], check=False)
    time.sleep(2)
    subprocess.run(["pkill", "-9", "-f", "gz sim"], check=False)


def summarize(run: Path) -> dict:
    """실행 하나의 채점 기록을 표 한 줄로 요약한다."""
    from range_report import limit_range, load_run, observations
    camera, objects, rows = load_run(run)
    obs = observations(camera, objects, rows)
    kinds: dict[str, list] = {}
    for name, seq in obs.items():
        kinds.setdefault(objects[name].get("kind") or objects[name]["group"], []).extend(seq)
    out = {"frames": len(rows), "fp": sum(len(r["fp"]) for r in rows)}
    seen = sum(len(v) for v in kinds.values())
    out["recall"] = sum(hit for v in kinds.values() for _, _, hit in v) / seen if seen else None
    for kind, seq in kinds.items():
        out[f"recall_{kind}"] = sum(hit for _, _, hit in seq) / len(seq) if seq else None
        out[f"limit_{kind}"] = limit_range(seq)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8")) if (run / "meta.json").is_file() else {}
    windows = meta.get("env_windows") or {}
    judged = sum(v for k, v in windows.items() if k != "unknown")
    out["env_flagged"] = (windows.get("warning", 0) + windows.get("caution", 0)) / judged if judged else None
    if meta.get("wall_seconds") and meta.get("sim_seconds"):
        out["sim_speed"] = round(meta["sim_seconds"] / meta["wall_seconds"], 3)   # 1 = 실제 시간과 같은 속도
    return out


def fmt(value, kind: str = "pct") -> str:
    if value is None:
        return "-"
    return f"{value:.0%}" if kind == "pct" else f"{value:.0f}m"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="평가할 가중치")
    ap.add_argument("--scheme", default="3class", choices=["3class", "2class"], help="모델의 분류 체계")
    ap.add_argument("--envs", default="day,overcast,frontlight,backlight,pale,storm",
                    help="운용 범위 안의 환경 프리셋 (쉼표 구분). 첫 번째가 기준 환경")
    ap.add_argument("--scope-check", default="night",
                    help="운용 범위 밖의 환경 (쉼표 구분, 빈 값이면 생략). 범위를 벗어났을 때 경고가 뜨는지 보려고 "
                         "첫 시드로 한 번씩만 돈다. 성능 평가 대상이 아니다")
    ap.add_argument("--seeds", default="1", help="표적 배치 시드 (쉼표 구분)")
    ap.add_argument("--targets", type=int, default=8, help="원을 도는 표적 수")
    ap.add_argument("--approach", type=int, default=3, help="카메라로 곧장 다가오는 표적 수 (경보 시간 측정용)")
    ap.add_argument("--duration", type=float, default=60.0, help="조합마다 탐지할 시간 (시뮬 초)")
    ap.add_argument("--warmup", type=float, default=12.0, help="시뮬을 켠 뒤 탐지를 시작하기까지 기다릴 시간 (실제 초)")
    ap.add_argument("--gui", action="store_true", help="Gazebo 창을 띄운다 (창 없는 실행이 안 되는 PC 에서)")
    ap.add_argument("--config", help="config/sky.json 대신 쓸 설정 파일")
    ap.add_argument("--out", default=str(REPO / "runs"))
    ap.add_argument("--no-drift", action="store_true", help="환경 변화 감지 기준을 만들지 않음")
    ap.add_argument("detect_args", nargs="*", help="-- 뒤에 적은 것은 detect.py 에 그대로 넘긴다")
    args = ap.parse_args()

    envs = [e.strip() for e in args.envs.split(",") if e.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    outside = [e.strip() for e in args.scope_check.split(",") if e.strip() and e.strip() not in envs]
    combos = [(env, seed) for env in envs for seed in seeds] + [(env, seeds[0]) for env in outside]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    baseline = out_dir / f"sweep_{stamp}_baseline.json"
    print(f"조합 {len(combos)}개를 차례로 실행합니다: 환경 {envs} x 시드 {seeds}"
          + (f" + 범위 밖 확인 {outside}" if outside else "") + f"  (조합당 {args.duration:.0f}초)\n")

    results, sim, reference_runs, logs = [], None, [], []
    baseline_done = args.no_drift or len(envs) + len(outside) < 2

    def make_baseline() -> None:
        """첫 환경의 실행을 모두 모아(시드마다 표적 배치가 다르다) 환경 변화 감지의 기준을 만든다.

        한 배치만으로 만들면 '배치가 달라서 생긴 차이'를 환경 변화로 잘못 볼 수 있다.
        """
        if not reference_runs:
            print(f"  기준 환경({envs[0]})에서 성공한 실행이 없어 환경 변화 감지는 건너뜁니다")
            return
        made = subprocess.run([sys.executable, str(REPO / "src" / "drift.py"), "baseline", *reference_runs,
                               "--name", str(baseline)], cwd=REPO, capture_output=True, text=True)
        if made.returncode == 0:
            print(f"  기준 환경({envs[0]})의 실행 {len(reference_runs)}개로 환경 변화 감지의 기준을 만들었습니다")
        else:
            print("  환경 변화 감지 기준은 만들지 못했습니다. 실행이 짧거나(합쳐서 50초 미만) 탐지가 너무 적은 경우입니다. "
                  "나머지 조합은 환경 경고 없이 진행합니다.")

    try:
        for index, (env, seed) in enumerate(combos, 1):
            label = f"{env}_s{seed}"
            if env != envs[0] and not baseline_done:   # 기준 환경을 다 돌았으면 (일부가 실패했더라도) 기준을 만든다
                baseline_done = True
                make_baseline()
            print(f"[{index}/{len(combos)}] {label}: 시뮬 시작")
            stop_sim(sim)
            sim_env = {**os.environ, "ENV": env, "SEED": str(seed), "TARGETS": str(args.targets),
                       "SCHEME": args.scheme, "HEADLESS": "0" if args.gui else "1",
                       "APPROACH": str(args.approach), "APPROACH_WINDOW": str(args.duration)}
            if not args.approach:
                sim_env.pop("APPROACH")
            if args.config:
                sim_env["CONFIG"] = str(Path(args.config).resolve())
            log = (out_dir / f"sweep_{stamp}_{label}_sim.log").open("w")
            logs.append(log)
            sim = subprocess.Popen(["bash", str(REPO / "scripts" / "run_sky.sh")], env=sim_env, cwd=REPO,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            time.sleep(args.warmup)
            if sim.poll() is not None:
                print(f"  시뮬이 바로 종료됐습니다. 기록: {log.name}")
                results.append({"env": env, "seed": seed, "error": "시뮬 실행 실패"})
                continue

            before = {p.name for p in out_dir.iterdir() if p.is_dir()}
            cmd = [sys.executable, str(REPO / "src" / "detect.py"), "--model", args.model, "--no-show",
                   "--duration", str(args.duration), "--label", label, "--out", str(out_dir)]
            if not args.no_drift:
                # 첫 환경(기준 환경)을 도는 동안에는 판정하지 않고, 그 뒤 환경부터 기준과 비교한다
                cmd += ["--baseline", str(baseline) if env != envs[0] and baseline.is_file() else "none"]
            limit = max(900.0, args.duration * 40)   # 시뮬이 아주 느린 PC 도 감안한 넉넉한 제한
            try:
                run = subprocess.run(cmd + args.detect_args, cwd=REPO, capture_output=True, text=True, timeout=limit)
                output, failed = run.stdout + run.stderr, run.returncode != 0
            except subprocess.TimeoutExpired as exc:
                output = f"{limit:.0f}초 안에 끝나지 않아 중단했습니다 (시뮬이 멈췄을 수 있음)"
                output = (exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")) + "\n" + output
                failed = True
            new = sorted(p for p in out_dir.iterdir() if p.is_dir() and p.name not in before)
            if failed or not new:
                tail = output.strip().splitlines()[-3:]
                print("  탐지 실패: " + " / ".join(tail))
                results.append({"env": env, "seed": seed, "error": "탐지 실패"})
                continue
            row = {"env": env, "seed": seed, "run": new[-1].name, "scope": "out" if env in outside else "in"}
            try:
                row.update(summarize(new[-1]))
            except SystemExit as exc:
                row["error"] = str(exc).splitlines()[0]
            results.append(row)
            speed = f", 시뮬 속도 {row['sim_speed']:.2f}배" if row.get("sim_speed") else ""
            print(f"  완료: 탐지율 {fmt(row.get('recall'))}, 오탐 {row.get('fp', '-')}건{speed}  -> {new[-1]}")

            if env == envs[0] and "error" not in row:
                reference_runs.append(str(new[-1]))
    except KeyboardInterrupt:
        print("\n중단됨 - 지금까지의 결과를 정리합니다")
    finally:
        stop_sim(sim)
        for log in logs:
            log.close()

    kinds = [k for k in ("fixed_wing", "multirotor", "vtol") if any(f"recall_{k}" in r for r in results)]
    print("\n환경별 결과")
    header = f"  {'환경':<10} {'시드':>3} {'탐지율':>6} " + " ".join(f"{KIND_KO[k]:>8}" for k in kinds)
    header += " " + " ".join(f"{KIND_KO[k] + ' 한계':>10}" for k in kinds) + f" {'오탐':>5} {'환경 경고':>8}"
    print(header)
    for r in results:
        if "error" in r:
            print(f"  {r['env']:<10} {r['seed']:>4}  {r['error']}")
            continue
        name = r["env"] + ("*" if r.get("scope") == "out" else "")
        line = f"  {name:<10} {r['seed']:>4} {fmt(r.get('recall')):>7} "
        line += " ".join(f"{fmt(r.get(f'recall_{k}')):>9}" for k in kinds)
        line += " " + " ".join(f"{fmt(r.get(f'limit_{k}'), 'm'):>12}" for k in kinds)
        line += f" {r.get('fp', '-'):>6} {fmt(r.get('env_flagged')):>9}"
        print(line)
    if any(r.get("scope") == "out" for r in results):
        print("\n  * 표시는 운용 범위(낮) 밖의 환경이다. 성능을 평가하려는 것이 아니라, 범위를 벗어났을 때 환경 경고가 뜨는지 본다")
    print("\n  한계      = 탐지율이 50% 이상인 가장 먼 거리")
    print("  환경 경고 = 판정한 구간 중 주의·경고가 뜬 비율 (기준으로 삼은 첫 환경은 '-'). "
          "탐지율이 떨어진 환경에서 이 값이 높으면 경고가 제 역할을 한 것이다")

    table = out_dir / f"sweep_{stamp}.csv"
    fields = sorted({k for r in results for k in r}, key=lambda k: (k not in ("env", "seed", "scope", "run"), k))
    with table.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n표 저장: {table}")
    done = [r["run"] for r in results if r.get("run")]
    if done:
        print(f"조합별 거리 분석:  python3 src/range_report.py {out_dir / done[0]}")


if __name__ == "__main__":
    main()
