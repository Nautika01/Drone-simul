#!/usr/bin/env python3
"""채점 기록(truth.jsonl)으로 '신뢰도 기준을 얼마로 둘 때 결과가 어떻게 달라지는지' 본다.

기준을 올리면 오탐은 줄지만 미탐이 늘고, 내리면 그 반대다. 이 표는 그 맞교환을 숫자로 보여준다.
  정밀도 = 탐지했다고 한 것 중 진짜인 비율 (오탐이 적을수록 높음)
  재현율 = 실제 있는 것 중 찾아낸 비율 (미탐이 적을수록 높음)
  F1     = 두 값의 조화평균 (균형 지표)

사용 예:
  python3 src/analyze.py                      # 가장 최근 실행 결과
  python3 src/analyze.py runs/20261222_112226
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load(run_dir: Path) -> list[dict]:
    path = run_dir / "truth.jsonl"
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"채점 기록이 없습니다: {path}\n정답 센서를 켠 상태에서 detect.py 를 실행했는지 확인하세요.")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def table(rows: list[dict], thresholds: list[float]) -> list[dict]:
    tp_conf = [e["conf"] for r in rows for e in r["tp"]]
    fp_conf = [e["conf"] for r in rows for e in r["fp"]]
    base_fn = sum(len(r["fn"]) for r in rows)
    out = []
    for th in thresholds:
        tp = sum(c >= th for c in tp_conf)
        fp = sum(c >= th for c in fp_conf)
        fn = base_fn + (len(tp_conf) - tp)  # 기준 미달로 버려진 정탐은 미탐이 된다
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out.append({"threshold": th, "tp": tp, "fp": fp, "fn": fn,
                    "precision": precision, "recall": recall, "f1": f1})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?", help="결과 폴더 (생략하면 runs/ 에서 가장 최근 것)")
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args()

    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        candidates = sorted(p for p in Path(args.runs).glob("*") if (p / "truth.jsonl").is_file())
        if not candidates:
            raise SystemExit(f"{args.runs}/ 아래에 결과가 없습니다.")
        run_dir = candidates[-1]

    rows = load(run_dir)
    print(f"분석 대상: {run_dir}  (채점한 프레임 {len(rows)}개)\n")

    visible, detected = Counter(), Counter()
    for r in rows:
        for e in r["tp"]:
            visible[e["name"]] += 1
            detected[e["name"]] += 1
        for e in r["fn"]:
            visible[e["name"]] += 1
    print("물체별 탐지율 (기준값 적용 전)")
    for name in sorted(visible):
        print(f"  {name:<16} {detected[name]:>5} / {visible[name]:<5} = {detected[name] / visible[name]:>4.0%}")

    kinds = Counter(e["kind"] for r in rows for e in r["fp"])
    print(f"\n오탐 {sum(kinds.values())}건: 중복 {kinds['duplicate']}, "
          f"종류 틀림 {kinds['wrong_class']}, 배경 {kinds['background']}")

    thresholds = [round(0.25 + 0.05 * i, 2) for i in range(14)]
    result = table(rows, thresholds)
    print("\n신뢰도 기준별 결과 (프레임 단위 합계)")
    print(f"  {'기준':>5} {'정탐':>6} {'오탐':>6} {'미탐':>6} {'정밀도':>7} {'재현율':>7} {'F1':>6}")
    best = max(result, key=lambda r: r["f1"])
    for r in result:
        mark = "  <- F1 최고" if r is best and r["f1"] > 0 else ""
        print(f"  {r['threshold']:>6.2f} {r['tp']:>8} {r['fp']:>8} {r['fn']:>8} "
              f"{r['precision']:>9.0%} {r['recall']:>9.0%} {r['f1']:>7.2f}{mark}")
    print("\n미탐이 더 위험한 임무라면 재현율이 높은(기준이 낮은) 쪽을, "
          "오경보를 줄여야 한다면 정밀도가 높은 쪽을 고른다.")


if __name__ == "__main__":
    main()
