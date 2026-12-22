#!/usr/bin/env python3
"""채점 기록(truth.jsonl)으로 '신뢰도 기준을 얼마로 둘 때 결과가 어떻게 달라지는지' 본다.

기준을 올리면 오탐은 줄지만 미탐이 늘고, 내리면 그 반대다. 이 표는 그 맞교환을 숫자로 보여준다.
  정밀도 = 탐지했다고 한 것 중 진짜인 비율 (오탐이 적을수록 높음)
  재현율 = 실제 있는 것 중 찾아낸 비율 (미탐이 적을수록 높음)
  F1     = 두 값의 조화평균 (균형 지표)

사용 예:
  python3 src/analyze.py                      # 가장 최근 실행 결과
  python3 src/analyze.py runs/20261222_112226
  python3 src/analyze.py --last 2             # 최근 두 번의 실행 비교 (예: 학습 전/후)
  python3 src/analyze.py runs/A runs/B        # 지정한 실행끼리 비교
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


SIZE_BUCKETS = [("작음 (32픽셀 미만)", 0, 32), ("중간 (32~96픽셀)", 32, 96), ("큼 (96픽셀 이상)", 96, 10 ** 9)]


def by_size(rows: list[dict]) -> list[dict]:
    """화면에 보이는 크기별 탐지율. 크기는 정답 박스의 sqrt(너비*높이)."""
    seen, hit = Counter(), Counter()

    def bucket(box) -> str:
        size = (max(0, box[2] - box[0]) * max(0, box[3] - box[1])) ** 0.5
        return next(name for name, lo, hi in SIZE_BUCKETS if lo <= size < hi)

    for r in rows:
        for e in r["tp"]:
            if "gt_box" in e:
                b = bucket(e["gt_box"])
                seen[b] += 1
                hit[b] += 1
        for e in r["fn"]:
            seen[bucket(e["box"])] += 1
    return [{"size": name, "seen": seen[name], "detected": hit[name]} for name, _, _ in SIZE_BUCKETS]


def summarize(run_dir: Path) -> dict:
    """실행 하나를 비교표 한 줄로 요약한다."""
    rows = load(run_dir)
    visible, detected = Counter(), Counter()
    for r in rows:
        for e in r["tp"]:
            visible[e["name"]] += 1
            detected[e["name"]] += 1
        for e in r["fn"]:
            visible[e["name"]] += 1
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    thresholds = [round(0.25 + 0.05 * i, 2) for i in range(14)]
    best = max(table(rows, thresholds), key=lambda r: r["f1"])
    tp_all, fn_all = sum(detected.values()), sum(visible.values()) - sum(detected.values())
    return {"run": run_dir.name, "label": meta.get("label") or Path(str(meta.get("model", "?"))).name,
            "frames": len(rows), "visible": visible, "detected": detected, "sizes": by_size(rows),
            "recall": tp_all / (tp_all + fn_all) if tp_all + fn_all else 0.0,
            "fp": sum(len(r["fp"]) for r in rows), "best": best}


def detail(run_dir: Path) -> None:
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

    print("\n화면에 보이는 크기별 탐지율 (멀거나 높을수록 작게 보인다)")
    for b in by_size(rows):
        rate = f"{b['detected'] / b['seen']:>4.0%}" if b["seen"] else "   -"
        print(f"  {b['size']:<18} {b['detected']:>5} / {b['seen']:<5} = {rate}")

    kinds = Counter(e["kind"] for r in rows for e in r["fp"])
    print(f"\n오탐 {sum(kinds.values())}건: 중복 {kinds['duplicate']}, "
          f"종류 틀림 {kinds['wrong_class']}, 배경 {kinds['background']}")
    print("\n[읽을 때 주의] 숫자는 프레임 단위 합계다. 이어진 프레임은 서로 거의 같아서 독립된 표본이 아니므로,"
          "\n  프레임 수가 많다고 그만큼 확실한 결과는 아니다. 같은 경로로 여러 번 돌려 흔들림을 함께 본다.")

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


def compare(run_dirs: list[Path]) -> None:
    items = [summarize(d) for d in run_dirs]
    names = sorted({n for it in items for n in it["visible"]})
    print("실행 비교 (같은 비행 경로로 돌린 결과끼리 비교해야 공정하다)\n")
    for it in items:
        print(f"[{it['run']}] {it['label']}  - 채점 프레임 {it['frames']}개")
        for n in names:
            vis, det = it["visible"][n], it["detected"][n]
            rate = f"{det / vis:>4.0%}  ({det}/{vis})" if vis else "   -  (화면에 안 보임)"
            print(f"    {n:<16} 탐지율 {rate}")
        sizes = ", ".join(f"{z['size'].split(' ')[0]} {z['detected'] / z['seen']:.0%}" for z in it["sizes"] if z["seen"])
        if sizes:
            print(f"    크기별 탐지율: {sizes}")
        b = it["best"]
        print(f"    전체 재현율 {it['recall']:.0%}, 오탐 {it['fp']}건, "
              f"F1 최고 {b['f1']:.2f} (기준 {b['threshold']:.2f}: 정밀도 {b['precision']:.0%}, 재현율 {b['recall']:.0%})\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="*", help="결과 폴더. 생략하면 가장 최근 것, 둘 이상이면 비교")
    ap.add_argument("--last", type=int, help="최근 N개 실행을 비교")
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args()

    if args.run_dirs:
        run_dirs = [Path(d) for d in args.run_dirs]
    else:
        candidates = sorted(p for p in Path(args.runs).glob("*")
                            if (p / "truth.jsonl").is_file() and (p / "truth.jsonl").stat().st_size > 0)
        if not candidates:
            raise SystemExit(f"{args.runs}/ 아래에 채점 기록이 있는 결과가 없습니다.")
        run_dirs = candidates[-(args.last or 1):]

    if len(run_dirs) == 1:
        detail(run_dirs[0])
    else:
        compare(run_dirs)


if __name__ == "__main__":
    main()
