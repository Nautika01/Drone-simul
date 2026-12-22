#!/usr/bin/env python3
"""여러 데이터셋을 합쳐 학습할 수 있게 묶는다 (예: 실제 사진 + 시뮬 데이터).

이미지를 복사하지 않고 '어느 사진을 쓸지' 목록만 만든다. 그래서 금방 끝나고 디스크도 쓰지 않는다.
검증(val)은 기본으로 첫 번째 데이터셋의 것만 쓴다: 실제 사진으로 검증해야 시뮬 데이터를 보탠 효과가 실제 성능으로 보인다.

사용 예:
  python3 data/merge.py --out aircraft_plus_sim --train aircraft_2class sky2
  python3 data/merge.py --out aircraft_plus_sim --train aircraft_2class sky2 --limit sky2=2000   # 시뮬은 2000장까지만
  python3 src/train.py --data aircraft_plus_sim --name aircraft_plus_sim --batch 16

모든 데이터셋의 클래스 이름과 순서가 같아야 한다 (하늘 감시 월드를 SCHEME=2class 로 켜고 저장한 데이터는
정제 데이터셋 aircraft_2class 와 순서가 같다).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def class_names(root: Path) -> list[str]:
    import yaml
    path = root / "data.yaml"
    if not path.is_file():
        raise SystemExit(f"데이터셋이 없습니다: {path}")
    names = yaml.safe_load(path.read_text(encoding="utf-8"))["names"]
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)


def images(root: Path, split: str) -> list[Path]:
    folder = root / "images" / split
    return sorted(p.resolve() for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES) if folder.is_dir() else []


def merge(datasets_dir: Path, out: str, train: list[str], val: list[str], limits: dict[str, int], seed: int = 0) -> dict:
    names = None
    for name in dict.fromkeys(train + val):
        found = class_names(datasets_dir / name)
        if names is None:
            names, first = found, name
        elif found != names:
            raise SystemExit(f"클래스가 서로 다릅니다.\n  {first}: {names}\n  {name}: {found}\n"
                             "이름과 순서가 같은 데이터셋끼리만 합칠 수 있습니다.")
    rng = random.Random(seed)
    counts, train_list, val_list = {}, [], []
    for name in train:
        found = images(datasets_dir / name, "train")
        if name in limits and len(found) > limits[name]:
            found = sorted(rng.sample(found, limits[name]))
        counts[name] = {"train": len(found)}
        train_list += found
    for name in val:
        found = images(datasets_dir / name, "val")
        counts.setdefault(name, {})["val"] = len(found)
        val_list += found
    if not train_list:
        raise SystemExit("학습 이미지가 한 장도 없습니다.")
    if not val_list:
        raise SystemExit("검증(val) 이미지가 없습니다. --val 로 검증 이미지가 있는 데이터셋을 지정하세요.")

    root = datasets_dir / out
    root.mkdir(parents=True, exist_ok=True)
    (root / "train.txt").write_text("\n".join(str(p) for p in train_list) + "\n", encoding="utf-8")
    (root / "val.txt").write_text("\n".join(str(p) for p in val_list) + "\n", encoding="utf-8")
    lines = [f"# data/merge.py 가 만든 파일. 학습: {', '.join(train)} / 검증: {', '.join(val)}",
             f"path: {root.resolve()}", "train: train.txt", "val: val.txt", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    (root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {"train": train, "val": val, "counts": counts, "names": names,
               "total_train": len(train_list), "total_val": len(val_list)}
    (root / "merge.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="합친 데이터셋 이름 (datasets/<이름>/)")
    ap.add_argument("--train", nargs="+", required=True, help="학습에 쓸 데이터셋 이름들")
    ap.add_argument("--val", nargs="+", help="검증에 쓸 데이터셋 이름들 (기본: --train 의 첫 번째)")
    ap.add_argument("--limit", action="append", default=[], metavar="이름=장수",
                    help="그 데이터셋의 학습 이미지를 무작위로 이만큼만 쓴다 (여러 번 쓸 수 있음)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    limits = {}
    for text in args.limit:
        if "=" not in text:
            raise SystemExit(f"--limit 은 '이름=장수' 형식입니다: {text}")
        name, count = text.split("=", 1)
        limits[name.strip()] = int(count)
    summary = merge(REPO / "datasets", args.out, args.train, args.val or args.train[:1], limits, args.seed)
    print(f"합친 데이터셋: datasets/{args.out}  (클래스 {summary['names']})")
    for name, c in summary["counts"].items():
        share = f"{c['train'] / summary['total_train']:.0%}" if c.get("train") else "-"
        print(f"  {name:<24} 학습 {c.get('train', 0):>6}장 ({share})   검증 {c.get('val', 0):>5}장")
    print(f"  {'합계':<24} 학습 {summary['total_train']:>6}장          검증 {summary['total_val']:>5}장")
    print(f"\n학습:  python3 src/train.py --data {args.out} --name {args.out} --batch 16")


if __name__ == "__main__":
    main()
