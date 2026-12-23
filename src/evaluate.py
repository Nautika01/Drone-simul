#!/usr/bin/env python3
"""학습한 모델을 정제된 데이터셋의 시험용(test) 이미지로 채점한다.

학습 중에 보는 점수(val)는 모델을 고르는 데 쓰이므로 최종 성적으로 삼으면 안 된다.
여기서는 학습에 전혀 쓰지 않은 시험용 이미지로 채점하고, 출처별로 나눠서도 보여준다.

  - 같은 출처 시험용 : 학습 데이터와 같은 데이터셋에서 떼어 둔 것. 비슷한 장면이 섞여 있어 점수가 후하게 나온다
  - 외부 시험용     : 학습에 한 장도 쓰지 않은 다른 데이터셋. 새 환경에서의 성능에 더 가깝다

사용 예:
  python3 src/evaluate.py --model models/aircraft_2class/weights/best.pt --data aircraft_2class
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCES = REPO / "data" / "sources.json"


def test_images_by_source(root: Path) -> dict[str, list[Path]]:
    """manifest.csv 에서 시험용 이미지를 출처별로 모은다."""
    manifest = root / "manifest.csv"
    if not manifest.is_file():
        raise SystemExit(f"manifest.csv 가 없습니다: {manifest}\n이 도구는 data/prepare.py 로 만든 데이터셋용입니다.")
    out = defaultdict(list)
    with manifest.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["status"] == "keep" and row["split"] == "test":
                out[row["source"]].append(root / "images" / "test" / row["output_file"])
    return out


def class_names(root: Path) -> dict[int, str]:
    import yaml
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
    return dict(names) if isinstance(names, dict) else dict(enumerate(names))


def write_subset(root: Path, key: str, images: list[Path], names: dict[int, str]) -> Path:
    """이미지 목록으로 채점용 설정 파일을 만든다 (라벨은 images -> labels 로 바꾼 경로에서 찾는다)."""
    folder = root / "eval_lists"
    folder.mkdir(exist_ok=True)
    listing = folder / f"{key}.txt"
    listing.write_text("\n".join(str(p.resolve()) for p in images) + "\n", encoding="utf-8")
    config = folder / f"{key}.yaml"
    lines = [f"path: {root.resolve()}", "train: images/train", f"val: {listing.resolve()}", "names:"]
    lines += [f"  {i}: {n}" for i, n in sorted(names.items())]
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config


def score(model, config: Path, imgsz: int, batch: int, device) -> dict:
    m = model.val(data=str(config), split="val", imgsz=imgsz, batch=batch, device=device,
                  plots=False, verbose=False, project=str(config.parent / "runs"), name=config.stem, exist_ok=True)
    per_class = {}
    for k, class_id in enumerate(m.box.ap_class_index.tolist()):
        p, r, ap50, ap = m.box.class_result(k)
        per_class[int(class_id)] = {"precision": float(p), "recall": float(r), "map50": float(ap50), "map": float(ap)}
    return {"precision": float(m.box.mp), "recall": float(m.box.mr), "map50": float(m.box.map50),
            "map": float(m.box.map), "per_class": per_class}


def show(title: str, n: int, result: dict, names: dict[int, str]) -> None:
    print(f"\n{title}  (이미지 {n}장)")
    print(f"  {'':<14} {'정밀도':>6} {'재현율':>6} {'mAP50':>7} {'mAP50-95':>9}")
    print(f"  {'전체':<14} {result['precision']:>8.0%} {result['recall']:>8.0%} "
          f"{result['map50']:>8.3f} {result['map']:>9.3f}")
    for class_id, r in sorted(result["per_class"].items()):
        print(f"  {names.get(class_id, class_id):<14} {r['precision']:>8.0%} {r['recall']:>8.0%} "
              f"{r['map50']:>8.3f} {r['map']:>9.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="채점할 가중치 (예: models/aircraft_2class/weights/best.pt)")
    ap.add_argument("--data", default="aircraft_2class", help="데이터셋 이름 (datasets/<이름>/)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", help="예: 0 (GPU), cpu. 생략하면 자동 선택")
    args = ap.parse_args()

    root = REPO / "datasets" / args.data
    by_source = test_images_by_source(root)
    if not by_source:
        raise SystemExit("시험용 이미지가 없습니다.")
    names = class_names(root)
    roles = {k: v.get("role", "train") for k, v in json.loads(SOURCES.read_text(encoding="utf-8"))["sources"].items()}
    titles = {k: v.get("title", k) for k, v in json.loads(SOURCES.read_text(encoding="utf-8"))["sources"].items()}
    inside = [p for key, imgs in by_source.items() if roles.get(key) != "test" for p in imgs]
    outside = [p for key, imgs in by_source.items() if roles.get(key) == "test" for p in imgs]

    import torch
    from ultralytics import YOLO
    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu")
    model = YOLO(args.model)
    print(f"모델: {args.model}\n데이터셋: {root}")

    results = {}
    if inside:
        results["same_source"] = score(model, write_subset(root, "same_source", inside, names), args.imgsz, args.batch, device)
        show("같은 출처 시험용 (학습 데이터와 같은 데이터셋에서 떼어 둔 것. 점수가 후하게 나온다)",
             len(inside), results["same_source"], names)
    if outside:
        results["external"] = score(model, write_subset(root, "external", outside, names), args.imgsz, args.batch, device)
        show("외부 시험용 (학습에 한 장도 쓰지 않은 데이터셋. 새 환경 성능에 더 가깝다)",
             len(outside), results["external"], names)
    for key, images in sorted(by_source.items()):
        if roles.get(key) == "test" or len(images) < 20:
            continue
        results[key] = score(model, write_subset(root, key, images, names), args.imgsz, args.batch, device)
        show(f"출처별: {titles.get(key, key)}", len(images), results[key], names)

    out = Path(args.model).resolve().parent.parent / f"evaluation_{args.data}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n기록: {out}")
    if "same_source" in results and "external" in results:
        gap = results["same_source"]["map50"] - results["external"]["map50"]
        print(f"같은 출처와 외부의 mAP50 차이: {gap:+.3f}  (같은 출처 - 외부)")
        if gap > 0.05:
            print("  같은 출처 쪽이 뚜렷이 높다: 모델이 학습 데이터의 장면에 맞춰져 있을 가능성이 있다. 외부 쪽을 실제 성능에 가까운 값으로 본다.")
        elif gap < -0.05:
            print("  외부 쪽이 오히려 높다: 새 환경에서 더 잘한다는 뜻이 아니라, 외부 시험용 사진이 더 쉬운 것(크고 또렷하게 찍힘)일 가능성이 높다.")
            print("  외부 시험용으로는 모델의 약점이 드러나지 않으므로, 어려운 조건은 출처별 점수와 시뮬 실험으로 본다.")
        else:
            print("  두 점수가 비슷하다: 다른 출처의 사진에서도 성능이 유지된다.")
    print("[읽을 때 주의] 외부 시험용은 장수가 적어 점수가 크게 흔들린다. 한두 장 차이로 몇 %씩 달라진다.")


if __name__ == "__main__":
    main()
