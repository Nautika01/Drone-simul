#!/usr/bin/env python3
"""학습한 모델을 정제된 데이터셋의 시험용(test) 이미지로 채점한다.

학습 중에 보는 점수(val)는 모델을 고르는 데 쓰이므로 최종 성적으로 삼으면 안 된다.
여기서는 학습에 전혀 쓰지 않은 시험용 이미지로 채점하고, 출처별로 나눠서도 보여준다.

  - 시험용 전체      : 무엇을 무엇으로 헷갈렸는지까지 센다. 그림은 models/<이름>/ 의 test/(PR 곡선)와 test_conf25/(혼동행렬)에 남는다
  - 같은 출처 시험용 : 학습 데이터와 같은 데이터셋에서 떼어 둔 것. 비슷한 장면이 섞여 있어 점수가 후하게 나온다
  - 외부 시험용     : 학습에 한 장도 쓰지 않은 다른 데이터셋. 새 환경에서의 성능에 더 가깝다

사용 예:
  python3 src/evaluate.py --model models/aircraft_2class/weights/best.pt --data aircraft_2class

대상이 없는 사진(비행기·헬기 등)에서 얼마나 잘못 알리는지도 재려면:
  python3 src/evaluate.py --model models/aircraft_3class_v8n/weights/best.pt --data aircraft_3class_v1 \\
      --no-target aircraft_manned_test_v1
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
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


def score(model, config: Path, imgsz: int, batch: int, device, plots_to: Path | None = None) -> dict:
    """plots_to 를 주면 그 폴더에 PR 곡선 등 그림을 남긴다."""
    save = plots_to or config.parent / "runs" / config.stem
    m = model.val(data=str(config), split="val", imgsz=imgsz, batch=batch, device=device,
                  plots=plots_to is not None, verbose=False, project=str(save.parent), name=save.name, exist_ok=True)
    per_class = {}
    for k, class_id in enumerate(m.box.ap_class_index.tolist()):
        p, r, ap50, ap = m.box.class_result(k)
        per_class[int(class_id)] = {"precision": float(p), "recall": float(r), "map50": float(ap50), "map": float(ap)}
    return {"precision": float(m.box.mp), "recall": float(m.box.mr), "map50": float(m.box.map50),
            "map": float(m.box.map), "per_class": per_class}


def confusion(model, config: Path, imgsz: int, batch: int, device, save: Path) -> list[list[int]]:
    """실제로 쓸 신뢰도 기준(0.25)으로 다시 돌려 헷갈린 개수를 센다. 행은 예측, 열은 정답, 마지막은 '없음'.

    score() 의 점수(mAP)는 신뢰도 0.001 부터 다 넣어 계산하는 값이라, 그 결과로 세면 버려질 탐지까지 들어간다.
    """
    m = model.val(data=str(config), split="val", imgsz=imgsz, batch=batch, device=device, conf=0.25,
                  plots=True, verbose=False, project=str(save.parent), name=save.name, exist_ok=True)
    return m.confusion_matrix.matrix.astype(int).tolist()


def show(title: str, n: int, result: dict, names: dict[int, str]) -> None:
    print(f"\n{title}  (이미지 {n}장)")
    print(f"  {'':<14} {'정밀도':>6} {'재현율':>6} {'mAP50':>7} {'mAP50-95':>9}")
    print(f"  {'전체':<14} {result['precision']:>8.0%} {result['recall']:>8.0%} "
          f"{result['map50']:>8.3f} {result['map']:>9.3f}")
    for class_id, r in sorted(result["per_class"].items()):
        print(f"  {names.get(class_id, class_id):<14} {r['precision']:>8.0%} {r['recall']:>8.0%} "
              f"{r['map50']:>8.3f} {r['map']:>9.3f}")


def show_confusion(matrix: list[list[int]], names: dict[int, str]) -> None:
    """matrix[예측][정답]. 마지막 줄은 놓친 것, 마지막 칸은 아무것도 없는 곳을 잘못 잡은 것."""
    ids = sorted(names)
    print("\n무엇을 무엇으로 봤나  (신뢰도 0.25 이상, 표시된 물체 수)")
    for t in ids:
        total = sum(row[t] for row in matrix)
        if not total:
            continue
        wrong = [f"{names[p]}(으)로 잘못 봄 {matrix[p][t]}" for p in ids if p != t and matrix[p][t]]
        print(f"  {names[t]:<14} {total}개 중 맞힘 {matrix[t][t]} ({matrix[t][t] / total:.0%}), "
              + ", ".join(wrong + [f"놓침 {matrix[-1][t]} ({matrix[-1][t] / total:.0%})"]))
    print("  아무것도 없는 곳을 잘못 잡음: " + ", ".join(f"{names[p]} {matrix[p][-1]}" for p in ids))


def no_target_images(root: Path, names: dict[int, str]) -> list[Path]:
    """대상이 없는 사진 목록. 우리 클래스(드론, 새)가 함께 찍힌 사진은 탐지해도 잘못이 아니므로 뺀다."""
    with (root / "manifest.csv").open(encoding="utf-8-sig") as f:
        return [root / "images" / r["output_file"] for r in csv.DictReader(f)
                if not set(r["classes"].split()) & set(names.values())]


def false_alarms(model, images: list[Path], imgsz: int, batch: int, device) -> dict:
    """사진마다 신뢰도 0.25 이상으로 탐지한 클래스를 센다."""
    found, wrong = Counter(), 0
    for i in range(0, len(images), batch):
        for r in model.predict([str(p) for p in images[i:i + batch]], imgsz=imgsz, conf=0.25, device=device, verbose=False):
            seen = {r.names[int(c)] for c in r.boxes.cls.tolist()}
            wrong += bool(seen)
            found.update(seen)
    return {"images": len(images), "wrong": wrong, "by_class": dict(found)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="채점할 가중치 (예: models/aircraft_2class/weights/best.pt)")
    ap.add_argument("--data", default="aircraft_2class", help="데이터셋 이름 (datasets/<이름>/)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", help="예: 0 (GPU), cpu. 생략하면 자동 선택")
    ap.add_argument("--no-target", metavar="NAME", help="대상이 없는 사진 폴더 (datasets/<이름>/). 잘못 알리는 비율을 잰다")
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
    folder = Path(args.model).resolve().parent.parent
    everything = inside + outside
    config = write_subset(root, "all", everything, names)
    results["all"] = score(model, config, args.imgsz, args.batch, device, folder / "test")
    for wrong in (folder / "test").glob("confusion_matrix*"):   # 신뢰도 0.001 기준이라 잘못 읽기 쉽다
        wrong.unlink()
    results["all"]["confusion"] = confusion(model, config, args.imgsz, args.batch, device, folder / "test_conf25")
    show("시험용 전체", len(everything), results["all"], names)
    show_confusion(results["all"]["confusion"], names)
    print(f"  그림: {folder}/ 의 test_conf25(혼동행렬), test(PR 곡선)")
    if args.no_target:
        images = no_target_images(REPO / "datasets" / args.no_target, names)
        results["no_target"] = r = false_alarms(model, images, args.imgsz, args.batch, device)
        print(f"\n대상이 없는 사진 {r['images']}장 중 {r['wrong']}장({r['wrong'] / r['images']:.0%})에서 잘못 탐지  (낮을수록 좋다)")
        print("  " + (", ".join(f"{k} {v}장" for k, v in sorted(r["by_class"].items())) or "잘못 탐지한 것 없음"))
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

    out = folder / f"evaluation_{args.data}.json"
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
