#!/usr/bin/env python3
"""사전학습된 YOLOv8 모델에 우리 데이터를 추가로 가르친다 (전이학습).

정제한 사진 데이터로 학습:
  python3 src/train.py --data aircraft_3class_v1 --name aircraft_3class_v8n
  python3 src/train.py --data aircraft_3class_v1 --imgsz 960 --batch 8 --name aircraft_3class_v8n_960   # 작은 물체용

시뮬레이션에서 모은 데이터로 학습하려면 먼저 데이터를 모은다:
  python3 src/detect.py --fly --save-dataset sim

그다음 학습한다:
  python3 src/train.py --data sim
  python3 src/train.py --data sim --epochs 50 --imgsz 960

GPU 메모리가 부족하다고 나오면 --batch 를 8, 4 로 줄인다.

학습이 끝나면 models/<이름>/ 에 결과가 남는다:
  weights/best.pt       검증 점수(mAP)가 가장 좋았던 때의 모델. 채점과 시뮬에는 이것을 쓴다
  weights/last.pt       마지막 epoch 의 모델
  results.png 또는 .svg 손실, 정밀도·재현율, mAP 곡선 (숫자는 results.csv)
무엇을 무엇으로 헷갈렸는지(혼동행렬)는 evaluate.py 로 본다. 이 폴더의 confusion_matrix 는 신뢰도 0.001 부터 센 것이다.
그 모델로 시뮬에서 다시 평가한다:
  python3 src/detect.py --model models/sim/weights/best.pt --fly --label 학습후

주의: 학습한 장면에서 그대로 평가하면 점수가 실제보다 좋게 나온다(같은 물체, 같은 배경을 외운 결과).
학습에 쓰지 않은 배치에서 평가해야 한다: OBJECTS=config/objects_b.json bash scripts/run_sim.sh
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def count_images(folder: Path) -> int:
    return sum(1 for p in folder.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def read_curve(path: Path, epochs: int) -> list[str]:
    """results.csv 로 언제 가장 좋았는지, 더 학습할 만한지, 과적합인지 알려준다."""
    with path.open(encoding="utf-8") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    score = [float(r["metrics/mAP50-95(B)"]) for r in rows]
    train, val = ([float(r[f"{s}/box_loss"]) + float(r[f"{s}/cls_loss"]) for r in rows] for s in ("train", "val"))
    best, low = score.index(max(score)), val.index(min(val))
    lines = [f"검증 점수가 가장 좋았던 때: {best + 1}번째 epoch (mAP50-95 {score[best]:.3f}, 모두 {len(rows)}번 학습)"]
    if val[-1] > val[low] * 1.05 and train[-1] < train[low]:
        lines.append(f"[과적합 의심] {low + 1}번째 epoch 뒤로 학습 손실은 줄었는데 검증 손실은 늘었다. results 그래프를 확인한다")
    elif len(rows) == epochs and best >= epochs - 2:
        lines.append("끝까지 점수가 오르고 있었다. --epochs 를 늘리면 더 좋아질 수 있다")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="sim", help="데이터셋 이름 (datasets/<이름>/) 또는 data.yaml 경로")
    ap.add_argument("--model", default="yolov8n.pt", help="시작 가중치 (사전학습 모델)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=20, help="검증 점수가 이 epoch 수만큼 좋아지지 않으면 일찍 멈춤")
    ap.add_argument("--imgsz", type=int, default=640, help="학습 해상도. 멀리 있는 작은 물체가 중요하면 960")
    ap.add_argument("--batch", type=int, default=16, help="한 번에 학습할 장수. GPU 메모리가 부족하면 8, 4 로 줄인다")
    ap.add_argument("--name", help="결과 이름 (기본: 데이터셋 이름)")
    ap.add_argument("--device", help="예: 0 (GPU), cpu. 생략하면 자동 선택")
    args = ap.parse_args()

    data = Path(args.data)
    if data.suffix != ".yaml":
        data = REPO / "datasets" / args.data / "data.yaml"
    if not data.is_file():
        raise SystemExit(f"데이터셋이 없습니다: {data}\n먼저 python3 src/detect.py --fly --save-dataset {args.data}")
    root = data.parent
    def count(split: str) -> int:
        """이미지 폴더가 있으면 그 안을 세고, 목록 파일(data/merge.py 로 합친 데이터셋)이면 줄 수를 센다."""
        listing = root / f"{split}.txt"
        if not (root / "images" / split).is_dir() and listing.is_file():
            return sum(1 for line in listing.read_text(encoding="utf-8").splitlines() if line.strip())
        return count_images(root / "images" / split)

    n_train, n_val = count("train"), count("val")
    print(f"데이터셋: {root}  (train {n_train}장, val {n_val}장)")
    if n_train < 20:
        raise SystemExit("학습 이미지가 너무 적습니다(20장 미만). 비행을 더 해서 데이터를 모으세요.")

    data_for_training = data
    if n_val == 0:
        # 검증용 구간이 아직 없을 만큼 짧게 모은 경우: 학습 데이터로 대신 검증한다(점수는 참고만)
        print("[주의] 검증용(val) 이미지가 없어 학습 이미지로 대신 검증합니다. 점수가 부풀려져 나옵니다.")
        data_for_training = root / "data_trainval.yaml"
        data_for_training.write_text(
            data.read_text(encoding="utf-8").replace("val: images/val", "val: images/train"), encoding="utf-8")

    import torch
    from ultralytics import YOLO

    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu")
    print(f"학습 장치: {'GPU' if device != 'cpu' else 'CPU (느릴 수 있음)'}")

    name = args.name or root.name
    model = YOLO(args.model)
    model.train(data=str(data_for_training), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=device, project=str(REPO / "models"), name=name, exist_ok=True,
                patience=args.patience, plots=True)

    best = REPO / "models" / name / "weights" / "best.pt"
    print("\n학습 완료")
    for line in read_curve(best.parents[1] / "results.csv", args.epochs):
        print(f"  {line}")
    print(f"  가중치: {best}")
    print(f"  그래프: {best.parents[1]}/ 의 results")
    if (root / "manifest.csv").is_file():
        print("  시험용 사진으로 채점:")
        print(f"    python3 src/evaluate.py --model {best.relative_to(REPO)} --data {root.name} --imgsz {args.imgsz}")
        return
    print("  이 모델로 평가:")
    print(f"    python3 src/detect.py --model {best.relative_to(REPO)} --fly --label 학습후")


if __name__ == "__main__":
    main()
