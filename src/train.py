#!/usr/bin/env python3
"""시뮬레이션에서 모은 데이터로 탐지 모델을 추가 학습(파인튜닝)한다.

먼저 데이터를 모은다:
  python3 src/detect.py --fly --save-dataset sim

그다음 학습한다:
  python3 src/train.py --data sim
  python3 src/train.py --data sim --epochs 50 --imgsz 960

학습이 끝나면 가중치 경로(models/<이름>/weights/best.pt)를 알려준다. 그 모델로 다시 평가한다:
  python3 src/detect.py --model models/sim/weights/best.pt --fly --label 학습후

주의: 학습한 장면에서 그대로 평가하면 점수가 실제보다 좋게 나온다(같은 물체, 같은 배경을 외운 결과).
학습에 쓰지 않은 배치에서 평가해야 한다: OBJECTS=config/objects_b.json bash scripts/run_sim.sh
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def count_images(folder: Path) -> int:
    return sum(1 for p in folder.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="sim", help="데이터셋 이름 (datasets/<이름>/) 또는 data.yaml 경로")
    ap.add_argument("--model", default="yolo11n.pt", help="시작 가중치")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640, help="학습 해상도. 멀리 있는 작은 물체가 중요하면 960")
    ap.add_argument("--batch", type=int, default=8)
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
                device=device, project=str(REPO / "models"), name=name, exist_ok=True, plots=False,
                verbose=False)

    best = REPO / "models" / name / "weights" / "best.pt"
    print("\n학습 완료")
    print(f"  가중치: {best}")
    print("  이 모델로 평가:")
    print(f"    python3 src/detect.py --model {best.relative_to(REPO)} --fly --label 학습후")


if __name__ == "__main__":
    main()
