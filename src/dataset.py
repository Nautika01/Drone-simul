"""시뮬레이션 영상과 정답 박스를 탐지 모델 학습용 데이터셋(YOLO 형식)으로 저장한다.

구조 (datasets/<이름>/):
  images/train, images/val : 영상 프레임 (jpg)
  labels/train, labels/val : 같은 이름의 txt. 한 줄에 "클래스 중심x 중심y 너비 높이" (0~1 로 정규화)
  data.yaml                : 학습 스크립트가 읽는 설정

연속된 프레임은 서로 거의 같아서, 프레임 단위로 무작위로 나누면 검증 점수가 부풀려진다.
그래서 시간을 block 초 단위로 끊어 5개 중 1개 구간을 통째로 검증용(val)으로 돌린다.
"""

from __future__ import annotations

from pathlib import Path

import cv2


class DatasetWriter:
    def __init__(self, root: str | Path, class_names: list[str], run_id: str,
                 interval: float = 0.5, tolerance: float = 0.02, min_size: int = 6, block: float = 10.0):
        self.root = Path(root)
        self.class_names = class_names
        self.run_id = run_id
        self.interval = interval      # 저장 간격 (시뮬 초)
        self.tolerance = tolerance    # 영상과 정답의 시각 차이 허용치 (초)
        self.min_size = min_size      # 긴 변이 이보다 작은 정답 박스는 라벨에서 제외 (픽셀)
        self.block = block
        self._last_t: float | None = None
        self.saved = {"train": 0, "val": 0}
        self.boxes = 0
        for split in ("train", "val"):
            (self.root / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.root / "labels" / split).mkdir(parents=True, exist_ok=True)
        self._write_yaml()

    def _write_yaml(self) -> None:
        lines = [f"path: {self.root.resolve()}", "train: images/train", "val: images/val", "names:"]
        lines += [f"  {i}: {name}" for i, name in enumerate(self.class_names)]
        (self.root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def maybe_save(self, frame, sim_t: float, frame_no: int, gt: list[dict], dt: float,
                   by_label: dict) -> bool:
        """조건이 맞으면 프레임과 라벨을 저장한다. gt 항목: {"label": int, "box": [x1, y1, x2, y2]}"""
        if dt > self.tolerance:
            return False
        if self._last_t is not None and 0 <= sim_t - self._last_t < self.interval:
            return False
        self._last_t = sim_t

        h, w = frame.shape[:2]
        lines = []
        for g in gt:
            info = by_label.get(int(g["label"]))
            if not info or info["group"] not in self.class_names:
                continue
            x1, y1, x2, y2 = (float(v) for v in g["box"])
            x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))
            y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
            bw, bh = x2 - x1, y2 - y1
            # 긴 변을 기준으로 거른다. 짧은 변으로 거르면 옆에서 본 비행기처럼 가늘게 보이는 물체가 라벨에서 빠져
            # '보이는데 정답이 없는' 사진이 되고, 모델이 그런 물체를 배경으로 배운다.
            # 짧은 변이 2픽셀도 안 되는 것은 화면 가장자리에 걸린 조각이라 뺀다
            if max(bw, bh) < self.min_size or min(bw, bh) < 2:
                continue
            cls = self.class_names.index(info["group"])
            lines.append(f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {bw / w:.6f} {bh / h:.6f}")

        split = "val" if int(sim_t // self.block) % 5 == 4 else "train"
        stem = f"{self.run_id}_{frame_no:06d}"
        cv2.imwrite(str(self.root / "images" / split / f"{stem}.jpg"), frame)
        # 물체가 없는 프레임도 빈 라벨로 저장한다 (배경을 물체로 착각하지 않도록 학습에 도움이 된다)
        (self.root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                                 encoding="utf-8")
        self.saved[split] += 1
        self.boxes += len(lines)
        return True

    def summary(self) -> str:
        return (f"학습 데이터 저장: {self.root}/  (이번 실행에서 train {self.saved['train']}장, "
                f"val {self.saved['val']}장, 박스 {self.boxes}개)")
