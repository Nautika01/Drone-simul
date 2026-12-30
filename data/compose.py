#!/usr/bin/env python3
"""이미 가진 사진에서 고정익을 오려 빈 풍경 사진 위에 작게 올린다 (8차 학습용 합성 사진).

작게 보이는 고정익의 옆모습이 학습 사진에 거의 없어서 모델이 회전익이라고 했다. 그것을 보강한다.
  1. 고르기  : 옆모습·비스듬한 모습을 눈으로 고른 목록 (data/side_planes.csv, 잘못 오려진 것은 뺀 196장)
  2. 오리기  : 라벨의 네모를 알려 주고 OpenCV grabCut 으로 비행기만 남긴다
  3. 올리기  : 줄이고, 뒤집고, 기울이고, 밝기를 바꿔 무작위 위치에 붙인다
  4. 정답    : 붙인 위치를 YOLO 라벨로 적는다

목록의 use 가 train 인 비행기는 학습용, check 인 비행기는 확인용(check_side)에만 쓴다.

사용 예:
  python3 data/compose.py --backgrounds datasets/aircraft_3class_v3_city/images/city --out datasets/side --count 550 --two 0.15
  python3 data/compose.py --use check --backgrounds datasets/check_city_bg_v1/images --out datasets/check_side --count 120

8차에 실제로 쓴 550장은 이 코드로 정리하기 전에 같은 방법으로 만든 것이라, 붙인 위치와 크기가 똑같지는 않다.

원본 사진의 이용 조건을 그대로 따른다. 만든 사진도 저장소에 올리거나 팀 밖에 공유하지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
FIXED_WING = 1
MIN_PX, MAX_PX = 14, 56   # 화면 너비를 960 으로 봤을 때 비행기의 긴 변
MARGIN = 5                # 화면 끝에서 띄우는 픽셀


def label_of(image: Path) -> Path:
    parts = list(image.parts)
    parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def cut(image: np.ndarray, x: float, y: float, w: float, h: float) -> np.ndarray | None:
    """라벨 네모(0~1) 안의 비행기를 오려 BGRA 로 돌려준다."""
    H, W = image.shape[:2]
    bw, bh = w * W, h * H
    pad = max(bw, bh) * 0.3 + 6
    x0, y0 = int(max(0, x * W - bw / 2 - pad)), int(max(0, y * H - bh / 2 - pad))
    x1, y1 = int(min(W, x * W + bw / 2 + pad)), int(min(H, y * H + bh / 2 + pad))
    crop = image[y0:y1, x0:x1]
    scale = 160 / max(crop.shape[:2]) if max(crop.shape[:2]) < 160 else min(1, 400 / max(crop.shape[:2]))
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    left, top = max(1, int((x * W - bw / 2 - x0) * scale) - 1), max(1, int((y * H - bh / 2 - y0) * scale) - 1)
    rect = (left, top, min(int(bw * scale) + 2, crop.shape[1] - left - 2), min(int(bh * scale) + 2, crop.shape[0] - top - 2))
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.setRNGSeed(1)
    cv2.grabCut(crop, mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), 7, cv2.GC_INIT_WITH_RECT)
    keep = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    count, parts, stats, _ = cv2.connectedComponentsWithStats(keep)
    if count < 2:
        return None
    area = stats[1:, cv2.CC_STAT_AREA]
    keep = np.isin(parts, 1 + np.flatnonzero(area >= area.max() * 0.04))   # 떨어진 작은 조각은 버린다
    ys, xs = np.where(keep)
    return np.dstack([crop, keep.astype(np.uint8) * 255])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def paste(scene: np.ndarray, plane: np.ndarray, size: float, rng: random.Random) -> tuple:
    """scene 에 plane 을 긴 변 size 픽셀로 붙이고 YOLO 라벨을 돌려준다."""
    if rng.random() < 0.5:
        plane = plane[:, ::-1]
    h, w = plane.shape[:2]
    side = int(math.hypot(h, w)) + 4
    turn = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-12, 12), 1)
    turn[:, 2] += (side / 2 - w / 2, side / 2 - h / 2)
    p = plane.astype(np.float32)
    p[:, :, :3] *= p[:, :, 3:] / 255                      # 오린 자리의 색이 가장자리에 번지지 않게
    p = cv2.warpAffine(p, turn, (side, side))
    ys, xs = np.where(p[:, :, 3] > 40)
    p = p[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = size / max(p.shape[:2])
    p = cv2.resize(p, (max(3, round(p.shape[1] * scale)), max(3, round(p.shape[0] * scale))),
                   interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    p = np.clip(p, 0, 255)
    h, w = p.shape[:2]
    H, W = scene.shape[:2]
    x, y = rng.randint(MARGIN, W - w - MARGIN), rng.randint(MARGIN, int((H - h - MARGIN) * 0.85))   # 맨 아래 바닥은 피한다
    under = scene[y:y + h, x:x + w].astype(np.float32)
    alpha = p[:, :, 3:] / 255
    color = p[:, :, :3] * rng.uniform(0.55, 1.15) * 0.93 + under.mean((0, 1)) * alpha * 0.07         # 밝기를 바꾸고 주변색을 조금 섞는다
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 2.5, under.shape) * alpha
    scene[y:y + h, x:x + w] = np.clip(under * (1 - alpha) + color + noise, 0, 255).astype(np.uint8)
    return FIXED_WING, (x + w / 2) / W, (y + h / 2) / H, w / W, h / H


def dealer(items: list, rng: random.Random):
    """모두 한 번씩 쓴 다음에 다시 섞어서 나눠 준다."""
    while True:
        deck = items[:]
        rng.shuffle(deck)
        yield from deck


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--planes", default=str(REPO / "data" / "side_planes.csv"), help="오릴 사진 목록 (file, use)")
    ap.add_argument("--images", default="datasets/aircraft_3class_v2/images/train", help="목록의 사진이 있는 폴더")
    ap.add_argument("--backgrounds", required=True, help="배경 사진 폴더. 라벨에 물체가 있는 사진은 쓰지 않는다")
    ap.add_argument("--use", choices=["train", "check"], default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, required=True, help="만들 장수")
    ap.add_argument("--two", type=float, default=0.0, help="한 장에 두 대를 올릴 확률")
    ap.add_argument("--seed", type=int, default=8)
    args = ap.parse_args()

    planes = {}
    with open(args.planes, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["use"] != args.use:
                continue
            path = Path(args.images) / row["file"]
            image = cv2.imread(str(path))
            if image is None:
                raise SystemExit(f"사진이 없습니다: {path}")
            plane = cut(image, *map(float, label_of(path).read_text().split()[1:5]))
            if plane is not None:
                planes[row["file"]] = plane
    scenes = [p for p in sorted(Path(args.backgrounds).glob("*.jpg"))
              if not label_of(p).is_file() or not label_of(p).read_text().strip()]
    if not planes or not scenes:
        raise SystemExit(f"비행기 {len(planes)}대, 배경 {len(scenes)}장입니다. 폴더를 확인해 주세요.")
    print(f"비행기 {len(planes)}대, 배경 {len(scenes)}장")

    out = Path(args.out)
    for name in ("images", "labels"):
        (out / name).mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    next_plane, next_scene = dealer(sorted(planes), rng), dealer(scenes, rng)
    with (out / "list.csv").open("w", newline="", encoding="utf-8-sig") as f:
        log = csv.writer(f)
        log.writerow(["output_file", "background", "plane_from", "px_at_960"])
        for i in range(args.count):
            background = next(next_scene)
            scene = cv2.imread(str(background))
            if rng.random() < 0.5:
                scene = scene[:, ::-1].copy()
            labels, used, sizes = [], [], []
            for _ in range(2 if rng.random() < args.two else 1):
                name = next(next_plane)
                px = math.exp(rng.uniform(math.log(MIN_PX), math.log(MAX_PX)))
                labels.append(paste(scene, planes[name], px * max(scene.shape[:2]) / 960, rng))
                used.append(name)
                sizes.append(f"{px:.0f}")
            stem = f"side_{i:04d}"
            cv2.imwrite(str(out / "images" / f"{stem}.jpg"), scene, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(82, 95)])
            (out / "labels" / f"{stem}.txt").write_text("".join("%d %.6f %.6f %.6f %.6f\n" % l for l in labels))
            log.writerow([f"{stem}.jpg", background.name, "|".join(used), "|".join(sizes)])
    print(f"{args.count}장을 만들었습니다: {out}")


if __name__ == "__main__":
    main()
