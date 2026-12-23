#!/usr/bin/env python3
"""공개 데이터셋(Roboflow YOLOv8 zip) 여러 개를 점검·정제해 학습용 데이터셋 하나로 만든다.

하는 일 (순서대로):
  1. zip 풀기, 어떤 데이터셋인지 식별 (zip 안 data.yaml 의 roboflow.project)
  2. 형식 점검: 깨진 이미지, 라벨 없는 이미지, 잘못된 좌표·클래스 번호, 넓이 0 박스
  3. 클래스 통일: data/sources.json 의 규칙으로 목표 클래스에 대응, 대응 안 되는 것은 버리고 기록
  4. 중복 제거: 완전히 같은 파일, 거의 같은 이미지(크기·압축만 다른 것), 영상 프레임 솎아내기
  5. 라벨 통계: 클래스별 장수, 박스 크기 분포, 화면을 덮는 박스 비율 등
  6. 분할: 같은 영상·비슷한 이미지 묶음이 학습/검증/시험 중 한쪽에만 들어가게 나눔
  7. 결과 쓰기: 정제된 데이터셋, 이미지별 처리 내역(manifest.csv), 리포트(report.md),
     사람이 눈으로 확인할 검토용 이미지(review/)

사용 예:
  python3 data/prepare.py --zips /mnt/c/Users/이름/Downloads/roboflow
  python3 data/prepare.py --zips ~/zips --out datasets/aircraft_v1 --max-per-video 30

원본 zip 은 건드리지 않는다. 결과 폴더는 실행할 때마다 새로 만든다.
끝나면 report.md 를 읽고, review/ 의 이미지에서 박스와 클래스가 맞는지 눈으로 확인한다.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
CONFIG = Path(__file__).resolve().parent / "sources.json"
EXCLUDE = Path(__file__).resolve().parent / "exclude.csv"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "test": "test"}
VIDEO_PATTERN = re.compile(r"^(?P<video>.+?)[_.-](?:mp4|mov|avi|mkv|webm|m4v)[-_]?(?P<frame>\d+)", re.I)
STOCK_NAME = re.compile(r"-\d{3}nw-\d{5,}")
SIZE_BUCKETS = [("작음(<32px)", 0, 32), ("중간(32~96px)", 32, 96), ("큼(>=96px)", 96, 10 ** 9)]
REASON_KO = {"label_file_missing": "라벨 파일 없음", "only_unmapped_classes": "대응 안 되는 클래스만 있음",
             "contains_unmapped_class": "대응 안 되는 클래스가 섞여 있음", "exact_duplicate": "완전히 같은 파일",
             "near_duplicate": "거의 같은 이미지", "flipped_duplicate": "뒤집거나 돌린 같은 이미지",
             "video_frame_thinned": "영상 프레임 솎아냄", "same_name_copy": "원본 이름이 같은 사본",
             "stock_watermark": "스톡 사진", "unlabeled_aircraft": "라벨 없는 유인 항공기",
             "manual_exclude": "눈으로 확인해서 제외",
             "only_tiny_boxes": "너무 작은 박스만 있음"}


# ---------------------------------------------------------------- 읽기

def parse_data_yaml(path: Path) -> dict:
    """data.yaml 에서 클래스 이름과 Roboflow 정보를 읽는다."""
    import yaml
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    names = data.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return {"names": [str(n) for n in names], "roboflow": data.get("roboflow") or {}}


def original_stem(filename: str) -> str:
    """Roboflow 가 붙인 '.rf.<해시>' 와 '_jpg' 꼬리를 떼어 원래 파일 이름을 되찾는다."""
    stem = Path(filename).stem
    stem = re.sub(r"\.rf\.[0-9a-zA-Z]+$", "", stem)
    return re.sub(r"_(jpg|jpeg|png|bmp|webp)$", "", stem, flags=re.I)


def video_group(stem: str) -> str | None:
    """영상에서 뽑은 프레임이면 영상 이름을 돌려준다 (예: 'flight1_mp4-0034' -> 'flight1')."""
    m = VIDEO_PATTERN.match(stem)
    return m.group("video") if m else None


def sequence_name(stem: str, prefixes: list[str], patterns: list[str] = ()) -> str | None:
    """확장자 표시가 없는 연속 프레임이면 묶음 이름을 돌려준다 (예: 'video17_0100_JPEG' -> 'video17').

    prefixes 는 설정(sequence_names)에 적은 정규식이다. 이름만 보고는 영상인지 알 수 없으므로 사람이 확인한 것만 적는다.
    patterns(설정의 sequence_patterns)는 '_번호' 꼴이 아닌 이름용이다. 이름 전체에 맞춰 첫 괄호를 묶음 이름으로 쓴다
    (괄호가 없으면 맞는 이미지 전체가 한 묶음).
    """
    for prefix in prefixes:
        m = re.match(rf"({prefix})[_-]\d+", stem, re.I)
        if m:
            return m.group(1).lower()
    for pattern in patterns:
        m = re.fullmatch(pattern, stem, re.I)
        if m:
            return m.group(1).lower() if m.groups() else pattern
    return None


def clip_key(it: dict) -> tuple[str, str] | None:
    """이 이미지가 속한 영상. 같은 영상이 여러 데이터셋에 들어 있으면(sequence_scope) 데이터셋이 달라도 같은 값이다."""
    if it["sequence"]:
        return it["sequence_scope"], it["sequence"]
    return (it["source"], it["video"]) if it["video"] else None


THUMB = (240, 180)


def has_black_corner(thumb: np.ndarray) -> bool:
    """모서리가 검은가. 기울인 증강본의 빈자리를 찾는 용도이며, 어두운 사진도 걸리므로 이것만으로 지우지는 않는다."""
    dark, s = thumb.max(axis=2), 7
    return any(np.median(c) < 14 for c in (dark[:s, :s], dark[:s, -s:], dark[-s:, :s], dark[-s:, -s:]))


def has_stock_bar(thumb: np.ndarray) -> bool:
    """맨 아래에 스톡 사진 사이트의 흰 띠와 작은 글자가 있는가 (THUMB 크기의 컬러 이미지).

    흰 배경의 상품 사진도 아래쪽이 희기 때문에, 띠의 양 끝이 비어 있거나(글자가 가운데에만 있음)
    띠 바로 위가 희지 않을 때만 워터마크로 본다.
    """
    gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
    bar = gray[169:]
    if not (0.70 < (bar > 225).mean() < 0.905 and 0.02 < (bar < 170).mean() < 0.12):
        return False
    white = gray[170:] > 215
    empty_ends = white[:, :18].mean() > 0.97 and white[:, -18:].mean() > 0.97
    return bool(empty_ends or (gray[153:163] > 225).mean() < 0.5)


def dhash(gray: np.ndarray) -> int:
    """지각 해시(64비트). 크기를 줄이고 옆 칸과 밝기를 비교한다. 크기·압축이 달라도 거의 같은 값이 나온다."""
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def dhash_variants(gray: np.ndarray) -> list[int]:
    """좌우 뒤집기와 90도 회전으로 만들 수 있는 나머지 7가지 방향의 지각 해시.

    증강본(뒤집거나 돌린 사본)을 원본처럼 올려 둔 데이터셋에서 같은 사진을 찾아내는 데 쓴다.
    """
    out = []
    for flipped in (False, True):
        base = cv2.flip(gray, 1) if flipped else gray
        for turn in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
            if not flipped and turn is None:
                continue
            out.append(dhash(base if turn is None else cv2.rotate(base, turn)))
    return out


def _popcount(values: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return table[values.view(np.uint8).reshape(values.shape + (8,))].sum(axis=-1)


def orientation_matches(queries: np.ndarray, targets: np.ndarray, distance: int, batch: int = 512):
    """queries 의 각 해시와 distance 비트 이내인 targets 의 위치를 (query 번호, target 번호) 배열로 돌려준다."""
    rows, cols = [], []
    targets = targets.astype(np.uint64)
    for start in range(0, len(queries), batch):
        part = queries[start:start + batch].astype(np.uint64)
        near = _popcount(part[:, None] ^ targets[None, :]) <= distance
        r, c = np.nonzero(near)
        rows.append(r + start)
        cols.append(c)
    if not rows:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(rows), np.concatenate(cols)


def orientation_clusters(hashes: list[int], variants: list[list[int]], distance: int) -> list[int]:
    """near_duplicate_clusters 와 같되, 뒤집거나 90도 돌린 것도 같은 이미지로 묶는다."""
    base = near_duplicate_clusters(hashes, distance)
    if not hashes:
        return base
    uf = UnionFind(len(hashes))
    for i, root in enumerate(base):
        uf.union(i, root)
    targets = np.array(hashes, dtype=np.uint64)
    flat = np.array([v for row in variants for v in row], dtype=np.uint64)
    per = len(variants[0]) if variants and variants[0] else 0
    if per:
        rows, cols = orientation_matches(flat, targets, distance)
        for r, c in zip((rows // per).tolist(), cols.tolist()):
            uf.union(r, c)
    return [uf.find(i) for i in range(len(hashes))]


def read_labels(path: Path, n_classes: int) -> tuple[list[tuple[int, float, float, float, float]], Counter]:
    """YOLO 라벨을 읽어 (클래스, x1, y1, x2, y2: 0~1) 목록과 문제 건수를 돌려준다. 다각형은 박스로 바꾼다."""
    boxes, issues = [], Counter()
    if not path.is_file():
        issues["label_file_missing"] += 1
        return boxes, issues
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            cls = int(float(parts[0]))
            values = [float(v) for v in parts[1:]]
        except ValueError:
            issues["unparseable_row"] += 1
            continue
        if not all(np.isfinite(values)):
            issues["unparseable_row"] += 1
            continue
        if len(values) == 4:
            cx, cy, w, h = values
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        elif len(values) >= 6 and len(values) % 2 == 0:
            xs, ys = values[0::2], values[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            issues["polygon_converted"] += 1
        else:
            issues["wrong_column_count"] += 1
            continue
        if not 0 <= cls < n_classes:
            issues["class_id_out_of_range"] += 1
            continue
        if min(x1, y1) < -0.01 or max(x2, y2) > 1.01:
            issues["box_out_of_bounds_clipped"] += 1
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            issues["zero_area_box"] += 1
            continue
        boxes.append((cls, x1, y1, x2, y2))
    return boxes, issues


def extract_sources(zips_dirs: list[Path], raw_dir: Path) -> list[Path]:
    """zip 을 raw_dir 아래에 풀고, 풀린 폴더 목록을 돌려준다. 이미 풀린 폴더도 받아들인다."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    roots = []
    for item in (p for folder in zips_dirs for p in sorted(folder.iterdir())):
        if item.suffix.lower() == ".zip":
            target = raw_dir / re.sub(r"[^0-9A-Za-z._-]+", "_", item.stem)
            if not target.exists():
                print(f"  압축 푸는 중: {item.name}")
                with zipfile.ZipFile(item) as zf:
                    for member in zf.infolist():
                        # zip 안의 경로가 대상 폴더 밖을 가리키면 풀지 않는다
                        dest = (target / member.filename).resolve()
                        if not str(dest).startswith(str(target.resolve())):
                            raise SystemExit(f"zip 안에 수상한 경로가 있습니다: {member.filename}")
                    zf.extractall(target)
            roots.append(target)
        elif item.is_dir() and any(item.rglob("data.yaml")):
            roots.append(item)
    return roots


def identify_source(project: str, folder: str, names: list[str], config: dict,
                    assign: dict | None = None) -> tuple[str, str | None]:
    """이 데이터셋이 설정의 어느 출처인지 찾는다. (출처 키, 알아본 근거) 를 돌려준다.

    Roboflow 에서 자기 워크스페이스로 복사(Fork)한 뒤 받으면 프로젝트 이름이 바뀐다.
    그래서 이름이 안 맞으면 클래스 구성(match)으로 한 번 더 찾는다. 못 찾으면 근거가 None 이다.
    """
    sources = config["sources"]
    for name in (project, folder):
        if assign and name in assign:
            if assign[name] not in sources:
                raise SystemExit(f"--assign 의 대상 '{assign[name]}' 이 설정에 없습니다. 쓸 수 있는 값: {', '.join(sources)}")
            return assign[name], "직접 지정"
    if project in sources:
        return project, "프로젝트 이름"
    # 복사본은 '원래이름-임의글자' 꼴이다 (예: drone-dqeaq-byunl). 가장 길게 맞는 것을 고른다
    prefixed = [key for key in sources if project.startswith(key + "-")]
    if prefixed:
        return max(prefixed, key=len), "복사본 이름"
    lowered = {n.strip().lower() for n in names}
    hits = []
    for key, spec in sources.items():
        match = spec.get("match") or {}
        exact, include = match.get("classes_exact"), match.get("classes_include")
        if exact is not None and lowered == {c.lower() for c in exact}:
            hits.append(key)
        elif include is not None and {c.lower() for c in include} <= lowered:
            hits.append(key)
    if len(hits) == 1:
        return hits[0], "클래스 구성"
    return project, None


def scan_source(root: Path, config: dict, assign: dict | None = None) -> tuple[dict, list[dict], Counter]:
    """풀린 데이터셋 하나를 훑어 이미지별 정보를 모은다."""
    yaml_path = next(iter(sorted(root.rglob("data.yaml"))), None)
    if yaml_path is None:
        raise SystemExit(f"data.yaml 이 없습니다: {root}")
    meta = parse_data_yaml(yaml_path)
    base = yaml_path.parent
    original = str(meta["roboflow"].get("project") or root.name)
    project, matched_by = identify_source(original, root.name, meta["names"], config, assign)
    known = config["sources"].get(project) if matched_by else None
    info = {"key": project, "root": str(root), "names": meta["names"],
            "version": meta["roboflow"].get("version"), "project_in_zip": original, "matched_by": matched_by,
            "license_in_zip": meta["roboflow"].get("license"), "known": known is not None,
            **({"title": project, "role": "train", "priority": 99, "url": meta["roboflow"].get("url", ""),
                "license": meta["roboflow"].get("license", "미확인")} | (known or {}))}

    items, issues = [], Counter()
    for image_path in sorted(p for p in base.rglob("*") if p.suffix.lower() in IMAGE_EXT):
        parts = [p.lower() for p in image_path.relative_to(base).parts]
        split = next((SPLIT_ALIASES[p] for p in parts if p in SPLIT_ALIASES), "train")
        label_dir = image_path.parent.parent / "labels" if image_path.parent.name == "images" else image_path.parent
        label_path = label_dir / (image_path.stem + ".txt")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            issues["unreadable_image"] += 1
            continue
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes, label_issues = read_labels(label_path, len(meta["names"]))
        issues.update(label_issues)
        stem = original_stem(image_path.name)
        thumb = cv2.resize(image, THUMB, interpolation=cv2.INTER_AREA)
        items.append({"source": project, "path": image_path, "orig_split": split, "w": w, "h": h,
                      "stem": stem, "video": video_group(stem),
                      "sequence": sequence_name(stem, info.get("sequence_names") or [],
                                                info.get("sequence_patterns") or []),
                      "sequence_scope": info.get("sequence_scope") or project,
                      "black_corner": has_black_corner(thumb), "stock_bar": has_stock_bar(thumb),
                      "md5": hashlib.md5(image_path.read_bytes()).hexdigest(),
                      "dhash": dhash(gray), "dhash_var": dhash_variants(gray),
                      "raw_boxes": boxes, "label_missing": bool(label_issues["label_file_missing"]),
                      "status": "keep", "reason": ""})
    return info, items, issues


# ---------------------------------------------------------------- 정제

def map_class(name: str, source_info: dict, config: dict) -> tuple[str | None, str]:
    """원본 클래스 이름을 목표 클래스로. (목표 클래스 또는 None, 적용된 근거)"""
    lowered = name.strip().lower()
    overrides = {k.lower(): v for k, v in (source_info.get("class_map") or {}).items()}
    target, why = None, "대응 없음"
    if lowered in overrides:
        target, why = overrides[lowered], "지정"
    else:
        for rule in config["rules"]:
            if any(keyword in lowered for keyword in rule["keywords"]):
                target, why = rule["class"], "규칙"
                break
    merged = (config.get("merge") or {}).get(target)
    if merged:
        return merged, f"{why}, {target} 을 합침"
    return target, why


def apply_scheme(config: dict, scheme: str | None) -> dict:
    """분류 체계(2종/3종)를 고른다. 설정의 schemes 에서 classes 와 merge 를 가져온다."""
    if not scheme:
        return config
    schemes = config.get("schemes") or {}
    if scheme not in schemes:
        raise SystemExit(f"분류 체계 '{scheme}' 이 설정에 없습니다. 쓸 수 있는 값: {', '.join(schemes) or '(없음)'}")
    chosen = schemes[scheme]
    return {**config, "classes": chosen["classes"], "merge": chosen.get("merge") or {}, "scheme": scheme}


def apply_class_mapping(items: list[dict], infos: dict, config: dict) -> dict:
    """각 이미지의 박스를 목표 클래스로 바꾼다. 대응표(리포트용)를 돌려준다."""
    classes = config["classes"]
    table = {}
    for key, info in infos.items():
        table[key] = {name: map_class(name, info, config) for name in info["names"]}
    for it in items:
        mapping = table[it["source"]]
        names = infos[it["source"]]["names"]
        boxes, dropped = [], 0
        for cls, x1, y1, x2, y2 in it["raw_boxes"]:
            target, _ = mapping[names[cls]]
            if target in classes:
                boxes.append((classes.index(target), x1, y1, x2, y2))
            else:
                dropped += 1
        it["boxes"], it["dropped_boxes"] = boxes, dropped
        if it["label_missing"]:
            it["status"], it["reason"] = "drop", "label_file_missing"
        elif dropped and not boxes:
            # 버린 클래스의 물체만 있는 이미지: 배경으로 쓰면 '물체가 있는데 없다'고 가르치게 된다
            it["status"], it["reason"] = "drop", "only_unmapped_classes"
        elif dropped:
            it["status"], it["reason"] = "drop", "contains_unmapped_class"
    return table


def drop_tiny_boxes(items: list[dict], min_px: float) -> int:
    removed = 0
    for it in items:
        if it["status"] != "keep":
            continue
        kept = [b for b in it["boxes"] if min((b[3] - b[1]) * it["w"], (b[4] - b[2]) * it["h"]) >= min_px]
        if len(kept) != len(it["boxes"]):
            removed += len(it["boxes"]) - len(kept)
            if not kept:
                it["status"], it["reason"] = "drop", "only_tiny_boxes"
            it["boxes"] = kept
    return removed


def drop_stock_images(items: list[dict], infos: dict) -> None:
    """설정에 drop_stock_bar 를 켠 출처에서 스톡 사진을 뺀다.

    아래쪽 워터마크 띠로 찾고, 돌리거나 기울여서 띠가 옆이나 위로 간 사본은 파일 이름으로 찾는다
    (스톡 사이트에서 받은 미리보기는 '...-260nw-123456789' 꼴의 이름이다).
    """
    for it in items:
        stock = it["stock_bar"] or STOCK_NAME.search(it["stem"])
        if it["status"] == "keep" and stock and infos[it["source"]].get("drop_stock_bar"):
            it["status"], it["reason"] = "drop", "stock_watermark"


def drop_unlabeled_aircraft(items: list[dict], infos: dict) -> None:
    """라벨이 빈 '배경'이 실제로는 유인 항공기 사진인 출처를 정리한다.

    멀리서는 고정익 드론과 모양이 비슷해서, 배경으로 가르치면 진짜 드론까지 놓치게 된다.
    설정에서 drop_empty 는 라벨이 빈 이미지를 모두, drop_names 는 이름이 그렇게 시작하는 이미지를 뺀다.
    """
    for it in items:
        info = infos[it["source"]]
        named = any(it["stem"].lower().startswith(p.lower()) for p in info.get("drop_names") or [])
        if it["status"] == "keep" and (named or (info.get("drop_empty") and not it["raw_boxes"])):
            it["status"], it["reason"] = "drop", "unlabeled_aircraft"


def load_exclusions(path: Path) -> set[tuple[str, str]]:
    """사람이 보고 빼기로 한 이미지 목록 (source, original_file). 파일이 없으면 빈 목록."""
    if not path.is_file():
        return set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {(row["source"], row["original_file"]) for row in csv.DictReader(f)}


def drop_excluded(items: list[dict], excluded: set[tuple[str, str]]) -> int:
    """제외 목록의 이미지를 뺀다. 중복 제거 뒤에 불러야 한다: 먼저 빼면 같은 오류가 있는 사본이 대신 남는다.

    목록에는 있는데 남은 이미지 중에 없는 것의 수를 돌려준다 (정제 규칙이 바뀌어 다른 사본이 남았을 수 있다).
    """
    found = 0
    for it in items:
        if it["status"] == "keep" and (it["source"], it["path"].name) in excluded:
            it["status"], it["reason"] = "drop", "manual_exclude"
            found += 1
    return len(excluded) - found


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def near_duplicate_clusters(hashes: list[int], max_distance: int) -> list[int]:
    """지각 해시가 max_distance 비트 이내로 다른 것끼리 묶는다. 각 항목의 묶음 번호를 돌려준다.

    전부 서로 비교하면 너무 느리므로, 64비트를 (max_distance+1) 조각으로 나눠 조각 하나라도 같은 것끼리만 비교한다
    (비둘기집 원리: 다른 비트가 max_distance 개 이하면 적어도 한 조각은 완전히 같다).
    """
    uf = UnionFind(len(hashes))
    by_value = defaultdict(list)
    for i, value in enumerate(hashes):
        by_value[value].append(i)
    for same in by_value.values():
        for other in same[1:]:
            uf.union(same[0], other)
    unique = list(by_value)
    chunks = max_distance + 1
    bounds = [round(64 * k / chunks) for k in range(chunks + 1)]
    for lo, hi in zip(bounds, bounds[1:]):
        mask = (1 << (hi - lo)) - 1
        buckets = defaultdict(list)
        for value in unique:
            buckets[(value >> lo) & mask].append(value)
        for bucket in buckets.values():
            for a_i, a in enumerate(bucket):
                for b in bucket[a_i + 1:]:
                    if (a ^ b).bit_count() <= max_distance:
                        uf.union(by_value[a][0], by_value[b][0])
    return [uf.find(i) for i in range(len(hashes))]


def same_place(a: dict, b: dict) -> bool:
    """두 이미지의 물체 하나라도 같은 자리에 같은 크기로 있는가 (겹침 0.5 이상)."""
    for _, ax1, ay1, ax2, ay2 in a["boxes"]:
        for _, bx1, by1, bx2, by2 in b["boxes"]:
            inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
            if inter >= 0.5 * ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter):
                return True
    return False


def thin(frames: list[dict], limit: int) -> None:
    """이름 순으로 고르게 limit 장만 남긴다."""
    if limit <= 0 or len(frames) <= limit:
        return
    frames.sort(key=lambda it: it["stem"])
    keep = {id(frames[int(k * len(frames) / limit)]) for k in range(limit)}
    for it in frames:
        if id(it) not in keep:
            it["status"], it["reason"] = "drop", "video_frame_thinned"


def deduplicate(items: list[dict], infos: dict, max_distance: int, max_per_video: int,
                scene_distance: int = 10, max_scene: int = 200, orientation: bool = True) -> dict:
    """중복을 표시하고, 분할에 쓸 묶음(group)을 붙인다.

    묶음은 '같이 움직여야 하는 이미지들'이다. 같은 영상의 프레임, 그리고 중복까지는 아니지만 꽤 비슷한 이미지
    (지각 해시가 scene_distance 비트 이내)를 한 묶음으로 본다. 묶음이 학습/시험에 나뉘어 들어가면 시험 점수가 부풀려진다.
    """
    alive = [it for it in items if it["status"] == "keep"]

    def raw_frame(it: dict) -> bool:
        # 증강하지 않은 영상 원본. 지각 해시는 배경만 보므로 하늘을 나는 작은 기체는 위치가 달라도 같은 사진이 된다.
        # 그래서 기체 자리까지 같을 때만 중복으로 보고, 뒤집은 모양과는 비교하지 않는다 (우연히 닮은 하늘이 이어진다)
        return bool(infos[it["source"]].get("raw_frames"))

    for it in alive:
        if raw_frame(it):
            it["dhash_var"] = [it["dhash"]] * len(it["dhash_var"])

    def rank(it: dict):
        # 남길 이미지 고르기: 우선순위 높은 출처, 모서리가 검지 않은 것(기울인 증강본이 아닌 것), 해상도가 큰 것
        return (infos[it["source"]]["priority"], it["black_corner"], -(it["w"] * it["h"]), str(it["path"]))

    by_md5 = defaultdict(list)
    for it in alive:
        by_md5[it["md5"]].append(it)
    for same in by_md5.values():
        for extra in sorted(same, key=rank)[1:]:
            extra["status"], extra["reason"] = "drop", "exact_duplicate"

    alive = [it for it in alive if it["status"] == "keep"]
    by_cluster = defaultdict(list)
    for it, cluster in zip(alive, near_duplicate_clusters([it["dhash"] for it in alive], max_distance)):
        by_cluster[cluster].append(it)
    for members in by_cluster.values():
        kept = sorted((it for it in members if not raw_frame(it)), key=rank)
        for extra in kept[1:]:
            extra["status"], extra["reason"] = "drop", "near_duplicate"
        kept = kept[:1]
        for it in sorted((it for it in members if raw_frame(it)), key=rank):
            if any((it["dhash"] ^ k["dhash"]).bit_count() <= max_distance and same_place(it, k) for k in kept):
                it["status"], it["reason"] = "drop", "near_duplicate"
            else:
                kept.append(it)

    # 뒤집거나 90도 돌린 사본 (게시자가 증강본을 원본처럼 올린 경우)
    def clusters(group: list[dict], distance: int) -> list[int]:
        if orientation:
            return orientation_clusters([it["dhash"] for it in group], [it["dhash_var"] for it in group], distance)
        return near_duplicate_clusters([it["dhash"] for it in group], distance)

    if orientation:
        alive = [it for it in alive if it["status"] == "keep"]
        by_cluster = defaultdict(list)
        photos = [it for it in alive if not raw_frame(it)]
        for it, cluster in zip(photos, clusters(photos, max_distance)):
            by_cluster[cluster].append(it)
        for members in by_cluster.values():
            for extra in sorted(members, key=rank)[1:]:
                extra["status"], extra["reason"] = "drop", "flipped_duplicate"

    # 원본 이름이 같은 사본. 조금 기울인 증강본은 지각 해시로 못 잡지만 이름은 그대로 남아 있다.
    # 이름이 같아도 다른 사진인 데이터셋이 있으므로, 확인한 출처(same_name_is_copy)에만 적용한다
    by_name = defaultdict(list)
    for it in alive:
        if it["status"] == "keep" and infos[it["source"]].get("same_name_is_copy"):
            by_name[(it["source"], it["stem"])].append(it)
    for members in by_name.values():
        for extra in sorted(members, key=rank)[1:]:
            extra["status"], extra["reason"] = "drop", "same_name_copy"

    # 영상 프레임 솎아내기: 영상 하나에서 고르게 max_per_video 장만 남긴다
    alive = [it for it in alive if it["status"] == "keep"]
    by_video = defaultdict(list)
    for it in alive:
        if it["video"]:
            by_video[(it["source"], it["video"])].append(it)
    for frames in by_video.values():
        thin(frames, max_per_video)
    by_sequence = defaultdict(list)
    for it in alive:
        if it["sequence"] and infos[it["source"]].get("max_per_sequence"):
            by_sequence[(it["source"], it["sequence"])].append(it)
    for (source, _), frames in by_sequence.items():
        thin(frames, infos[source]["max_per_sequence"])

    # 묶음 붙이기
    alive = [it for it in alive if it["status"] == "keep"]

    def by_clusters(group: list[dict], distance: int) -> list[list[dict]]:
        parts = defaultdict(list)
        for it, cluster in zip(group, clusters(group, distance)):
            parts[cluster].append(it)
        return list(parts.values())

    def tighten(members: list[dict], distance: int) -> list[list[dict]]:
        """지나치게 큰 묶음을 더 엄격한 기준으로 다시 나눈다.

        '비슷하다'는 사슬처럼 이어지기 때문에(A~B, B~C, ...) 빈 하늘 사진처럼 단조로운 이미지는 수천 장이 한 묶음이 된다.
        그런 묶음은 기준을 2비트씩 조여 가며 쪼갠다. 정말 가까운 것끼리는 끝까지 같은 묶음에 남는다.
        """
        if len(members) <= max_scene:
            return [members]
        tighter = distance - 2
        if tighter <= max_distance:
            return [[it] for it in members]
        out = []
        for part in by_clusters(members, tighter):
            out.extend(tighten(part, tighter))
        return out

    too_big = split_up = 0
    scenes = []
    # 영상 원본은 자기 영상으로만 묶는다. 빈 하늘끼리 닮은 것을 이으면 다른 비행까지 한 묶음이 된다
    for members in by_clusters([it for it in alive if not raw_frame(it)], scene_distance):
        parts = tighten(members, scene_distance)
        if len(members) > max_scene:
            split_up += len(members)
            too_big += sum(len(part) == 1 for part in parts)
        scenes.extend(parts)
    # 장면·영상·연속 프레임 묶음을 잇는다. 영상 하나는 반드시 통째로 같은 쪽에 간다.
    # 여러 영상에 걸친 장면은 거의 같은 프레임끼리만 잇는다. 하늘 배경은 서로 다른 영상도 비슷해서,
    # 느슨한 기준으로 이으면 영상 수십 개가 한 묶음이 되어 한쪽으로 쏠린다
    position = {id(it): i for i, it in enumerate(alive)}
    uf, first = UnionFind(len(alive)), {}
    for members in scenes:
        clips = {clip_key(it) for it in members if clip_key(it)}
        for part in by_clusters(members, max_distance + 1) if len(clips) > 1 else [members]:
            for it in part[1:]:
                uf.union(position[id(part[0])], position[id(it)])
    for i, it in enumerate(alive):
        if clip_key(it):
            uf.union(first.setdefault(clip_key(it), i), i)
    linked = defaultdict(list)
    for i, it in enumerate(alive):
        linked[uf.find(i)].append(it)
    for members in linked.values():
        clips = sorted({"{}::video::{}".format(*clip_key(it)) for it in members if clip_key(it)})
        name = min(f"{it['source']}::{it['stem']}" for it in members)
        group = clips[0] if clips else name if len(members) == 1 else f"scene::{name}"
        for it in members:
            it["group"] = group
    return {"oversized_scene_images": too_big, "split_up_images": split_up,
            "largest_group": max((len(v) for v in linked.values()), default=0)}


def similar_across(a: list[int], b: list[int], distance: int) -> int:
    """a 의 해시 가운데, b 에 distance 비트 이내로 비슷한 것이 있는 개수."""
    if not a or not b:
        return 0
    chunks = distance + 1
    bounds = [round(64 * k / chunks) for k in range(chunks + 1)]
    b_unique = list(set(b))
    hit = set()
    for lo, hi in zip(bounds, bounds[1:]):
        mask = (1 << (hi - lo)) - 1
        buckets = defaultdict(list)
        for value in b_unique:
            buckets[(value >> lo) & mask].append(value)
        for value in set(a) - hit:
            for other in buckets.get((value >> lo) & mask, ()):
                if (value ^ other).bit_count() <= distance:
                    hit.add(value)
                    break
    return sum(value in hit for value in a)


def origin_leaks(items: list[dict], infos: dict) -> dict:
    """원본 이름이나 영상·연속 프레임 묶음이 학습용에도 있는 검증·시험 이미지 수. 0 이어야 한다."""
    def origins(it: dict) -> set:
        found = {clip_key(it)} if clip_key(it) else set()
        if infos[it["source"]].get("same_name_is_copy"):
            found.add((it["source"], "stem", it["stem"]))
        return found

    kept = [it for it in items if it["status"] == "keep"]
    train = set().union(*(origins(it) for it in kept if it["split"] == "train"))
    return {split: sum(bool(origins(it) & train) for it in kept if it["split"] == split) for split in ("val", "test")}


def assign_splits(items: list[dict], infos: dict, val_ratio: float, test_ratio: float) -> None:
    """묶음 단위로 학습/검증/시험을 정한다. 같은 묶음은 반드시 같은 쪽으로 간다."""
    for it in items:
        if it["status"] != "keep":
            continue
        if infos[it["source"]]["role"] == "test":
            it["split"] = "test"
            continue
        # 묶음 이름의 해시로 정하면 다시 실행해도 같은 결과가 나온다
        bucket = int(hashlib.md5(it["group"].encode("utf-8")).hexdigest(), 16) % 10000 / 10000
        it["split"] = "test" if bucket < test_ratio else "val" if bucket < test_ratio + val_ratio else "train"


# ---------------------------------------------------------------- 통계·출력

def box_stats(items: list[dict], classes: list[str]) -> dict:
    stats = {"images": 0, "background": 0, "boxes": Counter(), "images_with": Counter(),
             "sizes": Counter(), "full_frame": 0, "square": 0}
    for it in items:
        stats["images"] += 1
        stats["square"] += it["w"] == it["h"]
        if not it["boxes"]:
            stats["background"] += 1
        for cls in {b[0] for b in it["boxes"]}:
            stats["images_with"][classes[cls]] += 1
        for cls, x1, y1, x2, y2 in it["boxes"]:
            stats["boxes"][classes[cls]] += 1
            size = ((x2 - x1) * it["w"] * (y2 - y1) * it["h"]) ** 0.5
            stats["sizes"][next(name for name, lo, hi in SIZE_BUCKETS if lo <= size < hi)] += 1
            stats["full_frame"] += (x2 - x1) * (y2 - y1) > 0.8
    return stats


def write_dataset(items: list[dict], out: Path, classes: list[str]) -> None:
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    used = Counter()
    for it in items:
        if it["status"] != "keep":
            continue
        base = re.sub(r"[^0-9A-Za-z._-]+", "_", f"{it['source']}__{it['stem']}")[:150]
        used[base] += 1
        name = base if used[base] == 1 else f"{base}_{used[base]}"
        it["out_name"] = name + it["path"].suffix.lower()
        shutil.copy2(it["path"], out / "images" / it["split"] / it["out_name"])
        lines = [f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"
                 for cls, x1, y1, x2, y2 in it["boxes"]]
        (out / "labels" / it["split"] / (name + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    yaml_lines = [f"path: {out.resolve()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml_lines += [f"  {i}: {name}" for i, name in enumerate(classes)]
    (out / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")


def write_manifest(items: list[dict], out: Path, classes: list[str]) -> None:
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "original_file", "status", "reason", "split", "group", "output_file",
                         "width", "height", "boxes", "classes"])
        for it in items:
            present = sorted({classes[b[0]] for b in it.get("boxes", [])})
            writer.writerow([it["source"], it["path"].name, it["status"], it["reason"], it.get("split", ""),
                             it.get("group", ""), it.get("out_name", ""), it["w"], it["h"],
                             len(it.get("boxes", [])), " ".join(present)])


def write_review_sheets(items: list[dict], out: Path, classes: list[str], per_sheet: int, seed: int) -> list[str]:
    """출처·클래스별로 무작위 표본에 박스를 그려 한 장으로 모은다. 사람이 라벨을 눈으로 확인하는 용도."""
    review = out / "review"
    review.mkdir(parents=True, exist_ok=True)
    colors = [(60, 200, 60), (0, 150, 255), (230, 80, 200), (200, 200, 0)]
    rng = random.Random(seed)
    written = []
    by_key = defaultdict(list)
    for it in items:
        if it["status"] == "keep":
            for cls in {b[0] for b in it["boxes"]}:
                by_key[(it["source"], classes[cls])].append(it)
    cell_w, cell_h, cols = 240, 180, 8
    for (source, cls_name), members in sorted(by_key.items()):
        sample = rng.sample(members, min(per_sheet, len(members)))
        rows = (len(sample) + cols - 1) // cols
        sheet = np.full((rows * cell_h, cols * cell_w, 3), 30, np.uint8)
        for i, it in enumerate(sample):
            image = cv2.imread(str(it["path"]))
            if image is None:
                continue
            cell = cv2.resize(image, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
            for cls, x1, y1, x2, y2 in it["boxes"]:  # 줄인 뒤에 그려야 선이 또렷하다
                cv2.rectangle(cell, (int(x1 * cell_w), int(y1 * cell_h)), (int(x2 * cell_w), int(y2 * cell_h)),
                              colors[cls % len(colors)], 2)
            r, c = divmod(i, cols)
            sheet[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w] = cell
        name = f"{re.sub(r'[^0-9A-Za-z._-]+', '_', source)}__{cls_name}.jpg"
        cv2.imwrite(str(review / name), sheet)
        written.append(name)
    return written


def write_report(out: Path, config: dict, infos: dict, items: list[dict], scan_issues: dict,
                 mapping: dict, args, tiny_removed: int, sheets: list[str], leak: dict,
                 dedup_info: dict) -> list[str]:
    classes = config["classes"]
    kept = [it for it in items if it["status"] == "keep"]
    lines = ["# 데이터 정제 리포트", "",
             f"- 결과 폴더: `{out}`",
             f"- 분류 체계: {config.get('scheme', '3class')} / 목표 클래스: {', '.join(classes)}",
             f"- 설정: 비슷한 이미지 기준 {args.near_dup}비트, 영상당 최대 {args.max_per_video}장, "
             f"최소 박스 {args.min_box}px, 검증 {args.val:.0%} / 시험 {args.test:.0%}", ""]

    lines += ["## 1. 출처", "", "| 데이터셋 | 역할 | 버전 | 라이선스(설정) | zip 안 표기 | 주소 |", "|---|---|---|---|---|---|"]
    for key, info in infos.items():
        role = "외부 시험용" if info["role"] == "test" else "학습용"
        mark = "" if info["known"] else " (설정에 없는 데이터셋)"
        if info["known"] and info["matched_by"] != "프로젝트 이름":
            mark = f" ({info['matched_by']}(으)로 알아봄, zip 안 이름: {info['project_in_zip']})"
        lines.append(f"| {info['title']}{mark} | {role} | {info['version'] or '-'} | {info['license']} | "
                     f"{info['license_in_zip'] or '-'} | {info['url']} |")
    lines += ["", "라이선스는 게시자가 고른 표기다. 원본 이미지의 권리까지 보증하지는 않으므로, "
              "외부 배포나 상용 목적이면 따로 확인한다.", ""]

    lines += ["## 2. 클래스 대응", "", "| 데이터셋 | 원본 클래스 | 목표 클래스 | 근거 |", "|---|---|---|---|"]
    for key, table in mapping.items():
        for name, (target, why) in table.items():
            lines.append(f"| {key} | {name} | {target or '**버림**'} | {why} |")
    lines.append("")

    lines += ["## 3. 단계별 장수", "",
              "| 데이터셋 | 받은 장수 | 형식 문제 | 클래스 문제 | 완전 중복 | 비슷한 이미지 | 뒤집기·회전 사본 | 이름 같은 사본 | 영상 솎아냄 | "
              "작은 박스뿐 | 스톡 사진 | 라벨 없는 항공기 | 눈으로 보고 제외 | 남은 장수 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    warnings = []
    for key, info in infos.items():
        mine = [it for it in items if it["source"] == key]
        reasons = Counter(it["reason"] for it in mine if it["status"] == "drop")
        fmt = reasons["label_file_missing"] + scan_issues[key]["unreadable_image"]
        cls_drop = reasons["only_unmapped_classes"] + reasons["contains_unmapped_class"]
        remain = sum(it["status"] == "keep" for it in mine)
        total = len(mine) + scan_issues[key]["unreadable_image"]
        lines.append(f"| {info['title']} | {total} | {fmt} | {cls_drop} | {reasons['exact_duplicate']} | "
                     f"{reasons['near_duplicate']} | {reasons['flipped_duplicate']} | {reasons['same_name_copy']} | "
                     f"{reasons['video_frame_thinned']} | {reasons['only_tiny_boxes']} | {reasons['stock_watermark']} | "
                     f"{reasons['unlabeled_aircraft']} | {reasons['manual_exclude']} | "
                     f"**{remain}** |")
        if total and remain / total < 0.5 and reasons:
            top, n = reasons.most_common(1)[0]
            warnings.append(f"{info['title']}: 받은 것의 절반 이상이 걸러졌다 ({total} -> {remain}). "
                            f"가장 큰 이유: {REASON_KO.get(top, top)} {n}장.")
    lines += ["", f"작은 박스(짧은 변 {args.min_box}px 미만) {tiny_removed}개를 지웠다.", ""]

    lines += ["## 4. 형식 점검에서 나온 것", ""]
    any_issue = False
    for key, info in infos.items():
        found = {k: v for k, v in scan_issues[key].items() if v}
        if found:
            any_issue = True
            lines.append(f"- {info['title']}: " + ", ".join(f"{k} {v}" for k, v in sorted(found.items())))
    lines += ([] if any_issue else ["- 문제 없음"]) + [""]

    lines += ["## 5. 정제 후 구성", "", "| 분할 | 이미지 | 배경(물체 없음) | " +
              " | ".join(f"{c} 이미지 / 박스" for c in classes) + " |", "|---|---|---|" + "---|" * len(classes)]
    for split in ("train", "val", "test"):
        s = box_stats([it for it in kept if it["split"] == split], classes)
        cells = " | ".join(f"{s['images_with'][c]} / {s['boxes'][c]}" for c in classes)
        lines.append(f"| {split} | {s['images']} | {s['background']} | {cells} |")
    lines.append("")
    for split, label in (("val", "검증용"), ("test", "시험용")):
        s_split = box_stats([it for it in kept if it["split"] == split], classes)
        for c in classes:
            if s_split["images"] and s_split["images_with"][c] < 30:
                warnings.append(f"{label} {c} 이미지가 {s_split['images_with'][c]}장뿐이다. 이 클래스의 점수는 믿기 어렵다.")
    train_stats = box_stats([it for it in kept if it["split"] == "train"], classes)
    for c in classes:
        n = train_stats["images_with"][c]
        if n < 1000:
            warnings.append(f"학습용 {c} 이미지가 {n}장이다. 권장치(클래스당 1,500장)에 못 미친다.")
    counts = [train_stats["images_with"][c] for c in classes if train_stats["images_with"][c]]
    if len(counts) > 1 and max(counts) > 3 * min(counts):
        warnings.append("학습용 클래스 장수가 3배 넘게 차이 난다. 많은 쪽을 덜거나 적은 쪽을 보강한다.")
    if train_stats["images"] and train_stats["background"] / train_stats["images"] < 0.01:
        warnings.append("배경 이미지(물체 없는 하늘, 새 등)가 거의 없다. 오탐을 줄이려면 5~10% 넣는다.")

    lines += ["## 6. 출처별 라벨 특성", "",
              "| 데이터셋 | 이미지 | 박스 크기: 작음 / 중간 / 큼 | 화면을 덮는 박스 | 정사각형 이미지 |", "|---|---|---|---|---|"]
    for key, info in infos.items():
        s = box_stats([it for it in kept if it["source"] == key], classes)
        n_boxes = sum(s["boxes"].values()) or 1
        sizes = " / ".join(f"{s['sizes'][name] / n_boxes:.0%}" for name, _, _ in SIZE_BUCKETS)
        lines.append(f"| {info['title']} | {s['images']} | {sizes} | {s['full_frame'] / n_boxes:.0%} | "
                     f"{s['square'] / max(1, s['images']):.0%} |")
        if s["full_frame"] / n_boxes > 0.3:
            warnings.append(f"{info['title']}: 박스의 {s['full_frame'] / n_boxes:.0%} 가 화면의 80% 이상을 덮는다. "
                            "분류용 사진에 가깝고, 멀리 작게 보이는 기체 탐지에는 도움이 적다.")
        if s["images"] and s["square"] / s["images"] > 0.9:
            warnings.append(f"{info['title']}: 거의 모든 이미지가 정사각형이다. 원본을 늘려서 저장한 배포본이면 기체 비율이 왜곡돼 있다.")
        if s["sizes"][SIZE_BUCKETS[0][0]] / n_boxes < 0.05:
            warnings.append(f"{info['title']}: 작게 찍힌 박스가 5% 미만이다. 먼 거리 탐지 학습에는 부족하다.")
    lines.append("")

    videos = Counter(it["group"] for it in kept if it.get("video"))
    if videos:
        lines += ["## 7. 영상에서 나온 이미지", "",
                  f"영상 {len(videos)}개에서 {sum(videos.values())}장이 남았다. 장수가 많은 영상:", ""]
        lines += [f"- {name.split('::video::')[-1]} ({name.split('::')[0]}): {n}장" for name, n in videos.most_common(8)]
        lines.append("")

    lines += ["## 8. 학습용과 시험용이 섞이지 않았는지", "",
              f"- 학습 이미지와 **거의 같은**(지각 해시 {dedup_info['tight']}비트 이내) 이미지: "
              f"검증 {leak['val']}장, 시험 {leak['test']}장. **0에 가까워야 한다.**",
              f"- 학습 이미지와 **비슷한**({args.scene}비트 이내) 이미지: "
              f"검증 {dedup_info['loose']['val']}장, 시험 {dedup_info['loose']['test']}장. 참고용이다.",
              f"- 원본 이름이나 영상·연속 프레임 묶음이 학습용에도 있는 이미지: "
              f"검증 {dedup_info['origin']['val']}장, 시험 {dedup_info['origin']['test']}장. **0이어야 한다.**",
              f"- 가장 큰 묶음: {dedup_info['largest_group']}장", "",
              f"비슷한 이미지는 한 묶음으로 같은 쪽에 넣는다. 다만 '비슷하다'는 사슬처럼 이어져서, 빈 하늘에 작은 기체가 찍힌 사진처럼 "
              f"단조로운 이미지는 서로 다른 장면인데도 한 묶음이 된다. {args.max_scene}장을 넘는 묶음은 기준을 조여 가며 쪼갰다 "
              f"(쪼갠 묶음의 이미지 {dedup_info['split_up_images']}장, 그중 끝까지 짝이 없어 낱장이 된 것 "
              f"{dedup_info['oversized_scene_images']}장). 두 번째 숫자는 그렇게 갈라진 것들이라 0이 되지 않는다.", ""]
    if leak["val"] + leak["test"] > 0.02 * max(1, len(kept)):
        warnings.append(f"시험·검증 이미지 {leak['val'] + leak['test']}장이 학습 이미지와 거의 같다. 점수가 부풀려질 수 있다.")

    lines += ["## 확인할 것", ""]
    lines += [f"- {w}" for w in warnings] or ["- 자동 점검에서 걸린 항목 없음"]
    lines += ["", "## 사람이 눈으로 볼 것", "",
              "`review/` 폴더에 출처·클래스별 표본 이미지가 있다. 박스가 기체에 맞게 쳐져 있는지, 클래스가 맞는지, "
              "그림·장난감·합성 이미지가 섞여 있지 않은지 확인한다.", ""]
    lines += [f"- review/{name}" for name in sheets]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return warnings


# ---------------------------------------------------------------- 실행

def run(args) -> dict:
    config = apply_scheme(json.loads(Path(args.config).read_text(encoding="utf-8")), getattr(args, "scheme", None))
    classes = config["classes"]
    out = Path(args.out or REPO / "datasets" / ("aircraft_v1" if config.get("scheme", "3class") == "3class"
                                                else f"aircraft_{config['scheme']}"))
    raw = Path(args.raw)

    print("1/6 데이터셋 읽는 중")
    roots = extract_sources([Path(p) for p in args.zips], raw)
    if not roots:
        raise SystemExit(f"zip 파일이나 풀린 데이터셋을 찾지 못했습니다: {' '.join(args.zips)}")
    infos, items, scan_issues, unknown = {}, [], {}, []
    for root in roots:
        info, found, issues = scan_source(root, config, getattr(args, "assign", None))
        if info["key"] in infos:
            raise SystemExit(f"같은 데이터셋이 두 번 들어 있습니다: {info['key']} ({root})\n"
                             "같은 데이터의 zip 이 두 개면 하나를 폴더에서 빼세요. 서로 다른 데이터인데 이렇게 나오면 "
                             "--assign <zip 이름>=<출처> 로 직접 지정하세요.")
        infos[info["key"]], scan_issues[info["key"]] = info, issues
        items += found
        if info["known"]:
            how = "" if info["matched_by"] == "프로젝트 이름" else f" [{info['matched_by']}(으)로 알아봄: {info['project_in_zip']}]"
            print(f"  {info['title']}: {len(found)}장, 클래스 {info['names']}{how}")
        else:
            unknown.append((root.name, info))
            print(f"  [알 수 없는 데이터셋] {root.name}: {len(found)}장, 클래스 {info['names']}")
    if unknown:
        print("\n  [주의] 위 데이터셋은 설정(data/sources.json)의 어느 출처인지 알아보지 못했습니다.\n"
              "  이대로 진행하면 일반 규칙으로만 클래스를 바꾸고 전부 학습용으로 넣습니다.\n"
              "  어느 것인지 알려주려면 다시 실행하면서 다음처럼 지정하세요:")
        for folder, _ in unknown:
            print(f"    --assign {folder}=<{' | '.join(config['sources'])}>")
        print()

    print("2/6 클래스 통일")
    mapping = apply_class_mapping(items, infos, config)
    tiny_removed = drop_tiny_boxes(items, args.min_box)
    if not getattr(args, "keep_stock", False):
        drop_stock_images(items, infos)
    drop_unlabeled_aircraft(items, infos)

    print("3/6 중복 제거")
    orientation = not getattr(args, "keep_flips", False)
    dedup_info = deduplicate(items, infos, args.near_dup, args.max_per_video, args.scene, args.max_scene,
                             orientation=orientation)

    excluded = load_exclusions(Path(getattr(args, "exclude", None) or EXCLUDE))
    # 새나 유인 항공기가 라벨 없이 찍힌 사진은 그것이 목표 클래스인 체계에서만 문제가 된다
    excluded |= load_exclusions(EXCLUDE.with_name(f"exclude_{config.get('scheme')}.csv"))
    excluded = {key for key in excluded if key[0] in infos}
    stale = drop_excluded(items, excluded)
    if stale:
        print(f"  [주의] 제외 목록 {len(excluded)}장 중 {stale}장은 남은 이미지에 없습니다 (이미 다른 이유로 빠졌거나 다른 사본이 남음)")

    print("4/6 분할")
    assign_splits(items, infos, args.val, args.test)
    kept_now = [it for it in items if it["status"] == "keep"]
    train = [it for it in kept_now if it["split"] == "train"]
    train_hashes = [it["dhash"] for it in train]
    raw_train = np.array([bool(infos[it["source"]].get("raw_frames")) for it in train])

    def count_similar(distance: int) -> dict:
        found = {}
        for split in ("val", "test"):
            mine = [it for it in kept_now if it["split"] == split]
            if orientation and mine and train_hashes:
                every = np.array([[it["dhash"], *it["dhash_var"]] for it in mine], dtype=np.uint64)
                rows, cols = orientation_matches(every.reshape(-1), np.array(train_hashes, dtype=np.uint64), distance)
                rows //= every.shape[1]
                # 영상 원본이 낀 쌍은 배경이 닮아도 기체 자리가 다르면 같은 사진이 아니다 (중복 제거와 같은 기준)
                raw_mine = np.array([bool(infos[it["source"]].get("raw_frames")) for it in mine])
                check = raw_mine[rows] | raw_train[cols]
                hit = set(rows[~check].tolist())
                for r, c in zip(rows[check].tolist(), cols[check].tolist()):
                    if r not in hit and same_place(mine[r], train[c]):
                        hit.add(r)
                found[split] = len(hit)
            else:
                found[split] = similar_across([it["dhash"] for it in mine], train_hashes, distance)
        return found

    # 큰 묶음을 쪼갤 때 마지막까지 지키는 기준(tight)과, 처음에 묶는 기준(args.scene) 두 가지로 센다
    tight = min(args.scene, args.near_dup + 1 + (args.scene - args.near_dup - 1) % 2)
    leak = count_similar(tight)
    dedup_info["tight"], dedup_info["loose"] = tight, count_similar(args.scene)
    dedup_info["origin"] = origin_leaks(items, infos)

    print("5/6 결과 쓰는 중")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    write_dataset(items, out, classes)
    write_manifest(items, out, classes)

    print("6/6 리포트와 검토용 이미지")
    sheets = write_review_sheets(items, out, classes, args.review_samples, args.seed)
    warnings = write_report(out, config, infos, items, scan_issues, mapping, args, tiny_removed, sheets,
                            leak, dedup_info)

    kept = [it for it in items if it["status"] == "keep"]
    summary = {"received": len(items), "kept": len(kept),
               "splits": dict(Counter(it["split"] for it in kept)),
               "dropped": dict(Counter(it["reason"] for it in items if it["status"] == "drop")),
               "similar_to_train": leak, "loosely_similar_to_train": dedup_info["loose"],
               "same_origin_in_train": dedup_info["origin"], "largest_group": dedup_info["largest_group"],
               "split_up_images": dedup_info["split_up_images"],
               "warnings": warnings}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n받은 이미지 {len(items)}장 -> 남은 이미지 {len(kept)}장  {summary['splits']}")
    for reason, n in sorted(summary["dropped"].items(), key=lambda kv: -kv[1]):
        print(f"  제외 {n:>6}장: {REASON_KO.get(reason, reason)}")
    if warnings:
        print("\n확인할 것:")
        for w in warnings:
            print(f"  - {w}")
    print(f"\n리포트: {out / 'report.md'}\n검토용 이미지: {out / 'review'}/")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips", required=True, nargs="+", help="내려받은 zip 들이 있는 폴더 (여러 개 가능)")
    ap.add_argument("--out", help="정제된 데이터셋을 쓸 폴더 (기본: datasets/aircraft_v1, 2종이면 datasets/aircraft_2class)")
    ap.add_argument("--scheme", default="3class",
                    help="분류 체계. 3class=고정익/멀티콥터/VTOL, 2class=고정익형(VTOL 포함)/멀티콥터, "
                         "4class=고정익형/멀티콥터/새/유인 항공기")
    ap.add_argument("--keep-flips", action="store_true",
                    help="뒤집거나 90도 돌린 사본을 중복으로 보지 않는다 (기본은 중복으로 보고 하나만 남김)")
    ap.add_argument("--exclude", default=str(EXCLUDE), help="사람이 확인해서 빼기로 한 이미지 목록 (csv)")
    ap.add_argument("--keep-stock", action="store_true",
                    help="스톡 사진 워터마크가 있는 이미지를 빼지 않는다 (빼기 전후를 비교할 때)")
    ap.add_argument("--raw", default=str(REPO / "datasets" / "raw"), help="zip 을 풀어 둘 폴더")
    ap.add_argument("--config", default=str(CONFIG), help="출처·클래스 규칙 파일")
    ap.add_argument("--near-dup", type=int, default=5, help="지각 해시가 이 비트 수 이하로 다르면 같은 이미지로 본다 (0~10)")
    ap.add_argument("--max-per-video", type=int, default=30, help="영상 하나에서 남길 최대 프레임 수 (0=제한 없음)")
    ap.add_argument("--scene", type=int, default=10,
                    help="이 비트 수 이내로 비슷한 이미지는 같은 장면으로 묶어 학습/시험 한쪽에만 넣는다")
    ap.add_argument("--max-scene", type=int, default=200, help="장면 묶음이 이보다 크면 풀어서 따로 나눈다")
    ap.add_argument("--min-box", type=float, default=6.0, help="짧은 변이 이보다 작은 박스는 지운다 (픽셀)")
    ap.add_argument("--val", type=float, default=0.15, help="검증용 비율")
    ap.add_argument("--test", type=float, default=0.15, help="시험용 비율")
    ap.add_argument("--review-samples", type=int, default=48, help="검토용 이미지 한 장에 넣을 표본 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--assign", action="append", default=[], metavar="ZIP이름=출처",
                    help="알아보지 못한 데이터셋이 어느 출처인지 직접 지정 (여러 번 쓸 수 있음). "
                         "예: --assign drone-dataset-2.v1i.yolov8=drone-tbxzo")
    args = ap.parse_args()
    pairs = {}
    for text in args.assign:
        if "=" not in text:
            raise SystemExit(f"--assign 은 'zip이름=출처' 형식입니다: {text}")
        name, key = text.split("=", 1)
        pairs[name.strip().removesuffix(".zip")] = key.strip()
    args.assign = pairs
    if not 0 <= args.near_dup <= 10:
        raise SystemExit("--near-dup 은 0~10 사이로 지정하세요.")
    run(args)


if __name__ == "__main__":
    main()
