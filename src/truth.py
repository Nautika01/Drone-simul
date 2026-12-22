"""탐지 결과를 정답(시뮬레이터가 알려주는 물체 위치)과 비교해 채점한다.

프레임마다 탐지 박스와 정답 박스를 짝지어 세 가지로 나눈다.
  tp (정탐) : 정답 물체를 같은 종류로 탐지함
  fn (미탐) : 정답 물체가 화면에 보이는데 탐지하지 못함
  fp (오탐) : 탐지했는데 대응하는 정답이 없음
               duplicate   이미 짝지어진 물체를 한 번 더 탐지
               wrong_class 물체는 맞는데 종류가 틀림 (예: 차량을 사람으로)
               background  아무것도 없는 곳을 탐지

너무 작게 보이는 물체(min_size 픽셀 미만)는 못 잡아도 미탐으로 세지 않는다(small).

이 파일은 영상/모델 라이브러리에 의존하지 않아서 단독으로 테스트할 수 있다.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
# run_sim.sh 가 시뮬레이션에 실제로 쓴 물체 배치를 active.json 으로 복사해 둔다
ACTIVE = _CONFIG_DIR / "active.json"
CONFIG = ACTIVE if ACTIVE.is_file() else _CONFIG_DIR / "objects.json"


def load_objects(path: str | Path = CONFIG) -> tuple[dict[int, dict], dict[str, str]]:
    """(라벨 -> 물체 정보, 탐지 클래스 -> 그룹) 을 돌려준다."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    by_label = {int(o["label"]): {"name": o["name"], "group": o["group"]}
                for o in config["objects"] if o.get("label") and o.get("group")}
    class_group = {cls: group for group, classes in config["groups"].items() for cls in classes}
    return by_label, class_group


def group_names(path: str | Path = CONFIG) -> list[str]:
    """정답 그룹 이름 목록 (학습 데이터의 클래스 순서로 쓴다)."""
    return list(json.loads(Path(path).read_text(encoding="utf-8"))["groups"])


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_frame(gt: list[dict], dets: list[dict], by_label: dict, class_group: dict,
                iou_min: float = 0.3, min_size: int = 12) -> dict:
    """한 프레임 채점.

    gt   : [{"label": int, "box": [x1, y1, x2, y2]}]
    dets : [{"class": str, "conf": float, "box": [...], "track_id": int|None}]
    결과의 tp/fp 항목에 있는 "det" 는 dets 안에서의 순번이다.
    """
    truths = []
    for g in gt:
        info = by_label.get(int(g["label"]))
        if info:
            truths.append({"label": int(g["label"]), "name": info["name"], "group": info["group"],
                           "box": [int(v) for v in g["box"]]})

    pairs = []
    for gi, t in enumerate(truths):
        for di, d in enumerate(dets):
            if class_group.get(d["class"]) != t["group"]:
                continue
            value = iou(t["box"], d["box"])
            if value >= iou_min:
                pairs.append((value, gi, di))
    pairs.sort(reverse=True)

    gt_used, det_used, tp = {}, {}, []
    for value, gi, di in pairs:
        if gi in gt_used or di in det_used:
            continue
        gt_used[gi], det_used[di] = di, gi
        t, d = truths[gi], dets[di]
        tp.append({"name": t["name"], "label": t["label"], "class": d["class"], "conf": d["conf"],
                   "iou": round(value, 3), "track_id": d.get("track_id"), "box": d["box"],
                   "gt_box": t["box"], "det": di})

    fn, small = [], []
    for gi, t in enumerate(truths):
        if gi in gt_used:
            continue
        w, h = t["box"][2] - t["box"][0], t["box"][3] - t["box"][1]
        (small if min(w, h) < min_size else fn).append(
            {"name": t["name"], "label": t["label"], "box": t["box"]})

    fp = []
    for di, d in enumerate(dets):
        if di in det_used:
            continue
        kind, over = "background", None
        best = max(((iou(t["box"], d["box"]), t) for t in truths), key=lambda p: p[0], default=(0.0, None))
        if best[0] >= iou_min:
            over = best[1]["name"]
            kind = "duplicate" if class_group.get(d["class"]) == best[1]["group"] else "wrong_class"
        fp.append({"class": d["class"], "conf": d["conf"], "kind": kind, "overlaps": over,
                   "track_id": d.get("track_id"), "box": d["box"], "det": di})

    return {"tp": tp, "fn": fn, "fp": fp, "small": small}


class TruthStats:
    """채점 결과를 누적해 요약한다."""

    def __init__(self, by_label: dict):
        self.names = [o["name"] for _, o in sorted(by_label.items())]
        self.frames = 0
        self.visible = Counter()    # 물체별: 화면에 보인 프레임 (너무 작은 경우 제외)
        self.detected = Counter()   # 물체별: 그중 탐지된 프레임
        self.conf_sum = Counter()
        self.small = Counter()
        self.fp_kind = Counter()
        self.fp_class = Counter()

    def add(self, result: dict) -> None:
        self.frames += 1
        for t in result["tp"]:
            self.visible[t["name"]] += 1
            self.detected[t["name"]] += 1
            self.conf_sum[t["name"]] += t["conf"]
        for t in result["fn"]:
            self.visible[t["name"]] += 1
        for t in result["small"]:
            self.small[t["name"]] += 1
        for d in result["fp"]:
            self.fp_kind[d["kind"]] += 1
            self.fp_class[d["class"]] += 1

    def summary(self) -> str:
        lines = [f"정답 비교 (채점한 프레임 {self.frames}개)",
                 f"  {'물체':<16}{'보인 프레임':>10}{'탐지됨':>8}{'탐지율':>8}{'평균 신뢰도':>10}"]
        for name in self.names:
            vis, det = self.visible[name], self.detected[name]
            if vis == 0:
                note = "작게만 보임" if self.small[name] else "화면에 안 보임"
                lines.append(f"  {name:<16}{0:>13}{'-':>10}{'-':>10}{'-':>12}   ({note})")
                continue
            mean = f"{self.conf_sum[name] / det:.2f}" if det else "-"
            lines.append(f"  {name:<16}{vis:>13}{det:>10}{det / vis:>9.0%}{mean:>12}")
        total_fp = sum(self.fp_kind.values())
        lines.append(f"  오탐 {total_fp}건 (중복 {self.fp_kind['duplicate']}, "
                     f"종류 틀림 {self.fp_kind['wrong_class']}, 배경 {self.fp_kind['background']})")
        if self.fp_class:
            lines.append("    오탐 클래스: " + ", ".join(f"{c} {n}" for c, n in self.fp_class.most_common()))
        return "\n".join(lines)
