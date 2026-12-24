#!/usr/bin/env python3
"""환경 변화 감지: 탐지 결과가 '평소 모습'에서 벗어나면 담당자에게 알린다.

모델은 학습 때 보지 못한 환경(다른 배치, 다른 배경, 다른 거리)에서 조용히 성능이 떨어진다.
실제 운용에서는 정답이 없어서 인식률을 잴 수 없으므로, 정답 없이도 볼 수 있는 신호만으로 판단한다.

  기준(baseline) : 모델이 잘 동작한다고 확인한 실행에서 뽑은 '평소 모습'
  구간(window)   : 시뮬 시간 10초 단위. 구간마다 아래 신호를 계산해 기준과 비교한다

신호 (모두 탐지 결과만으로 계산한다):
  weak_share      신뢰도가 확정 기준에 못 미치는 탐지의 비율
  conf_shift      신뢰도 분포가 기준과 얼마나 다른가 (0=같음, 1=완전히 다름)
  flicker         추적 중인 물체가 잡혔다 놓쳤다 하는 정도
  new_track_rate  같은 물체에 추적 번호가 새로 붙는 정도 (추적이 끊긴다는 뜻)
  class_flip      한 물체의 종류가 프레임마다 바뀌는 비율
  small_share     화면에 작게(32픽셀 미만) 보이는 물체의 비율
  det_drop        탐지 수가 평소의 가장 한산한 때보다도 크게 줄었는가 (초당 탐지 수)

det_drop 만은 '줄어드는 쪽'을 본다. 모델이 거의 아무것도 못 잡는 상황에서는 다른 신호를 계산할 탐지 자체가 없어서,
이 신호가 없으면 가장 심한 실패를 '판단 보류'로 넘기게 된다. 다만 화면에 물체가 정말 없어서 줄어든 것과는 구분하지 못한다.

판정:
  normal  : 기준을 넘은 신호 없음
  caution : 신호 1개가 기준을 넘음 (주의)
  warning : 신호 2개 이상이 넘었거나, 두 구간 연속으로 넘음 (경고)
  unknown : 탐지가 너무 적어 판단하지 않음 (기준에서도 그만큼 한산한 때가 있었던 경우)

한계: 한 번도 탐지되지 않은 물체는 아무 신호도 남기지 않으므로 이 방법으로는 알 수 없다.
     '잡혔다 놓쳤다 하는' 식의 성능 저하만 드러난다.

사용 예:
  python3 src/drift.py baseline runs/20261222_141500           # 기준 만들기 (여러 실행을 함께 줘도 된다)
  python3 src/drift.py check runs/20261222_145153              # 그 실행에서 경고가 어떻게 떴는지 + 정답과 비교
  python3 src/drift.py check                                   # 가장 최근 실행

이 파일은 영상/모델 라이브러리에 의존하지 않아서 단독으로 테스트할 수 있다.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASELINE_DIR = REPO / "baselines"

CONF_LO, CONF_STEP, CONF_BINS = 0.25, 0.05, 15
SMALL_PX = 32
STARTUP_GRACE = 2.0   # 실행 직후 이 시간(초) 동안 처음 보인 추적 번호는 '끊김'으로 세지 않는다

# 이름: (화면에 보일 설명, 기준에 더할 여유, 표시 형식)
SIGNALS = {
    "weak_share": ("신뢰도 낮은 탐지 비율", 0.10, "pct"),
    "conf_shift": ("신뢰도 분포 변화", 0.03, "num"),
    "flicker": ("추적 깜빡임", 0.08, "pct"),
    "new_track_rate": ("추적 끊김", 0.03, "pct"),
    "class_flip": ("종류가 바뀌는 물체 비율", 0.10, "pct"),
    "small_share": ("작게 보이는 물체 비율", 0.15, "pct"),
}
DROP_FACTOR = 0.5     # 초당 탐지 수가 '기준에서 가장 한산했던 수준(하위 5%)'의 이 비율 아래면 급감으로 본다
MIN_RATE_SPAN = 3.0   # 이보다 짧은 구간은 초당 탐지 수를 따지지 않는다 (마지막 자투리 구간)
LEVEL_KO = {"normal": "정상", "caution": "주의", "warning": "경고", "unknown": "판단 보류"}


def baseline_name(model: str) -> str:
    """모델 경로에서 기준 파일 이름을 정한다. models/sim/weights/best.pt -> sim, yolov8n.pt -> yolov8n"""
    p = Path(str(model))
    return p.parent.parent.name if p.parent.name == "weights" and p.parent.parent.name else p.stem


def baseline_path(name_or_path: str) -> Path:
    p = Path(name_or_path)
    return p if p.suffix == ".json" else BASELINE_DIR / f"{name_or_path}.json"


def _conf_bin(conf: float) -> int:
    return min(CONF_BINS - 1, max(0, int((conf - CONF_LO) / CONF_STEP + 1e-9)))


def _normalize(hist: list[float]) -> list[float]:
    total = sum(hist)
    return [h / total for h in hist] if total else [1.0 / len(hist)] * len(hist)


def js_divergence(p: list[float], q: list[float]) -> float:
    """두 분포의 차이 (0=같음, 1=겹치는 곳이 없음)."""
    from math import log2
    p, q = _normalize(p), _normalize(q)
    out = 0.0
    for a, b in zip(p, q):
        m = (a + b) / 2
        if a > 0:
            out += 0.5 * a * log2(a / m)
        if b > 0:
            out += 0.5 * b * log2(b / m)
    return max(0.0, min(1.0, out))


def quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


class Windower:
    """프레임별 탐지를 시간 구간으로 나누고, 구간이 끝날 때마다 통계를 돌려준다."""

    def __init__(self, window: float = 10.0, conf_high: float = 0.60, min_detections: int = 15):
        self.window, self.conf_high, self.min_detections = window, conf_high, min_detections
        self._seen: set[int] = set()      # 이번 실행에서 한 번이라도 본 추적 번호
        self._last_mark: dict[int, tuple] = {}   # 추적 번호별 마지막으로 보인 (시각, 프레임 순번). 구간을 넘어 이어진다
        self._run_start: float | None = None
        self._gaps: list[float] = []      # 프레임 간격 추정용
        self._last_t: float | None = None
        self._start: float | None = None
        self._reset_window()

    def _reset_window(self) -> None:
        self._hist = [0] * CONF_BINS
        self._det = self._weak = self._small = self._births = self._frames = 0
        self._tracks: dict[int, dict] = {}

    def add(self, sim_t: float, detections: list[dict], n: int | None = None) -> list[dict]:
        """한 프레임을 반영한다. 이번에 닫힌 구간이 있으면 돌려준다.

        n 은 '처리한 프레임 순번'이다. 있으면 깜빡임을 정확히 세고, 없으면 시간 간격으로 추정한다.
        """
        closed: list[dict] = []
        if self._last_t is not None and sim_t < self._last_t - 1.0:  # 시뮬 재시작
            closed.extend(self.flush())
            self._seen.clear()
            self._last_mark.clear()
            self._gaps.clear()
            self._start = self._run_start = None
        if self._run_start is None:
            self._run_start = sim_t
        if self._start is None:
            self._start = sim_t
        while sim_t >= self._start + self.window:
            closed.append(self._close())
            self._start += self.window
        if self._last_t is not None and 0 < sim_t - self._last_t < 5.0:
            self._gaps.append(sim_t - self._last_t)
            if len(self._gaps) > 400:
                del self._gaps[:200]
        self._last_t = sim_t

        if detections:
            self._frames += 1
        for d in detections:
            conf = float(d["conf"])
            self._det += 1
            self._hist[_conf_bin(conf)] += 1
            if conf < self.conf_high:
                self._weak += 1
            x1, y1, x2, y2 = d["box"]
            if (max(0, x2 - x1) * max(0, y2 - y1)) ** 0.5 < SMALL_PX:
                self._small += 1
            tid = d.get("track_id")
            if tid is None:
                continue
            if tid not in self._seen:
                self._seen.add(tid)
                # 실행 직후에는 화면에 있던 물체 전부에 번호가 새로 붙는다. 그건 추적이 끊긴 것이 아니므로 세지 않는다
                if sim_t - self._run_start >= STARTUP_GRACE:
                    self._births += 1
            if tid not in self._tracks:
                # 앞 구간에서 마지막으로 보인 때를 기억해 둔다 (구간 경계를 걸친 깜빡임도 세기 위해)
                self._tracks[tid] = {"marks": [], "classes": Counter(), "before": self._last_mark.get(tid)}
            tr = self._tracks[tid]
            tr["marks"].append((sim_t, n))
            self._last_mark[tid] = (sim_t, n)
            tr["classes"][d["class"]] += 1
        return closed

    def flush(self) -> list[dict]:
        """진행 중이던 구간을 닫는다 (종료 시 호출)."""
        if self._start is None:
            return []
        out = [self._close(end=self._last_t)] if self._det else []
        self._start = None
        return out

    def _period(self) -> float | None:
        return quantile(self._gaps, 0.5) if len(self._gaps) >= 5 else None

    def _close(self, end: float | None = None) -> dict:
        period = self._period()
        holes = shown = flips = eligible = 0
        for tr in self._tracks.values():
            marks = tr["marks"]
            shown += len(marks)
            chain = ([tr["before"]] if tr.get("before") else []) + marks
            for (t_a, n_a), (t_b, n_b) in zip(chain, chain[1:]):
                if n_a is not None and n_b is not None:
                    holes += max(0, n_b - n_a - 1)
                elif period:
                    holes += max(0, round((t_b - t_a) / period) - 1)
            if len(marks) >= 3:
                eligible += 1
                flips += len(tr["classes"]) > 1
        t1 = end if end is not None else self._start + self.window
        span = t1 - self._start
        rec = {"t0": round(self._start, 3), "t1": round(t1, 3),
               "frames": self._frames, "detections": self._det, "tracks": len(self._tracks),
               "rate": round(self._det / span, 4) if span >= MIN_RATE_SPAN else None,   # 초당 탐지 수
               "conf_hist": list(self._hist)}
        if self._det >= self.min_detections:
            rec["signals"] = {
                "weak_share": self._weak / self._det,
                "flicker": holes / (holes + shown) if holes + shown else 0.0,
                "new_track_rate": self._births / self._det,
                "class_flip": flips / eligible if eligible else 0.0,
                "small_share": self._small / self._det,
            }
        else:
            rec["signals"] = None
        self._reset_window()
        return rec


def build_profile(windows: list[dict], name: str, runs: list[str], window: float, conf_high: float,
                  recall: float | None = None) -> dict:
    """구간 통계 목록에서 기준을 만든다."""
    usable = [w for w in windows if w["signals"] is not None]
    if len(usable) < 5:
        raise SystemExit(f"기준을 만들기에 구간이 부족합니다 (쓸 수 있는 구간 {len(usable)}개, 최소 5개). "
                         "더 긴 실행을 쓰거나 실행을 여러 개 지정하세요.")
    pooled = [0] * CONF_BINS
    for w in usable:
        pooled = [a + b for a, b in zip(pooled, w["conf_hist"])]
    signals = {}
    for key, (_, margin, _) in SIGNALS.items():
        values = [js_divergence(w["conf_hist"], pooled) if key == "conf_shift" else w["signals"][key]
                  for w in usable]
        p95 = quantile(values, 0.95)
        signals[key] = {"median": round(quantile(values, 0.5), 4), "p95": round(p95, 4),
                        "max": round(max(values), 4), "threshold": round(p95 + margin, 4)}
    rates = [w["rate"] for w in windows if w.get("rate") is not None]   # 탐지가 적었던 구간도 모두 포함
    rate = None
    if len(rates) >= 5:
        low = quantile(rates, 0.05)
        rate = {"median": round(quantile(rates, 0.5), 4), "p05": round(low, 4), "threshold": round(low * DROP_FACTOR, 4)}
    return {"name": name, "created": datetime.now().isoformat(timespec="seconds"), "runs": runs,
            "window": window, "conf_high": conf_high, "windows": len(usable),
            "conf_hist": _normalize(pooled), "signals": signals, "rate": rate, "recall": recall}


def judge(window: dict, profile: dict) -> list[dict]:
    """한 구간에서 기준을 넘은 신호 목록."""
    out = []
    ref = profile.get("rate")
    if ref and window.get("rate") is not None and window["rate"] < ref["threshold"]:
        out.append({"signal": "det_drop", "value": window["rate"], "usual": ref["median"], "threshold": ref["threshold"]})
    if window["signals"] is None:
        return out
    values = dict(window["signals"])
    values["conf_shift"] = js_divergence(window["conf_hist"], profile["conf_hist"])
    window["signals"] = {k: round(v, 4) for k, v in values.items()}
    for key, ref in profile["signals"].items():
        if key in values and values[key] > ref["threshold"]:
            out.append({"signal": key, "value": round(values[key], 4),
                        "usual": ref["median"], "threshold": ref["threshold"]})
    return out


def describe(item: dict) -> str:
    if item["signal"] == "det_drop":
        return (f"탐지 수 급감: 초당 {item['value']:.1f}개 (평소 {item['usual']:.1f}개, 기준 {item['threshold']:.1f}개 미만)"
                " - 물체가 없거나, 있는데 못 잡고 있음")
    label, _, fmt = SIGNALS[item["signal"]]
    if fmt == "pct":
        return f"{label} {item['value']:.0%} (평소 {item['usual']:.0%}, 기준 {item['threshold']:.0%})"
    return f"{label} {item['value']:.2f} (평소 {item['usual']:.2f}, 기준 {item['threshold']:.2f})"


class Monitor:
    """실행 중에 구간마다 판정을 내린다."""

    def __init__(self, profile: dict, min_detections: int = 15):
        self.profile = profile
        self._windower = Windower(profile["window"], profile["conf_high"], min_detections)
        self._prev_abnormal = 0
        self.level = "unknown"   # 가장 최근에 판정한 구간의 상태
        self.counts = Counter()

    def _judge(self, windows: list[dict]) -> list[dict]:
        for w in windows:
            abnormal = judge(w, self.profile)
            if w["signals"] is None and not abnormal:
                level, self._prev_abnormal = "unknown", 0
            else:
                k = len(abnormal)
                level = "warning" if k >= 2 or (k == 1 and self._prev_abnormal >= 1) else \
                        "caution" if k == 1 else "normal"
                self._prev_abnormal = k
            w["abnormal"], w["level"] = abnormal, level
            w.pop("conf_hist", None)
            self.level = level
            self.counts[level] += 1
        return windows

    def update(self, sim_t: float, detections: list[dict], n: int | None = None) -> list[dict]:
        return self._judge(self._windower.add(sim_t, detections, n))

    def flush(self) -> list[dict]:
        return self._judge(self._windower.flush())

    def summary(self) -> str:
        c = self.counts
        total = sum(c.values())
        return (f"환경 판정: 구간 {total}개 중 경고 {c['warning']}, 주의 {c['caution']}, "
                f"정상 {c['normal']}, 판단 보류 {c['unknown']}  (기준: {self.profile['name']})")


def load_profile(name_or_path: str) -> dict | None:
    path = baseline_path(name_or_path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


# ---------- 저장된 실행 다시 읽기 ----------

def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_meta(run: Path) -> dict:
    path = run / "meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def run_windows(run: Path, window: float, conf_high: float) -> list[dict]:
    """실행 하나의 frames.jsonl 을 구간 통계로 바꾼다."""
    frames = read_jsonl(run / "frames.jsonl")
    if not frames:
        raise SystemExit(f"프레임 기록이 없습니다: {run / 'frames.jsonl'}")
    w = Windower(window, conf_high)
    out: list[dict] = []
    for f in frames:
        out.extend(w.add(f["sim_time"], f["detections"], f.get("n")))
    out.extend(w.flush())
    return out


def recall_between(truth: list[dict], t0: float, t1: float) -> tuple[int, int]:
    tp = fn = 0
    for r in truth:
        if t0 <= r["sim_time"] < t1:
            tp += len(r["tp"])
            fn += len(r["fn"])
    return tp, fn


def cmd_baseline(args) -> None:
    runs = [Path(r) for r in args.runs]
    metas = [read_meta(r) for r in runs]
    name = args.name or baseline_name(metas[0].get("model", "model"))
    conf_high = args.conf_high or metas[0].get("conf_high", 0.60)
    windows: list[dict] = []
    tp = fn = 0
    for run in runs:
        windows.extend(run_windows(run, args.window, conf_high))
        for r in read_jsonl(run / "truth.jsonl"):
            tp += len(r["tp"])
            fn += len(r["fn"])
    recall = tp / (tp + fn) if tp + fn else None
    profile = build_profile(windows, name, [r.name for r in runs], args.window, conf_high, recall)
    path = baseline_path(name)
    profile["name"] = path.stem
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"기준 저장: {path}  (구간 {profile['windows']}개, 실행 {len(runs)}개)")
    if recall is not None:
        print(f"이 기준 실행의 인식률(재현율): {recall:.0%}")
        if recall < 0.8:
            print("  [주의] 인식률이 낮은 실행을 기준으로 삼으면 '못하는 상태'가 평소가 됩니다. "
                  "모델이 잘 동작한 실행을 기준으로 쓰세요.")
    print("\n신호별 평소 값과 경고 기준")
    for key, ref in profile["signals"].items():
        label, _, fmt = SIGNALS[key]
        f = (lambda v: f"{v:.0%}") if fmt == "pct" else (lambda v: f"{v:.2f}")
        print(f"  {label:<14} 평소 {f(ref['median']):>5}  최대 {f(ref['max']):>5}  -> 기준 {f(ref['threshold']):>5}")
    if profile.get("rate"):
        r = profile["rate"]
        print(f"  {'초당 탐지 수':<14} 평소 {r['median']:>5.1f}  최소 {r['p05']:>5.1f}  -> 기준 {r['threshold']:>5.1f} 미만이면 급감")
    if path.parent == BASELINE_DIR:
        print(f"\n이제 '{path.stem}' 모델로 탐지를 돌리면 이 기준이 자동으로 쓰입니다.")
    else:
        print(f"\n탐지할 때 --baseline {path} 로 지정하세요.")


def latest_run(root: Path) -> Path:
    runs = sorted(p for p in root.glob("*") if (p / "frames.jsonl").is_file())
    if not runs:
        raise SystemExit(f"{root}/ 아래에 실행 기록이 없습니다.")
    return runs[-1]


def cmd_check(args) -> None:
    run = Path(args.run) if args.run else latest_run(Path(args.runs))
    meta = read_meta(run)
    name = args.baseline or baseline_name(meta.get("model", "model"))
    profile = load_profile(name)
    if profile is None:
        raise SystemExit(f"기준이 없습니다: {baseline_path(name)}\n"
                         f"먼저 모델이 잘 동작한 실행으로 기준을 만드세요:  python3 src/drift.py baseline <실행 폴더>")
    monitor = Monitor(profile)
    windows: list[dict] = []
    for f in read_jsonl(run / "frames.jsonl"):
        windows.extend(monitor.update(f["sim_time"], f["detections"], f.get("n")))
    windows.extend(monitor.flush())
    truth = read_jsonl(run / "truth.jsonl")

    label = meta.get("label") or Path(str(meta.get("model", "?"))).name
    print(f"대상: {run} [{label}]   기준: {profile['name']} (실행 {', '.join(profile['runs'])})\n")
    print(f"  {'구간(초)':<14} {'판정':<8} {'탐지':>5} {'인식률':>7}  기준을 넘은 신호")
    for w in windows:
        tp, fn = recall_between(truth, w["t0"], w["t1"])
        w["truth"] = {"tp": tp, "fn": fn} if truth else None
        rec = f"{tp / (tp + fn):>6.0%}" if tp + fn else "     -"
        why = "; ".join(describe(a) for a in w["abnormal"])
        print(f"  {w['t0']:>6.0f}~{w['t1']:<6.0f} {LEVEL_KO[w['level']]:<8} {w['detections']:>5} {rec}  {why}")
    print("\n" + monitor.summary())

    with (run / "drift.jsonl").open("w", encoding="utf-8") as f:
        for w in windows:
            f.write(json.dumps(w, ensure_ascii=False) + "\n")

    if not truth:
        print("\n(이 실행에는 채점 기록이 없어 경고가 맞았는지는 확인할 수 없습니다)")
        return
    print("\n[검증] 경고가 실제 성능 저하와 맞았는가")
    groups = {"normal": [0, 0], "caution": [0, 0], "warning": [0, 0], "unknown": [0, 0]}
    for w in windows:
        groups[w["level"]][0] += w["truth"]["tp"]
        groups[w["level"]][1] += w["truth"]["fn"]
    for level in ("normal", "caution", "warning", "unknown"):
        tp, fn = groups[level]
        if tp + fn:
            print(f"  {LEVEL_KO[level]:<6} 구간의 인식률 {tp / (tp + fn):>4.0%}  (정답 물체 {tp + fn}개)")
    base = profile.get("recall")
    if base is None:
        print("  (기준 실행에 채점 기록이 없어 '성능이 떨어진 구간'을 정할 수 없습니다)")
        return
    drop = base - args.drop
    judged = [w for w in windows if w["level"] != "unknown" and w["truth"]["tp"] + w["truth"]["fn"] >= 10]
    bad = [w for w in judged if w["truth"]["tp"] / (w["truth"]["tp"] + w["truth"]["fn"]) < drop]
    good = [w for w in judged if w not in bad]
    flagged = lambda ws: sum(w["level"] in ("caution", "warning") for w in ws)  # noqa: E731
    print(f"\n  기준 실행의 인식률 {base:.0%} -> 인식률이 {drop:.0%} 아래인 구간을 '성능 저하'로 본다")
    if bad:
        print(f"  성능 저하 구간 {len(bad)}개 중 {flagged(bad)}개에서 주의·경고가 떴다 "
              f"(포착률 {flagged(bad) / len(bad):.0%})")
    else:
        print("  성능 저하 구간 없음")
    if good:
        print(f"  멀쩡한 구간 {len(good)}개 중 {flagged(good)}개에서 주의·경고가 떴다 "
              f"(헛경고율 {flagged(good) / len(good):.0%})")
    print("\n포착률이 높고 헛경고율이 낮을수록 좋다. 구간 수가 적으면 숫자가 크게 흔들리니 여러 실행으로 확인한다.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline", help="모델이 잘 동작한 실행으로 기준 만들기")
    b.add_argument("runs", nargs="+", help="기준으로 삼을 실행 폴더 (여러 개 가능)")
    b.add_argument("--name", help="기준 이름 (생략하면 모델 이름에서 정함)")
    b.add_argument("--window", type=float, default=10.0, help="구간 길이(시뮬 초)")
    b.add_argument("--conf-high", type=float, help="확정 기준 신뢰도 (생략하면 실행 기록의 값)")
    b.set_defaults(func=cmd_baseline)
    c = sub.add_parser("check", help="실행에서 경고가 어떻게 떴는지 보고 정답과 비교")
    c.add_argument("run", nargs="?", help="실행 폴더 (생략하면 가장 최근)")
    c.add_argument("--baseline", help="기준 이름 또는 파일 (생략하면 그 실행의 모델 이름)")
    c.add_argument("--drop", type=float, default=0.15, help="기준 인식률보다 이만큼 낮으면 성능 저하로 봄")
    c.add_argument("--runs", default="runs")
    c.set_defaults(func=cmd_check)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
