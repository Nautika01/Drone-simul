"""프레임별 탐지를 '물체 한 개 = 이벤트 한 건'으로 묶고 판정한다.

추적기가 붙여준 track_id 를 기준으로 같은 물체의 탐지를 모았다가,
그 물체가 일정 시간 안 보이면 이벤트를 닫으면서 상태를 정한다.

  confirmed : 충분히 오래, 높은 신뢰도로, 한 가지 클래스로 관측됨
  review    : 담당자 확인 필요 (reasons 에 이유가 들어간다)
  noise     : 몇 프레임 스치고 사라진 약한 탐지 (기록은 하되 전달 대상 아님)

review 이유:
  low_confidence      최고 신뢰도가 확정 기준에 못 미침
  unstable_confidence 기준을 넘긴 프레임이 일부뿐임
  class_conflict      프레임마다 클래스가 바뀜 (예: car <-> truck)
  short_track         관측 프레임 수가 너무 적음

이 파일은 영상/모델 라이브러리에 의존하지 않아서 단독으로 테스트할 수 있다.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Rules:
    conf_high: float = 0.60        # 이 값 이상이면 '강한' 탐지
    min_frames: int = 5            # 이보다 적게 보이면 short_track
    strong_ratio: float = 0.30     # 강한 탐지 프레임 비율이 이보다 낮으면 unstable_confidence
    conflict_share: float = 0.25   # 2순위 클래스 비율이 이 이상이면 class_conflict
    timeout: float = 3.0           # 이 시간(시뮬 초) 동안 안 보이면 이벤트 종료


@dataclass
class _Track:
    track_id: int
    first_t: float
    last_t: float
    first_frame: int
    frames: int = 0
    strong_frames: int = 0
    conf_sum: float = 0.0
    max_conf: float = 0.0
    best_frame: int = 0
    best_box: list = field(default_factory=list)
    votes: Counter = field(default_factory=Counter)
    truth: Counter = field(default_factory=Counter)  # 정답 비교 결과(있을 때만)
    fp_kinds: Counter = field(default_factory=Counter)
    payload: object = None  # 최고 신뢰도 순간에 호출자가 맡긴 데이터(예: 이미지)


class TrackAggregator:
    def __init__(self, rules: Rules | None = None):
        self.rules = rules or Rules()
        self._tracks: dict[int, _Track] = {}
        self._next_event_id = 1
        self._last_t: float | None = None

    @property
    def active(self) -> int:
        return len(self._tracks)

    def update(self, frame: int, sim_t: float, detections: list[dict], payload_fn=None) -> list[dict]:
        """한 프레임의 탐지를 반영하고, 이번에 닫힌 이벤트 목록을 돌려준다.

        detections 항목: {"track_id": int, "class": str, "conf": float, "box": [x1, y1, x2, y2]}
        정답 비교를 했다면 "truth": 물체 이름(정탐) 또는 None(오탐) 이 추가로 들어 있다.
        payload_fn(det): 그 탐지가 해당 물체의 최고 신뢰도일 때만 호출되며, 반환값이 이벤트에 실려 나간다.
        """
        closed: list[dict] = []
        # 시뮬레이션이 재시작돼 시간이 거꾸로 가면 진행 중이던 것을 모두 닫는다
        if self._last_t is not None and sim_t < self._last_t - 1.0:
            closed.extend(self.flush())
        self._last_t = sim_t

        for det in detections:
            tid = det.get("track_id")
            if tid is None:
                continue
            tr = self._tracks.get(tid)
            if tr is None:
                tr = self._tracks[tid] = _Track(tid, sim_t, sim_t, frame)
            conf = float(det["conf"])
            tr.last_t = sim_t
            tr.frames += 1
            tr.conf_sum += conf
            tr.votes[det["class"]] += 1
            if "truth" in det:
                tr.truth[det["truth"] or ""] += 1
                if not det["truth"] and det.get("fp_kind"):
                    tr.fp_kinds[det["fp_kind"]] += 1
            if conf >= self.rules.conf_high:
                tr.strong_frames += 1
            if conf > tr.max_conf:
                tr.max_conf = conf
                tr.best_frame = frame
                tr.best_box = list(det["box"])
                if payload_fn is not None:
                    tr.payload = payload_fn(det)

        for tid in [t for t, tr in self._tracks.items() if sim_t - tr.last_t > self.rules.timeout]:
            closed.append(self._close(self._tracks.pop(tid)))
        return closed

    def flush(self) -> list[dict]:
        """진행 중인 물체를 모두 닫는다 (종료 시 호출)."""
        closed = [self._close(tr) for tr in self._tracks.values()]
        self._tracks.clear()
        return closed

    def _close(self, tr: _Track) -> dict:
        r = self.rules
        ranked = tr.votes.most_common()
        top_class = ranked[0][0]
        second_share = ranked[1][1] / tr.frames if len(ranked) > 1 else 0.0

        reasons = []
        if tr.max_conf < r.conf_high:
            reasons.append("low_confidence")
        elif tr.strong_frames / tr.frames < r.strong_ratio:
            reasons.append("unstable_confidence")
        if second_share >= r.conflict_share:
            reasons.append("class_conflict")
        if tr.frames < r.min_frames:
            reasons.append("short_track")

        if tr.frames < r.min_frames and tr.max_conf < r.conf_high:
            status = "noise"
        elif reasons:
            status = "review"
        else:
            status = "confirmed"

        event = {
            "event_id": self._next_event_id,
            "status": status,
            "reasons": reasons,
            "class": top_class,
            "class_votes": dict(ranked),
            "track_id": tr.track_id,
            "first_sim_time": round(tr.first_t, 3),
            "last_sim_time": round(tr.last_t, 3),
            "duration": round(tr.last_t - tr.first_t, 3),
            "frames": tr.frames,
            "max_conf": round(tr.max_conf, 3),
            "mean_conf": round(tr.conf_sum / tr.frames, 3),
            "best_frame": tr.best_frame,
            "best_box": tr.best_box,
            "_payload": tr.payload,
        }
        if tr.truth:
            # 정답과 비교한 프레임 중 가장 자주 짝지어진 물체. 빈 이름이 1위면 오탐이다
            name, _ = tr.truth.most_common(1)[0]
            event["truth"] = {"object": name or None,
                              "verdict": "true_positive" if name else "false_positive",
                              "votes": {k or "(없음)": v for k, v in tr.truth.most_common()}}
            if not name and tr.fp_kinds:
                event["truth"]["kind"] = tr.fp_kinds.most_common(1)[0][0]
        self._next_event_id += 1
        return event
