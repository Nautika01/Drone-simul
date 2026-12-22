"""담당자 검토 화면.

탐지 결과 중 '검토 필요' 이벤트를 한 건씩 보여주고 담당자의 판정을 기록한다.
미탐·오탐 장면과 실행 요약도 같이 본다.

실행:  bash scripts/review.sh      (브라우저에서 http://localhost:8501)

판정은 runs/<실행>/reviews.jsonl 에 한 줄씩 쌓인다. 같은 이벤트를 다시 판정하면 마지막 것이 유효하다.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import streamlit as st

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from analyze import table  # noqa: E402
from drift import LEVEL_KO, describe  # noqa: E402

RUNS = Path(os.environ.get("RUNS_DIR", REPO / "runs"))

REASONS = {
    "low_confidence": "신뢰도가 확정 기준에 못 미침",
    "unstable_confidence": "신뢰도가 기준을 넘은 순간이 일부뿐임",
    "class_conflict": "프레임마다 종류가 바뀜",
    "short_track": "아주 잠깐만 보임",
}
VERDICTS = {"true_positive": "정탐 (실제 물체)", "false_positive": "오탐 (물체 아님)", "unsure": "판단 불가"}
BUTTONS = {"true_positive": "정탐", "false_positive": "오탐", "unsure": "판단 불가"}
FP_KINDS = {"duplicate": "중복 탐지", "wrong_class": "종류 틀림", "background": "배경을 물체로 봄"}


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def list_runs() -> list[Path]:
    if not RUNS.is_dir():
        return []
    return sorted((p for p in RUNS.iterdir() if (p / "events.jsonl").is_file()), reverse=True)


def run_title(run: Path) -> str:
    meta_path = run / "meta.json"
    label = ""
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        label = meta.get("label") or Path(str(meta.get("model", ""))).name
    try:
        when = datetime.strptime(run.name, "%Y%m%d_%H%M%S").strftime("%m-%d %H:%M")
    except ValueError:
        when = run.name
    return f"{when}  {label}".strip()


def event_image(run: Path, event: dict) -> Path | None:
    """이벤트 대표 이미지 경로. 기록된 경로가 안 맞으면 실행 폴더 안에서 다시 찾는다."""
    recorded = event.get("image")
    if recorded:
        for candidate in (Path(recorded), REPO / recorded, run / event["status"] / Path(recorded).name):
            if candidate.is_file():
                return candidate
    return None


def latest_reviews(run: Path) -> dict[int, dict]:
    return {r["event_id"]: r for r in read_jsonl(run / "reviews.jsonl")}


def save_review(run: Path, event_id: int, verdict: str, note: str, reviewer: str) -> None:
    record = {"event_id": event_id, "verdict": verdict, "note": note.strip(), "reviewer": reviewer.strip(),
              "reviewed_at": datetime.now().isoformat(timespec="seconds")}
    with (run / "reviews.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def truth_text(event: dict) -> str:
    truth = event.get("truth")
    if not truth:
        return "정답 정보 없음"
    if truth["object"]:
        return f"정탐 - 실제 물체: {truth['object']}"
    return f"오탐 - {FP_KINDS.get(truth.get('kind'), '대응하는 물체 없음')}"


def gallery(folder: Path, empty: str) -> None:
    images = sorted(folder.glob("*.jpg")) if folder.is_dir() else []
    if not images:
        st.info(empty)
        return
    st.caption(f"{len(images)}장 (같은 대상은 일정 간격으로만 저장됨)")
    columns = st.columns(3)
    for i, path in enumerate(images):
        # 파일 이름: t<시각>_<대상>.jpg
        stem = path.stem
        when, _, target = stem.partition("_")
        columns[i % 3].image(str(path), caption=f"{when[1:].lstrip('0') or '0'}초 · {target}")


st.set_page_config(page_title="탐지 검토", layout="wide")
st.title("탐지 결과 검토")

runs = list_runs()
if not runs:
    st.warning(f"검토할 실행 결과가 없습니다. 먼저 탐지를 실행하세요: python3 src/detect.py --fly\n\n(찾는 위치: {RUNS})")
    st.stop()

with st.sidebar:
    run = st.selectbox("실행 선택", runs, format_func=run_title)
    reviewer = st.text_input("검토자", value="", placeholder="이름 또는 ID")
    show_truth = st.checkbox("판정 후 정답 보기", value=True,
                             help="시뮬레이션에서는 정답을 알고 있다. 판정한 뒤에만 보여준다.")
    st.caption(f"폴더: {run}")

events = read_jsonl(run / "events.jsonl")
reviews = latest_reviews(run)
needs_review = [e for e in events if e["status"] == "review"]
pending = [e for e in needs_review if e["event_id"] not in reviews]
confirmed = [e for e in events if e["status"] == "confirmed"]
truth_rows = read_jsonl(run / "truth.jsonl")
drift_rows = read_jsonl(run / "drift.jsonl")


def env_at(sim_time: float) -> dict | None:
    """그 시각이 속한 환경 판정 구간."""
    return next((w for w in drift_rows if w["t0"] <= sim_time < w["t1"]), None)


c1, c2, c3, c4 = st.columns(4)
c1.metric("검토 대기", len(pending))
c2.metric("검토 완료", len(needs_review) - len(pending))
c3.metric("확정 이벤트", len(confirmed))
c4.metric("노이즈(전달 안 함)", sum(e["status"] == "noise" for e in events))

warned = [w for w in drift_rows if w["level"] == "warning"]
if warned:
    spans = ", ".join(f"{w['t0']:.0f}~{w['t1']:.0f}초" for w in warned[:6]) + (" 등" if len(warned) > 6 else "")
    st.warning(f"환경 경고 {len(warned)}개 구간 ({spans}): 탐지 결과가 평소와 달랐습니다. "
               "이 구간에서는 놓친 물체가 있을 수 있으니 '환경 판정' 탭을 확인하세요.")

tab_queue, tab_done, tab_alerts, tab_env, tab_missed, tab_false, tab_confirmed, tab_summary = st.tabs(
    ["검토 대기", "검토 완료", "알림 기록", "환경 판정", "미탐 장면", "오탐 장면", "확정 이벤트", "요약"])

with tab_queue:
    if not pending:
        st.success("검토할 이벤트가 없습니다.")
    else:
        event = pending[0]
        st.subheader(f"이벤트 #{event['event_id']}  ·  {event['class']}  ·  남은 {len(pending)}건")
        left, right = st.columns([3, 2])
        image = event_image(run, event)
        if image:
            left.image(str(image))
        else:
            left.info("저장된 이미지가 없습니다.")
        with right:
            st.markdown("**검토가 필요한 이유**")
            for reason in event["reasons"]:
                st.markdown(f"- {REASONS.get(reason, reason)}")
            env = env_at(event["first_sim_time"])
            if env and env["level"] in ("caution", "warning"):
                st.warning(f"환경 {LEVEL_KO[env['level']]} 구간에서 나온 탐지입니다. 평소보다 덜 믿을 만합니다.")
            votes = ", ".join(f"{k} {v}회" for k, v in event["class_votes"].items())
            st.markdown(
                f"- 관측: {event['duration']:.1f}초 동안 {event['frames']}프레임\n"
                f"- 신뢰도: 최고 {event['max_conf']:.2f}, 평균 {event['mean_conf']:.2f}\n"
                f"- 종류 판정: {votes}")
            note = st.text_input("메모 (선택)", key=f"note_{event['event_id']}")
            b1, b2, b3 = st.columns(3)
            for column, verdict in zip((b1, b2, b3), BUTTONS):
                if column.button(BUTTONS[verdict], key=f"{verdict}_{event['event_id']}", width="stretch"):
                    save_review(run, event["event_id"], verdict, note, reviewer)
                    st.rerun()
            st.caption("정탐 = 실제 물체가 맞음 · 오탐 = 물체가 아님")

with tab_done:
    done = [e for e in needs_review if e["event_id"] in reviews]
    if not done:
        st.info("아직 검토한 이벤트가 없습니다.")
    else:
        rows, agree, comparable = [], 0, 0
        for e in done:
            r = reviews[e["event_id"]]
            row = {"이벤트": e["event_id"], "종류": e["class"], "최고 신뢰도": e["max_conf"],
                   "담당자 판정": VERDICTS[r["verdict"]], "검토자": r["reviewer"], "메모": r["note"],
                   "시각": r["reviewed_at"]}
            if show_truth and e.get("truth"):
                row["정답"] = truth_text(e)
                if r["verdict"] != "unsure":
                    comparable += 1
                    agree += r["verdict"] == e["truth"]["verdict"]
            rows.append(row)
        st.dataframe(rows, width="stretch", hide_index=True)
        if show_truth and comparable:
            st.caption(f"담당자 판정이 정답과 일치: {agree}/{comparable}건")

with tab_alerts:
    st.caption("물체를 처음 포착한 순간에 나간 빠른 알림. 이벤트는 물체가 사라진 뒤에 정리되지만 알림은 바로 나간다.")
    alerts = read_jsonl(run / "alerts.jsonl")
    if not alerts:
        st.info("알림 기록이 없습니다.")
    else:
        latency = sum(a["seconds_since_first_seen"] for a in alerts) / len(alerts)
        st.markdown(f"알림 {len(alerts)}건 · 처음 보인 뒤 알림까지 평균 {latency:.1f}초")
        st.dataframe([{"알림": a["alert_id"], "종류": a["class"],
                       "수준": "확정 수준" if a["level"] == "confirmed" else "검토 필요",
                       "신뢰도": a["max_conf"], "시뮬 시각(초)": a["sim_time"],
                       "포착까지(초)": a["seconds_since_first_seen"],
                       "환경": LEVEL_KO.get((env_at(a["sim_time"]) or {}).get("level"), "-"),
                       "기록 시각": a.get("wall_time", "")}
                      for a in alerts], width="stretch", hide_index=True)

with tab_env:
    st.caption("10초 구간마다 탐지 결과가 '평소 모습(기준)'과 얼마나 다른지 본 것. 정답 없이 계산하므로 실제 운용에서도 쓸 수 있다. "
               "한 번도 탐지되지 않은 물체는 신호를 남기지 않으므로, 정상이라고 놓친 것이 없다는 뜻은 아니다.")
    if not drift_rows:
        st.info("환경 판정 기록이 없습니다. 이 모델의 기준을 만든 뒤 "
                "`python3 src/drift.py check <실행 폴더>` 를 실행하면 여기에 나타납니다.")
    else:
        levels = Counter(w["level"] for w in drift_rows)
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("경고", levels["warning"])
        e2.metric("주의", levels["caution"])
        e3.metric("정상", levels["normal"])
        e4.metric("판단 보류", levels["unknown"])
        rows = []
        for w in drift_rows:
            row = {"구간(초)": f"{w['t0']:.0f}~{w['t1']:.0f}", "판정": LEVEL_KO[w["level"]], "탐지 수": w["detections"]}
            tp, fn = 0, 0
            for r in truth_rows:
                if w["t0"] <= r["sim_time"] < w["t1"]:
                    tp += len(r["tp"])
                    fn += len(r["fn"])
            if show_truth and truth_rows:
                row["실제 인식률(%)"] = round(100 * tp / (tp + fn)) if tp + fn else None
            row["기준을 넘은 신호"] = "; ".join(describe(a) for a in w["abnormal"])
            rows.append(row)
        st.dataframe(rows, width="stretch", hide_index=True)
        if show_truth and truth_rows:
            st.caption("'실제 인식률'은 시뮬레이션 정답으로 계산한 값이다. 경고가 뜬 구간의 인식률이 실제로 낮았는지 비교해 본다.")

with tab_missed:
    st.caption("화면에 보였는데 모델이 탐지하지 못한 물체. 빨간 박스가 놓친 위치다. 정답 센서가 있는 시뮬레이션에서만 알 수 있다.")
    gallery(run / "missed", "기록된 미탐 장면이 없습니다.")

with tab_false:
    st.caption("모델이 탐지했지만 대응하는 실제 물체가 없는 경우. 자홍색 박스가 잘못 탐지한 위치다.")
    gallery(run / "false_alarm", "기록된 오탐 장면이 없습니다.")

with tab_confirmed:
    if not confirmed:
        st.info("확정 이벤트가 없습니다.")
    columns = st.columns(3)
    for i, e in enumerate(confirmed):
        image = event_image(run, e)
        caption = f"#{e['event_id']} {e['class']} · 최고 {e['max_conf']:.2f} · {e['duration']:.0f}초"
        if show_truth and e.get("truth"):
            caption += f" · {truth_text(e)}"
        if image:
            columns[i % 3].image(str(image), caption=caption)
        else:
            columns[i % 3].write(caption)

with tab_summary:
    status = Counter(e["status"] for e in events)
    st.markdown(f"이벤트 {len(events)}건: 확정 {status['confirmed']}, 검토 {status['review']}, 노이즈 {status['noise']}")
    if not truth_rows:
        st.info("이 실행에는 정답 비교 기록이 없습니다.")
    else:
        visible, detected = Counter(), Counter()
        for r in truth_rows:
            for e in r["tp"]:
                visible[e["name"]] += 1
                detected[e["name"]] += 1
            for e in r["fn"]:
                visible[e["name"]] += 1
        st.markdown(f"**물체별 탐지율** (채점한 프레임 {len(truth_rows)}개)")
        st.dataframe([{"물체": n, "보인 프레임": visible[n], "탐지된 프레임": detected[n],
                       "탐지율(%)": round(100 * detected[n] / visible[n])} for n in sorted(visible)],
                     width="stretch", hide_index=True)
        kinds = Counter(e["kind"] for r in truth_rows for e in r["fp"])
        st.markdown(f"**오탐** {sum(kinds.values())}건: " +
                    ", ".join(f"{FP_KINDS[k]} {kinds[k]}" for k in FP_KINDS))
        thresholds = [round(0.25 + 0.05 * i, 2) for i in range(14)]
        result = table(truth_rows, thresholds)
        st.markdown("**신뢰도 기준에 따른 정밀도·재현율**")
        st.line_chart({"기준": thresholds, "정밀도": [r["precision"] for r in result],
                       "재현율": [r["recall"] for r in result]},
                      x="기준", y=["정밀도", "재현율"], x_label="신뢰도 기준", y_label="비율")
        st.dataframe([{"기준": r["threshold"], "정탐": r["tp"], "오탐": r["fp"], "미탐": r["fn"],
                       "정밀도(%)": round(100 * r["precision"]), "재현율(%)": round(100 * r["recall"]),
                       "F1": round(r["f1"], 2)} for r in result], width="stretch", hide_index=True)
