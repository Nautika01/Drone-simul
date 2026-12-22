"""환경 변화 감지 테스트 (시뮬레이션 없이 실행).

실행:  python3 -m unittest discover tests -v
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from drift import (Monitor, Windower, baseline_name, build_profile, js_divergence, judge,  # noqa: E402
                   quantile)


def stream(seed, seconds=120, fps=5, objects=4, p_detect=0.97, conf=(0.85, 0.05), switch=0.0,
           flip=0.0, size=80, start=0.0):
    """가짜 탐지 기록을 만든다. (프레임 목록, 채점 목록)을 돌려준다.

    p_detect: 물체가 한 프레임에서 잡힐 확률 / switch: 잡힐 때 추적 번호가 새로 바뀔 확률
    flip: 종류가 다르게 나올 확률
    """
    rng = random.Random(seed)
    ids = list(range(1, objects + 1))
    next_id = objects + 1
    frames, truth = [], []
    for n in range(int(seconds * fps)):
        t = start + n / fps
        dets, tp, fn = [], [], []
        for k in range(objects):
            box = [100 * k, 100, 100 * k + size, 100 + size]
            if rng.random() < p_detect:
                if rng.random() < switch:
                    ids[k], next_id = next_id, next_id + 1
                c = min(0.99, max(0.26, rng.gauss(*conf)))
                cls = "truck" if rng.random() < flip else "car"
                dets.append({"track_id": ids[k], "class": cls, "conf": round(c, 3), "box": box})
                tp.append({"name": f"obj{k}", "conf": round(c, 3), "gt_box": box})
            else:
                fn.append({"name": f"obj{k}", "box": box})
        frames.append({"sim_time": round(t, 3), "frame": n * 6, "n": n, "detections": dets})
        truth.append({"sim_time": round(t, 3), "frame": n * 6, "tp": tp, "fn": fn, "fp": [], "small": []})
    return frames, truth


def windows_of(frames, use_n=True):
    w = Windower(10.0, 0.60)
    out = []
    for f in frames:
        out.extend(w.add(f["sim_time"], f["detections"], f["n"] if use_n else None))
    out.extend(w.flush())
    return out


def levels(frames, profile, use_n=True):
    m = Monitor(profile)
    out = []
    for f in frames:
        out.extend(m.update(f["sim_time"], f["detections"], f["n"] if use_n else None))
    out.extend(m.flush())
    return [w["level"] for w in out], out


GOOD = dict(p_detect=0.97, conf=(0.85, 0.05))


class Basics(unittest.TestCase):
    def test_names(self):
        self.assertEqual(baseline_name("models/sim/weights/best.pt"), "sim")
        self.assertEqual(baseline_name("yolo11n.pt"), "yolo11n")

    def test_js(self):
        self.assertAlmostEqual(js_divergence([1, 2, 3], [2, 4, 6]), 0.0, places=6)
        self.assertAlmostEqual(js_divergence([1, 0], [0, 1]), 1.0, places=6)

    def test_quantile(self):
        self.assertEqual(quantile([1, 2, 3, 4, 5], 0.5), 3)
        self.assertEqual(quantile([], 0.5), 0.0)

    def test_window_signals(self):
        frames, _ = stream(1, seconds=30, p_detect=1.0, conf=(0.9, 0.0))
        ws = windows_of(frames)
        self.assertEqual(len(ws), 3)
        s = ws[1]["signals"]
        self.assertEqual(s["weak_share"], 0.0)
        self.assertEqual(s["flicker"], 0.0)
        self.assertEqual(s["new_track_rate"], 0.0)   # 첫 구간에서 이미 본 번호들
        # 실행 직후 화면에 있던 물체에 번호가 붙는 것은 '추적 끊김'이 아니다
        self.assertEqual(ws[0]["signals"]["new_track_rate"], 0.0)

    def test_new_ids_after_startup_count_as_track_breaks(self):
        def det(tid):
            return [{"track_id": tid, "class": "car", "conf": 0.9, "box": [0, 0, 80, 80]}]
        frames = [{"sim_time": i / 5, "n": i, "detections": det(1 if i < 20 else 2)} for i in range(50)]   # 4초에 번호가 바뀜
        ws = windows_of(frames)
        self.assertAlmostEqual(ws[0]["signals"]["new_track_rate"], 1 / 50)

    def test_flicker_across_window_boundary_is_counted(self):
        # 9.0초까지 보이다가 11.0초에 같은 번호로 다시 보임: 그 사이 9프레임은 놓친 것이다
        def det():
            return [{"track_id": 1, "class": "car", "conf": 0.9, "box": [0, 0, 80, 80]}]
        frames = []
        for i in range(150):
            t = i / 5
            frames.append({"sim_time": t, "n": i, "detections": det() if not 9.0 < t < 11.0 else []})
        ws = windows_of(frames)
        holes = round(ws[1]["signals"]["flicker"] * (ws[1]["detections"] + 9) / 1)   # 구멍 / (구멍 + 보인 횟수)
        self.assertEqual(ws[0]["signals"]["flicker"], 0.0)       # 앞 구간에서는 아직 모른다
        self.assertEqual(holes, 9)                                # 다시 보인 구간에 9프레임이 구멍으로 잡힌다

    def test_flicker_counts_holes(self):
        # 물체 하나가 두 프레임에 한 번만 잡힘 -> 절반이 구멍
        frames = [{"sim_time": i / 5, "n": i,
                   "detections": [{"track_id": 1, "class": "car", "conf": 0.9, "box": [0, 0, 80, 80]}] if i % 2 == 0 else []}
                  for i in range(100)]
        ws = windows_of(frames)
        self.assertAlmostEqual(ws[0]["signals"]["flicker"], 0.5, delta=0.03)

    def test_flicker_without_frame_index(self):
        # 예전 기록(n 없음)은 프레임 간격을 추정해서 센다. 다른 물체가 매 프레임 잡혀 간격을 알려준다
        frames = []
        for i in range(100):
            dets = [{"track_id": 2, "class": "car", "conf": 0.9, "box": [200, 0, 280, 80]}]
            if i % 2 == 0:
                dets.append({"track_id": 1, "class": "car", "conf": 0.9, "box": [0, 0, 80, 80]})
            frames.append({"sim_time": i / 5, "n": i, "detections": dets})
        ws = windows_of(frames, use_n=False)
        self.assertAlmostEqual(ws[0]["signals"]["flicker"], 1 / 4, delta=0.03)

    def test_sparse_window_is_unknown(self):
        frames, _ = stream(1, seconds=20, objects=1, fps=1)
        self.assertIsNone(windows_of(frames)[0]["signals"])

    def test_restart_resets(self):
        a, _ = stream(1, seconds=20)
        b, _ = stream(2, seconds=20)
        ws = windows_of(a + b)
        self.assertEqual(len(ws), 4)
        self.assertEqual(ws[2]["signals"]["new_track_rate"], 0.0)   # 재시작 직후도 실행 직후와 같이 다룬다
        self.assertAlmostEqual(ws[2]["t0"], 0.0)                     # 구간도 처음부터 다시 나눈다


class Judgement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frames, _ = stream(10, seconds=240, **GOOD)
        cls.profile = build_profile(windows_of(frames), "test", ["a"], 10.0, 0.60, recall=0.97)

    def test_profile_needs_enough_windows(self):
        frames, _ = stream(1, seconds=30)
        with self.assertRaises(SystemExit):
            build_profile(windows_of(frames), "x", ["a"], 10.0, 0.60)

    def test_same_conditions_stay_quiet(self):
        frames, _ = stream(99, seconds=240, **GOOD)
        lv, _ = levels(frames, self.profile)
        self.assertEqual(lv.count("warning"), 0)
        self.assertLessEqual(lv.count("caution"), 1)

    def test_low_confidence_warns(self):
        frames, _ = stream(5, seconds=60, p_detect=0.97, conf=(0.5, 0.12))
        lv, ws = levels(frames, self.profile)
        self.assertGreaterEqual(lv.count("warning"), 5)
        self.assertIn("weak_share", {a["signal"] for w in ws for a in w["abnormal"]})

    def test_flicker_warns(self):
        frames, _ = stream(6, seconds=60, p_detect=0.65, conf=(0.85, 0.05))
        lv, ws = levels(frames, self.profile)
        self.assertGreaterEqual(lv.count("warning") + lv.count("caution"), 5)
        self.assertIn("flicker", {a["signal"] for w in ws for a in w["abnormal"]})

    def test_track_breaks_warn(self):
        frames, _ = stream(7, seconds=60, switch=0.2, **GOOD)
        _, ws = levels(frames, self.profile)
        self.assertIn("new_track_rate", {a["signal"] for w in ws for a in w["abnormal"]})

    def test_small_objects_flagged(self):
        frames, _ = stream(8, seconds=60, size=20, **GOOD)
        _, ws = levels(frames, self.profile)
        self.assertIn("small_share", {a["signal"] for w in ws for a in w["abnormal"]})

    def test_one_signal_once_is_caution_then_warning(self):
        frames, _ = stream(8, seconds=30, size=20, **GOOD)
        lv, _ = levels(frames, self.profile)
        self.assertEqual(lv[0], "caution")
        self.assertEqual(lv[1], "warning")

    def test_shift_in_the_middle(self):
        a, _ = stream(1, seconds=60, **GOOD)
        b, _ = stream(2, seconds=60, p_detect=0.6, conf=(0.5, 0.12), start=60.0)
        lv, _ = levels(a + b, self.profile)
        self.assertNotIn("warning", lv[:6])
        self.assertGreaterEqual(lv[6:].count("warning"), 5)

    def test_judge_keeps_unknown(self):
        self.assertEqual(judge({"signals": None, "conf_hist": [0] * 15}, self.profile), [])

    def test_collapse_in_detections_is_flagged_not_ignored(self):
        """모델이 거의 아무것도 못 잡게 되면 다른 신호를 계산할 탐지가 없다. 그때도 '판단 보류'로 넘기면 안 된다."""
        self.assertIsNotNone(self.profile["rate"])
        self.assertGreater(self.profile["rate"]["median"], 15)          # 물체 4개 x 초당 5프레임 x 97%
        good, _ = stream(1, seconds=30, **GOOD)
        blind, _ = stream(2, seconds=40, p_detect=0.02, conf=(0.85, 0.05), start=30.0)   # 갑자기 거의 못 잡음
        lv, ws = levels(good + blind, self.profile)
        self.assertEqual(lv[:3], ["normal"] * 3)
        self.assertEqual(lv[3], "caution")                              # 첫 구간은 주의
        self.assertTrue(all(level == "warning" for level in lv[4:7]))   # 이어지면 경고
        self.assertEqual(ws[4]["abnormal"][0]["signal"], "det_drop")
        self.assertIn("탐지 수 급감", __import__("drift").describe(ws[4]["abnormal"][0]))

    def test_quiet_periods_in_baseline_keep_det_drop_silent(self):
        """기준 실행에도 물체가 안 보이는 한산한 때가 있었다면, 탐지가 적다는 것만으로는 경고하지 않는다."""
        busy, _ = stream(1, seconds=100, **GOOD)
        empty = [{"sim_time": 100 + i / 5, "n": 500 + i, "detections": []} for i in range(250)]     # 50초 동안 아무것도 없음
        more, _ = stream(3, seconds=100, start=150.0, **GOOD)
        profile = build_profile(windows_of(busy + empty + more), "p", ["a"], 10.0, 0.60)
        self.assertEqual(profile["rate"]["threshold"], 0.0)
        quiet = [{"sim_time": i / 5, "n": i, "detections": []} for i in range(200)]
        tail, _ = stream(4, seconds=20, start=40.0, **GOOD)
        lv, _ = levels(quiet + tail, profile)
        self.assertNotIn("warning", lv)
        self.assertNotIn("caution", lv)

    def test_old_profiles_without_rate_still_work(self):
        profile = {k: v for k, v in self.profile.items() if k != "rate"}
        blind, _ = stream(2, seconds=30, p_detect=0.02, conf=(0.85, 0.05))
        lv, _ = levels(blind, profile)
        self.assertEqual(set(lv), {"unknown"})


class CommandLine(unittest.TestCase):
    def write_run(self, root, name, frames, truth, model="models/demo/weights/best.pt"):
        run = root / "runs" / name
        run.mkdir(parents=True)
        (run / "frames.jsonl").write_text("\n".join(json.dumps(f) for f in frames if f["detections"]))
        (run / "truth.jsonl").write_text("\n".join(json.dumps(t) for t in truth))
        (run / "meta.json").write_text(json.dumps({"model": model, "conf_high": 0.6, "label": name}))
        return run

    def test_baseline_then_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = self.write_run(root, "good", *stream(1, seconds=200, **GOOD))
            a, ta = stream(2, seconds=60, **GOOD)
            b, tb = stream(3, seconds=80, p_detect=0.6, conf=(0.55, 0.12), start=60.0)
            mixed = self.write_run(root, "mixed", a + b, ta + tb)
            base = root / "b.json"
            script = str(REPO / "src" / "drift.py")
            out = subprocess.run([sys.executable, script, "baseline", str(good), "--name", str(base)],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertTrue(base.is_file())
            out = subprocess.run([sys.executable, script, "check", str(mixed), "--baseline", str(base)],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("포착률 100%", out.stdout)
            self.assertIn("헛경고율 0%", out.stdout)
            rows = [json.loads(x) for x in (mixed / "drift.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 14)
            self.assertEqual(rows[-1]["level"], "warning")


if __name__ == "__main__":
    unittest.main()
