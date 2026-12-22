"""거리 계산과 거리 분석 테스트 (시뮬레이션 없이 실행)."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import range_report  # noqa: E402
import ranges  # noqa: E402

CAMERA = {"height_m": 1.5, "pitch_up_deg": 18, "yaw_deg": 0, "hfov_rad": 1.2, "width": 1280, "height": 960}
MOTION = {"center": [100, 0], "radius": 80, "altitude": 30, "speed": 10, "start_deg": 0, "clockwise": False}


class Geometry(unittest.TestCase):
    def test_position_follows_the_circle(self):
        self.assertEqual(ranges.position(MOTION, 0), (180, 0, 30))
        quarter = (2 * math.pi * 80 / 10) / 4          # 4분의 1바퀴 도는 시간
        x, y, z = ranges.position(MOTION, quarter)
        self.assertAlmostEqual(x, 100, places=6)
        self.assertAlmostEqual(y, 80, places=6)       # 반시계 방향이면 왼쪽(북쪽)으로 먼저 간다
        x, y, _ = ranges.position({**MOTION, "clockwise": True}, quarter)
        self.assertAlmostEqual(y, -80, places=6)

    def test_distance(self):
        self.assertAlmostEqual(ranges.distance(CAMERA, (30, 40, 1.5)), 50)

    def test_projection_matches_camera_conventions(self):
        ahead = 100.0
        on_axis = (ahead, 0, 1.5 + ahead * math.tan(math.radians(18)))   # 카메라가 보는 방향 한가운데
        u, v = ranges.project(CAMERA, on_axis)
        self.assertAlmostEqual(u, 640, places=3)
        self.assertAlmostEqual(v, 480, places=3)
        self.assertLess(ranges.project(CAMERA, (ahead, 10, on_axis[2]))[0], 640)      # 왼쪽 물체는 화면 왼쪽
        self.assertLess(ranges.project(CAMERA, (ahead, 0, on_axis[2] + 10))[1], 480)  # 높은 물체는 화면 위쪽
        self.assertIsNone(ranges.project(CAMERA, (-50, 0, 10)))                       # 카메라 뒤
        turned = {**CAMERA, "yaw_deg": 90}                                            # 왼쪽(북쪽)을 보는 카메라
        u, v = ranges.project(turned, (0, ahead, on_axis[2]))
        self.assertAlmostEqual(u, 640, places=3)
        self.assertAlmostEqual(v, 480, places=3)

    def test_straight_line_motion(self):
        line = {"type": "line", "start": [300, 0], "heading_deg": 180, "altitude": 40, "speed": 15}
        self.assertEqual(ranges.position(line, 0), (300, 0, 40))
        x, y, z = ranges.position(line, 10)
        self.assertAlmostEqual(x, 150)
        self.assertAlmostEqual(y, 0, places=6)
        self.assertEqual(z, 40)

    def test_time_of_closest_approach(self):
        line = {"type": "line", "start": [300, 40], "heading_deg": 180, "altitude": 40, "speed": 15}
        t = ranges.time_of_closest(line, CAMERA, after=0)
        self.assertAlmostEqual(t, 20)                               # x 가 0 이 되는 때 (옆으로 40m 비켜 지나간다)
        self.assertEqual(ranges.time_of_closest(line, CAMERA, after=25), 25)   # 이미 지나갔으면 지금이 가장 가깝다
        for motion in (MOTION, {**MOTION, "clockwise": True, "start_deg": 70}, {**MOTION, "center": [60, -45]}):
            lap = 2 * math.pi * motion["radius"] / motion["speed"]
            for after in (0.0, 13.0, lap + 5):
                t = ranges.time_of_closest(motion, CAMERA, after)
                self.assertGreaterEqual(t, after - 1e-6)
                self.assertLess(t, after + lap + 1e-6)
                here = ranges.distance(CAMERA, ranges.position(motion, t))
                for dt in (-0.5, 0.5):                              # 앞뒤 시각보다 가까워야 한다
                    self.assertLessEqual(here, ranges.distance(CAMERA, ranges.position(motion, t + dt)) + 1e-9)

    def test_pixel_to_direction_is_the_inverse_of_projection(self):
        for camera in (CAMERA, {**CAMERA, "yaw_deg": 35, "pitch_up_deg": 5}):
            for point in ((80, 20, 30), (150, -40, 90), (40, 5, 6)):
                pixel = ranges.project(camera, point)
                if pixel is None:
                    continue
                got = ranges.angles_from_pixel(camera, *pixel)
                want = ranges.bearing_elevation(camera, point)
                self.assertAlmostEqual(got[0], want[0], places=6)
                self.assertAlmostEqual(got[1], want[1], places=6)

    def test_bearing_and_elevation(self):
        bearing, elevation = ranges.bearing_elevation(CAMERA, (100, 100, 1.5))
        self.assertAlmostEqual(bearing, 45)
        self.assertAlmostEqual(elevation, 0)


class Report(unittest.TestCase):
    def make_run(self, root: Path, detect_within: float) -> Path:
        """표적 하나가 20~180m 사이를 오가고, detect_within 보다 가까울 때만 탐지되는 실행 기록."""
        run = root / "run"
        run.mkdir()
        objects = {"camera": CAMERA, "groups": {"fixed_wing": ["fixed_wing"]},
                   "objects": [{"name": "plane", "label": 1, "group": "fixed_wing", "kind": "fixed_wing", "scale": 2.0,
                                "motion": MOTION}]}
        (run / "objects.json").write_text(json.dumps(objects), encoding="utf-8")
        lap = 2 * math.pi * 80 / 10
        rows, t = [], 0.0
        while t < 2 * lap:
            rng = ranges.distance(CAMERA, ranges.position(MOTION, t))
            entry = {"name": "plane", "label": 1, "box": [0, 0, 20, 20]}
            hit = rng < detect_within
            pixel = ranges.project(CAMERA, ranges.position(MOTION, t))
            if pixel is not None:      # 탐지 박스를 실제 위치 한가운데에 놓는다
                entry["box"] = [pixel[0] - 10, pixel[1] - 10, pixel[0] + 10, pixel[1] + 10]
            rows.append({"sim_time": round(t, 2), "tp": [{**entry, "gt_box": entry["box"], "conf": 0.9}] if hit else [],
                         "fn": [] if hit else [entry], "fp": [], "small": []})
            t += 0.2
        (run / "truth.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        return run

    def test_limit_first_detection_and_warning_time(self):
        with tempfile.TemporaryDirectory() as d:
            summary = range_report.report(self.make_run(Path(d), detect_within=60))
        target = summary["targets"]["plane"]
        self.assertEqual(target["limit_range"], 60)
        self.assertEqual(target["approaches"], 2)               # 두 바퀴 = 두 번 접근
        self.assertEqual(target["missed_approaches"], 0)
        self.assertAlmostEqual(target["first_detection_range"], 60, delta=2)
        # 60m 지점에서 가장 가까운 지점(20m 부근)까지 걸리는 시간을 직접 계산해 비교한다
        lap = 2 * math.pi * 80 / 10
        times = [k * 0.01 for k in range(int(lap * 100))]
        dist = [ranges.distance(CAMERA, ranges.position(MOTION, t)) for t in times]
        closest = min(range(len(dist)), key=dist.__getitem__)
        entered = next(i for i in range(closest, -1, -1) if dist[i] >= 60)
        self.assertAlmostEqual(target["warning_time"], times[closest] - times[entered], delta=0.5)
        near = summary["by_kind"]["fixed_wing"]["30~60m"]
        far = summary["by_kind"]["fixed_wing"]["100~150m"]
        self.assertEqual(near[0], near[1])                      # 가까운 구간은 전부 탐지
        self.assertEqual(far[0], 0)                             # 먼 구간은 전부 놓침
        self.assertLess(summary["direction_error_deg"]["p90"], 0.01)   # 박스가 정확하면 방향 오차도 없다

    def test_direction_error_grows_with_box_offset(self):
        camera = {**CAMERA, "pitch_up_deg": 0}
        objects = {"p": {"motion": {"type": "line", "start": [100, 0], "heading_deg": 0, "altitude": 1.5, "speed": 0}}}
        rows = [{"sim_time": 0, "tp": [{"name": "p", "box": [640, 470, 660, 490]}]}]   # 화면 중앙에서 오른쪽으로 10픽셀
        focal = 640 / math.tan(0.6)
        self.assertAlmostEqual(range_report.direction_errors(camera, objects, rows)[0],
                               math.degrees(math.atan(10 / focal)), places=4)

    def test_warning_time_runs_until_true_closest_point_even_after_leaving_view(self):
        """머리 위로 지나가는 표적은 화면 위로 벗어난 뒤에도 계속 다가온다. 경보 시간은 실제로 가장 가까워질 때까지다."""
        line = {"type": "line", "start": [600, 0], "heading_deg": 180, "altitude": 40, "speed": 20}   # 30초에 머리 위
        seq = []
        for k in range(200):
            t = k * 0.1
            p = ranges.position(line, t)
            if ranges.project(CAMERA, p) is None or not 0 <= ranges.project(CAMERA, p)[1] <= CAMERA["height"]:
                continue                                           # 화면 밖이면 기록에 없다
            seq.append((t, ranges.distance(CAMERA, p), t >= 10.0))  # 10초부터 탐지
        self.assertLess(seq[-1][0], 29)                             # 머리 위에 오기 전에 화면을 벗어난다
        naive = range_report.approaches(seq)[0]
        exact = range_report.approaches(seq, motion=line, camera=CAMERA)[0]
        self.assertAlmostEqual(exact["warning_time"], 20.0, delta=0.05)   # 10초에 탐지, 30초에 가장 가까움
        self.assertLess(naive["warning_time"], exact["warning_time"])
        self.assertAlmostEqual(exact["closest_range"], 38.5, delta=0.1)   # 고도 40m - 카메라 높이 1.5m

    def test_never_detected(self):
        with tempfile.TemporaryDirectory() as d:
            target = range_report.report(self.make_run(Path(d), detect_within=0))["targets"]["plane"]
        self.assertIsNone(target["limit_range"])
        self.assertIsNone(target["first_detection_range"])
        self.assertEqual(target["missed_approaches"], target["approaches"])

    def test_needs_sky_world_run(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "objects.json").write_text(json.dumps({"objects": [{"name": "car", "label": 1, "group": "vehicle"}],
                                                          "groups": {}}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                range_report.load_run(run)


if __name__ == "__main__":
    unittest.main()
