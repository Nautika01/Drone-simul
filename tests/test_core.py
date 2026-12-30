"""시뮬레이션 없이 돌릴 수 있는 테스트.

실행:  python3 -m unittest discover tests -v
코드를 고친 뒤에는 이 테스트부터 돌려서 판정·채점 규칙이 그대로인지 확인한다.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from analyze import by_size, table  # noqa: E402
from events import Rules, TrackAggregator, suppress_contained  # noqa: E402
from truth import TruthStats, iou, load_objects, match_frame  # noqa: E402

BOX = [0, 0, 10, 10]
OBJECTS = REPO / "config" / "objects.json"


def det(track_id, cls, conf, box=BOX):
    return {"track_id": track_id, "class": cls, "conf": conf, "box": box}


class EventRules(unittest.TestCase):
    def run_sequence(self):
        agg = TrackAggregator(Rules(timeout=3.0))
        closed, alerts = [], []
        for f in range(40):
            dets = [det(1, "car", 0.95 if f == 10 else 0.8),                 # 안정적인 차량
                    det(2, "truck" if f % 3 == 0 else "car", 0.55)]           # 종류가 바뀌는 약한 탐지
            if f in (5, 6):
                dets.append(det(3, "person", 0.3))                            # 스치고 사라짐
            if f < 20:
                dets.append(det(4, "person", 0.65 if f == 7 else 0.3))        # 한 번만 강함
            if f in (30, 31, 32):
                dets.append(det(5, "bus", 0.9))                               # 강하지만 너무 짧음
            closed += agg.update(f, f / 15, dets, payload_fn=lambda d, f=f: ("img", f))
            alerts += agg.take_alerts()
        closed += agg.update(60, 12.0, [])
        closed += agg.flush()
        return {e["track_id"]: e for e in closed}, alerts, agg

    def test_statuses_and_reasons(self):
        by_track, _, agg = self.run_sequence()
        self.assertEqual(by_track[1]["status"], "confirmed")
        self.assertEqual(by_track[1]["best_frame"], 10)
        self.assertEqual(by_track[1]["_payload"], ("img", 10))
        self.assertEqual(by_track[2]["status"], "review")
        self.assertEqual(set(by_track[2]["reasons"]), {"low_confidence", "class_conflict"})
        self.assertEqual(by_track[3]["status"], "noise")
        self.assertEqual(by_track[4]["reasons"], ["unstable_confidence"])
        self.assertEqual(by_track[5]["reasons"], ["short_track"])
        self.assertEqual(agg.active, 0)
        self.assertEqual(sorted(e["event_id"] for e in by_track.values()), [1, 2, 3, 4, 5])

    def test_alert_fires_early_and_once(self):
        by_track, alerts, _ = self.run_sequence()
        alerted = {a["track_id"]: a for a in alerts}
        # 1초 안에 10번 잡힌 물체만 알림이 나간다 (초당 15장)
        self.assertEqual(set(alerted), {1, 2, 4})
        self.assertEqual(len(alerts), 3)
        self.assertEqual(alerted[1]["level"], "confirmed")
        self.assertEqual(alerted[2]["level"], "review")
        self.assertEqual(alerted[1]["frame"], 9)                     # 10번째 프레임에서 바로
        self.assertAlmostEqual(alerted[1]["seconds_since_first_seen"], 0.6)
        # 알림은 이벤트가 닫히기 한참 전에 나간다
        self.assertLess(alerted[1]["sim_time"], by_track[1]["last_sim_time"])
        self.assertEqual(by_track[1]["alert_id"], alerted[1]["alert_id"])
        self.assertIsNone(by_track[3]["alert_id"])

    def test_no_alert_when_hits_are_spread_out(self):
        agg = TrackAggregator()
        for f in range(20):                                          # 1초에 한 번씩 20초
            agg.update(f, f * 1.0, [det(1, "car", 0.9)])
        self.assertEqual(agg.take_alerts(), [])
        for f in range(20, 30):                                      # 이어서 1초 안에 10번
            agg.update(f, 19 + (f - 19) / 15, [det(1, "car", 0.9)])
        self.assertEqual(len(agg.take_alerts()), 1)

    def test_truth_votes(self):
        agg = TrackAggregator(Rules())
        for f in range(6):
            agg.update(f, f * 0.2, [dict(det(1, "car", 0.9), truth="car_pickup"),
                                    dict(det(2, "person", 0.4), truth=None, fp_kind="duplicate")])
        events = {e["track_id"]: e for e in agg.flush()}
        self.assertEqual(events[1]["truth"]["verdict"], "true_positive")
        self.assertEqual(events[1]["truth"]["object"], "car_pickup")
        self.assertEqual(events[2]["truth"]["verdict"], "false_positive")
        self.assertEqual(events[2]["truth"]["kind"], "duplicate")

    def test_time_going_backwards_closes_tracks(self):
        agg = TrackAggregator()
        agg.update(1, 100.0, [det(9, "car", 0.9)])
        self.assertEqual(len(agg.update(2, 5.0, [det(9, "car", 0.9)])), 1)

    def test_suppress_contained(self):
        group = {"car": "vehicle", "truck": "vehicle", "person": "person"}.get
        full, upper = det(1, "person", 0.67, [100, 100, 140, 220]), det(3, "person", 0.27, [102, 100, 138, 150])
        car = det(2, "car", 0.59, [90, 150, 260, 230])
        kept = suppress_contained([full, upper, car], group, 0.9)
        self.assertEqual([d["track_id"] for d in kept], [1, 2])               # 상반신 중복만 제거
        # 안쪽 박스의 신뢰도가 더 높으면 남긴다
        strong_inner = dict(upper, conf=0.9)
        self.assertEqual(len(suppress_contained([full, strong_inner], group, 0.9)), 2)
        # 종류가 다르면(차량 안의 사람) 남긴다
        person_in_car = det(4, "person", 0.3, [120, 160, 150, 220])
        self.assertEqual(len(suppress_contained([car, person_in_car], group, 0.9)), 2)
        self.assertEqual(len(suppress_contained([full, upper], group, 0)), 2)  # 0 이면 끔


class Scoring(unittest.TestCase):
    def setUp(self):
        self.by_label, self.class_group = load_objects(OBJECTS)

    def test_iou(self):
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)
        self.assertEqual(iou([0, 0, 1, 1], [2, 2, 3, 3]), 0)

    def test_match_frame(self):
        gt = [{"label": 11, "box": [100, 100, 300, 200]},    # 해치백
              {"label": 12, "box": [500, 100, 700, 220]},    # 픽업
              {"label": 13, "box": [900, 100, 906, 104]},    # SUV: 너무 작음
              {"label": 21, "box": [400, 80, 440, 200]},     # 사람
              {"label": 99, "box": [0, 0, 50, 50]}]          # 모르는 라벨은 무시
        dets = [det(2, "truck", 0.5, [505, 95, 705, 225]),   # 픽업 정탐
                det(7, "car", 0.3, [510, 100, 690, 215]),    # 픽업 중복
                det(3, "person", 0.4, [110, 100, 290, 200]), # 해치백을 사람으로
                det(1, "person", 0.7, [402, 82, 441, 198]),  # 사람 정탐
                det(9, "car", 0.35, [1000, 500, 1100, 560])] # 배경
        r = match_frame(gt, dets, self.by_label, self.class_group)
        self.assertEqual(sorted(e["name"] for e in r["tp"]), ["car_pickup", "person_randy"])
        self.assertEqual([e["name"] for e in r["fn"]], ["car_hatchback"])
        self.assertEqual([e["name"] for e in r["small"]], ["car_suv"])
        self.assertEqual({e["track_id"]: e["kind"] for e in r["fp"]},
                         {7: "duplicate", 3: "wrong_class", 9: "background"})
        self.assertEqual({e["det"] for e in r["tp"]}, {0, 3})

        stats = TruthStats(self.by_label)
        stats.add(r)
        stats.add(match_frame(gt, [], self.by_label, self.class_group))
        self.assertEqual((stats.visible["car_pickup"], stats.detected["car_pickup"]), (2, 1))
        self.assertEqual(stats.visible["car_suv"], 0)
        self.assertIn("car_hatchback", stats.summary())

    def test_threshold_table_and_sizes(self):
        rows = [{"tp": [{"name": "a", "conf": 0.9, "gt_box": [0, 0, 200, 200]},
                        {"name": "b", "conf": 0.4, "gt_box": [0, 0, 20, 20]}],
                 "fn": [{"name": "c", "box": [0, 0, 50, 50]}],
                 "fp": [{"class": "car", "conf": 0.3, "kind": "background"}], "small": []}]
        low, high = table(rows, [0.25, 0.5])
        self.assertEqual((low["tp"], low["fp"], low["fn"]), (2, 1, 1))
        self.assertEqual((high["tp"], high["fp"], high["fn"]), (1, 0, 2))     # 기준 미달 정탐은 미탐이 된다
        sizes = {b["size"].split(" ")[0]: (b["detected"], b["seen"]) for b in by_size(rows)}
        self.assertEqual(sizes, {"작음": (1, 1), "중간": (0, 1), "큼": (1, 1)})


class Tools(unittest.TestCase):
    def test_route_waypoints(self):
        from fly_route import build_waypoints, latlon_to_offset, offset_to_latlon
        route = json.loads((REPO / "config" / "route.json").read_text(encoding="utf-8"))
        points = build_waypoints(route)
        self.assertGreater(len(points), 10)
        cx, cy = route["look_at"]
        for p in points:
            self.assertGreaterEqual(p["alt"], 2.0)
            self.assertTrue(0 <= p["yaw"] < 360)
        west = next(p for p in points if abs(p["north"] - cy) < 0.1 and p["east"] < cx - 5)
        self.assertAlmostEqual(west["yaw"], 90.0, places=3)                   # 서쪽에 있으면 동쪽을 본다
        lat, lon = offset_to_latlon(47.397971, 8.546164, 12.0, -4.0)
        east, north = latlon_to_offset(47.397971, 8.546164, lat, lon)
        self.assertAlmostEqual(east, 12.0, places=5)
        self.assertAlmostEqual(north, -4.0, places=5)

    def test_route_keeps_clear_of_objects(self):
        """기본 경로가 기본 배치의 나무와 너무 가깝지 않은지 (수평 4m 이상)."""
        import math
        from fly_route import build_waypoints
        points = build_waypoints(json.loads((REPO / "config" / "route.json").read_text(encoding="utf-8")))
        path = [{"east": 0.0, "north": 0.0}] + points + [{"east": 0.0, "north": 0.0}]
        for config in ("objects.json", "objects_b.json"):
            objects = json.loads((REPO / "config" / config).read_text(encoding="utf-8"))["objects"]
            for obj in (o for o in objects if o["name"].startswith("tree")):
                ox, oy = (float(v) for v in obj["pose"].split()[:2])
                for a, b in zip(path, path[1:]):
                    ax, ay, bx, by = a["east"], a["north"], b["east"], b["north"]
                    t = max(0, min(1, ((ox - ax) * (bx - ax) + (oy - ay) * (by - ay))
                                   / max(1e-9, (bx - ax) ** 2 + (by - ay) ** 2)))
                    gap = math.hypot(ox - (ax + t * (bx - ax)), oy - (ay + t * (by - ay)))
                    self.assertGreater(gap, 4.0, f"{config} {obj['name']}")

    def test_gt_sensor_add_and_remove(self):
        import gt_sensor
        original = ('<sdf><model name="mono_cam"><link name="camera_link">\n'
                    '      <sensor name="camera" type="camera">\n        <pose>0 0 0 0 0 0</pose>\n'
                    '        <camera><horizontal_fov>1.74</horizontal_fov>'
                    '<image><width>1280</width><height>960</height></image>'
                    '<clip><near>0.1</near><far>3000</far></clip></camera>\n'
                    '        <update_rate>30</update_rate>\n      </sensor>\n</link></model></sdf>\n')
        added = gt_sensor.add(original, 10)
        self.assertIn('type="boundingbox_camera"', added)
        self.assertIn("<width>1280</width>\n            <height>960</height>", added)
        self.assertEqual(gt_sensor.add(gt_sensor.remove(added), 10), added)   # 여러 번 해도 같다
        self.assertEqual(gt_sensor.remove(added), original)                  # 제거하면 원본 그대로

    def test_make_world(self):
        import make_world
        for config in ("objects.json", "objects_b.json"):
            xml = make_world.fuel_xml(json.loads((REPO / "config" / config).read_text(encoding="utf-8")))
            self.assertEqual(xml.count("<include>"), xml.count("</include>"))
            self.assertIn("gz-sim-label-system", xml)
        with self.assertRaises(SystemExit):                                   # 라벨 중복은 거부
            make_world.fuel_xml({"fuel_base": "x", "objects": [
                {"name": "a", "model": "m", "pose": "0 0 0 0 0 0", "label": 5},
                {"name": "b", "model": "m", "pose": "0 0 0 0 0 0", "label": 5}]})

    def test_camera_helpers(self):
        import numpy as np
        from gz_camera import GtBoxes, image_to_bgr
        ns = types.SimpleNamespace
        red = np.zeros((4, 6, 3), np.uint8)
        red[..., 0] = 255
        out = image_to_bgr(ns(height=4, width=6, data=red.tobytes(), pixel_format_type=3, step=18))
        self.assertTrue((out[..., 2] == 255).all() and (out[..., 0] == 0).all())   # RGB -> BGR

        gt = object.__new__(GtBoxes)
        gt._lock, gt._items, gt._keep, gt.received = threading.Lock(), [], 5, 0

        def msg(t, boxes):
            return ns(header=ns(stamp=ns(sec=int(t), nsec=int(round((t - int(t)) * 1e9)))),
                      annotated_box=[ns(label=label, box=ns(min_corner=ns(x=a, y=b), max_corner=ns(x=c, y=d)))
                                     for label, (a, b, c, d) in boxes])
        for i in range(8):
            gt._on_boxes(msg(10 + i * 0.1, [(11, (1.0, 2.0, 3.0, 4.0))]))
        self.assertEqual(len(gt._items), 5)
        boxes, dt = gt.nearest(10.71, 0.02)
        self.assertEqual(boxes, [{"label": 11, "box": [1.0, 2.0, 3.0, 4.0]}])
        self.assertLess(dt, 0.02)
        self.assertIsNone(gt.nearest(10.75, 0.02)[0])                          # 0.05초 차이는 채점 제외

    def test_dataset_writer(self):
        import numpy as np
        from dataset import DatasetWriter
        by_label, _ = load_objects(OBJECTS)
        frame = np.zeros((960, 1280, 3), np.uint8)
        gt = [{"label": 12, "box": [320.0, 240.0, 640.0, 480.0]}, {"label": 21, "box": [10, 10, 14, 14]}]
        with tempfile.TemporaryDirectory() as tmp:
            writer = DatasetWriter(tmp, ["vehicle", "person"], "run1", interval=0.5)
            self.assertTrue(writer.maybe_save(frame, 1.0, 1, gt, 0.0, by_label))
            self.assertFalse(writer.maybe_save(frame, 1.2, 2, gt, 0.0, by_label))   # 간격 미달
            self.assertFalse(writer.maybe_save(frame, 2.0, 3, gt, 0.05, by_label))  # 시각 불일치
            self.assertTrue(writer.maybe_save(frame, 45.0, 4, gt, 0.0, by_label))   # 40~50초 구간은 val
            self.assertEqual(writer.saved, {"train": 1, "val": 1})
            label = (Path(tmp) / "labels" / "train" / "run1_000001.txt").read_text().split()
            self.assertEqual(label[0], "0")                                       # vehicle, 작은 사람 박스는 제외
            self.assertEqual([round(float(v), 3) for v in label[1:]], [0.375, 0.375, 0.25, 0.25])
            self.assertIn("0: vehicle", (Path(tmp) / "data.yaml").read_text())

    def test_dataset_writer_keeps_thin_objects(self):
        """옆에서 본 비행기처럼 가늘게 보이는 물체도 라벨에 남아야 한다 (빠지면 '보이는데 정답 없는' 사진이 된다)."""
        import numpy as np
        from dataset import DatasetWriter
        by_label, _ = load_objects(OBJECTS)
        frame = np.zeros((960, 1280, 3), np.uint8)
        gt = [{"label": 12, "box": [100, 100, 130, 105]},     # 30x5: 가늘지만 분명히 보인다 -> 남긴다
              {"label": 12, "box": [300, 300, 304, 304]},     # 4x4: 너무 작다 -> 뺀다
              {"label": 12, "box": [0, 500, 1.5, 560]}]       # 1.5x60: 화면 가장자리에 걸린 조각 -> 뺀다
        with tempfile.TemporaryDirectory() as tmp:
            writer = DatasetWriter(tmp, ["vehicle", "person"], "run1", interval=0.5)
            writer.maybe_save(frame, 1.0, 1, gt, 0.0, by_label)
            lines = (Path(tmp) / "labels" / "train" / "run1_000001.txt").read_text().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertAlmostEqual(float(lines[0].split()[3]), 30 / 1280, places=5)


class WideTrackerTest(unittest.TestCase):
    def ids(self, box_grow):
        try:
            import numpy as np
            import yaml
            from ultralytics.engine.results import Boxes
            from tracking import WideBOTSORT
        except ImportError as e:
            self.skipTest(str(e))
        cfg = yaml.safe_load((REPO / "config" / "tracker.yaml").read_text(encoding="utf-8"))
        tracker = WideBOTSORT(types.SimpleNamespace(**{**cfg, "box_grow": box_grow, "gmc_method": "none"}))
        found = []
        for f in range(20):                                          # 20px 물체가 한 장에 16px 씩 이동
            x = 100 + 16 * f
            seen = [[x, 50, x + 20, 70, 0.8, 0]] if f else np.zeros((0, 6))   # 첫 장면에는 없다
            boxes = Boxes(np.array(seen, dtype=np.float32), (480, 960))
            found += [int(row[4]) for row in tracker.update(boxes, None)]
        return found

    def test_small_fast_object_keeps_one_id(self):
        self.assertLessEqual(len(self.ids(1.0)), 1)                  # 키우지 않으면 이어지지 않는다
        kept = self.ids(3.0)
        self.assertGreaterEqual(len(kept), 18)
        self.assertEqual(len(set(kept)), 1)


if __name__ == "__main__":
    unittest.main()
