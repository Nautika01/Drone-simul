"""정답을 기다릴지 말지 판단하는 로직 테스트 (Gazebo 없이 실행)."""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from gz_camera import GtBoxes  # noqa: E402


def boxes_with(stamps: list[float]) -> GtBoxes:
    gt = GtBoxes.__new__(GtBoxes)          # Gazebo 연결 없이 내부 상태만 채운다
    gt._lock, gt._items = threading.Lock(), [(s, []) for s in stamps]
    return gt


class TruthWait(unittest.TestCase):
    def test_period_is_estimated_even_when_some_are_skipped(self):
        self.assertIsNone(boxes_with([1.0, 1.1]).period())
        self.assertAlmostEqual(boxes_with([1.0, 1.1, 1.2, 1.3, 1.4]).period(), 0.1)
        self.assertAlmostEqual(boxes_with([1.0, 1.1, 1.3, 1.4, 1.5, 1.6]).period(), 0.1)   # 하나 건너뛰어도

    def test_frames_between_truth_stamps_are_not_waited_for(self):
        gt = boxes_with([round(1.0 + 0.1 * k, 3) for k in range(10)])       # 정답은 0.1초마다, 마지막이 1.9
        self.assertTrue(gt.expects(2.0, 0.02))        # 다음 정답 시각 -> 기다릴 가치가 있다
        self.assertTrue(gt.expects(2.3, 0.02))
        self.assertFalse(gt.expects(2.033, 0.02))     # 카메라만 찍은 사이 프레임 -> 기다려도 안 온다
        self.assertFalse(gt.expects(2.067, 0.02))
        self.assertTrue(boxes_with([1.0]).expects(1.033, 0.02))   # 간격을 모르면 일단 기다린다

    def test_wait_returns_at_once_when_nothing_can_arrive(self):
        import time
        gt = boxes_with([round(1.0 + 0.1 * k, 3) for k in range(10)])
        start = time.time()
        found, _ = gt.wait_nearest(2.033, 0.02, max_wait=2.0)
        self.assertIsNone(found)
        self.assertLess(time.time() - start, 0.2)
        found, dt = gt.wait_nearest(1.9, 0.02, max_wait=2.0)      # 이미 도착한 것은 바로 돌려준다
        self.assertEqual(found, [])
        self.assertAlmostEqual(dt, 0)

    def test_layout_can_reuse_a_generated_layout_as_base(self):
        import json
        import make_layout
        base = json.loads((REPO / "config" / "objects.json").read_text(encoding="utf-8"))
        route = json.loads((REPO / "config" / "route.json").read_text(encoding="utf-8"))
        first = make_layout.generate(base, route, 1, buildings=3)
        again = make_layout.generate(first, route, 2, buildings=2)          # 건물(도형)이 섞인 배치를 기준으로
        self.assertEqual(sum(1 for o in again["objects"] if o.get("shape")), 2)
        self.assertEqual(sum(1 for o in again["objects"] if o.get("group")),
                         sum(1 for o in base["objects"] if o.get("group")))


if __name__ == "__main__":
    unittest.main()
