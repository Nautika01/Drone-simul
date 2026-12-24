"""학습 곡선 해석과 시험용 채점 보조 기능 테스트 (모델 없이 실행).

실행:  python3 -m unittest discover tests -v
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from evaluate import no_target_images, show_confusion  # noqa: E402
from train import read_curve  # noqa: E402


def curve(train, val, score, epochs):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "results.csv"
        head = "epoch,  train/box_loss,train/cls_loss,metrics/mAP50-95(B),val/box_loss,val/cls_loss\n"   # 이름 앞 공백도 읽는다
        path.write_text(head + "".join(f"{i + 1},{t / 2},{t / 2},{s},{v / 2},{v / 2}\n"
                                       for i, (t, v, s) in enumerate(zip(train, val, score))), encoding="utf-8")
        return " ".join(read_curve(path, epochs))


class Curve(unittest.TestCase):
    def test_overfitting(self):
        text = curve([4, 3, 2, 1], [4, 3, 3.5, 4], [.2, .5, .4, .3], 4)
        self.assertIn("2번째 epoch (mAP50-95 0.500", text)
        self.assertIn("과적합 의심", text)

    def test_still_improving(self):
        text = curve([4, 3, 2, 1], [4, 3, 2, 1], [.2, .3, .4, .5], 4)
        self.assertIn("--epochs 를 늘리면", text)
        self.assertNotIn("과적합", text)

    def test_stopped_early(self):
        self.assertNotIn("--epochs", curve([4, 3, 2], [4, 3, 3], [.2, .5, .4], 30))


class Evaluate(unittest.TestCase):
    NAMES = {0: "multirotor", 1: "fixed_wing", 2: "bird"}

    def test_confusion_reads_columns_as_truth(self):
        matrix = [[8, 0, 3, 5], [1, 0, 0, 0], [0, 0, 6, 2], [1, 0, 1, 0]]    # 행=예측, 열=정답, 마지막=없음
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            show_confusion(matrix, self.NAMES)
        text = out.getvalue()
        self.assertIn("bird           10개 중 맞힘 6 (60%), multirotor(으)로 잘못 봄 3, 놓침 1 (10%)", text)
        self.assertIn("multirotor 5, fixed_wing 0, bird 2", text)
        self.assertNotIn("fixed_wing     0개", text)      # 시험용에 없는 클래스는 건너뛴다

    def test_no_target_skips_photos_with_targets(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "manifest.csv").write_text(
                "output_file,classes\na.jpg,manned_aircraft\nb.jpg,bird manned_aircraft\nc.jpg,\n", encoding="utf-8-sig")
            self.assertEqual([p.name for p in no_target_images(Path(d), self.NAMES)], ["a.jpg", "c.jpg"])


if __name__ == "__main__":
    unittest.main()
