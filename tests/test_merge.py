"""데이터셋 합치기 테스트."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "data"))

import merge  # noqa: E402


def fake(root: Path, name: str, names: list[str], train: int, val: int) -> None:
    base = root / name
    for split, n in (("train", train), ("val", val)):
        (base / "images" / split).mkdir(parents=True)
        (base / "labels" / split).mkdir(parents=True)
        for i in range(n):
            (base / "images" / split / f"{name}_{i}.jpg").write_bytes(b"x")
            (base / "labels" / split / f"{name}_{i}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    (base / "data.yaml").write_text("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))


class Merge(unittest.TestCase):
    def test_lists_images_from_all_sources_and_validates_on_first(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake(root, "real", ["fixed_wing", "multirotor"], 30, 6)
            fake(root, "sim", ["fixed_wing", "multirotor"], 50, 9)
            summary = merge.merge(root, "both", ["real", "sim"], ["real"], {"sim": 20})
            self.assertEqual(summary["counts"], {"real": {"train": 30, "val": 6}, "sim": {"train": 20}})
            train = (root / "both" / "train.txt").read_text().split()
            self.assertEqual(len(train), 50)
            self.assertTrue(all(Path(p).is_file() and Path(p).is_absolute() for p in train))
            val = (root / "both" / "val.txt").read_text().split()
            self.assertTrue(all("/real/images/val/" in p for p in val))      # 검증은 실제 사진만
            text = (root / "both" / "data.yaml").read_text()
            self.assertIn("train: train.txt", text)
            self.assertIn("1: multirotor", text)
            # 같은 시드면 같은 표본
            again = merge.merge(root, "both2", ["real", "sim"], ["real"], {"sim": 20})
            self.assertEqual(again["counts"], summary["counts"])
            self.assertEqual((root / "both2" / "train.txt").read_text(), (root / "both" / "train.txt").read_text())

    def test_refuses_mismatched_classes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake(root, "real", ["fixed_wing", "multirotor"], 5, 2)
            fake(root, "sim3", ["fixed_wing", "multirotor", "vtol"], 5, 2)
            fake(root, "swapped", ["multirotor", "fixed_wing"], 5, 2)
            for other in ("sim3", "swapped"):
                with self.assertRaises(SystemExit):
                    merge.merge(root, "bad", ["real", other], ["real"], {})

    def test_needs_validation_images(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake(root, "real", ["a"], 5, 0)
            with self.assertRaises(SystemExit):
                merge.merge(root, "x", ["real"], ["real"], {})


if __name__ == "__main__":
    unittest.main()
