"""팀 전달용 묶음(data/package.py) 테스트."""

from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "data"))

import package  # noqa: E402


class Package(unittest.TestCase):
    def dataset(self, tmp: Path) -> Path:
        root = tmp / "set_v2"
        rows = [("drone-tbxzo", "train", "a.b.jpg", "0 0.5 0.5 0.2 0.1\n"), ("drone-tbxzo", "val", "c.jpg", "1 0.5 0.5 0.2 0.1\n"),
                ("fpv-drone-dataset", "test", "d.jpg", ""), ("drone-dqeaq", "test", "e.png", "1 0.5 0.5 0.2 0.1\n")]
        lines = ["source,original_file,status,reason,split,group,output_file,width,height,boxes,classes"]
        for source, split, name, label in rows:
            (root / "images" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)
            (root / "images" / split / name).write_bytes(b"image")
            (root / "labels" / split / (Path(name).stem + ".txt")).write_text(label)
            lines.append(f"{source},{name},keep,,{split},,{name},1,1,1,")
        lines.append("drone-tbxzo,z.jpg,drop,near_duplicate,,,,1,1,1,")
        (root / "manifest.csv").write_text("\n".join(lines), encoding="utf-8-sig")
        (root / "data.yaml").write_text("path: /home/someone/set\nnames:\n  0: fixed_wing\n  1: multirotor\n")
        (root / "labels" / "train.cache").write_bytes(b"x")
        return root

    def test_zip_is_portable_and_complete(self):
        with tempfile.TemporaryDirectory() as d:
            target = package.build(self.dataset(Path(d)), Path(d) / "out")
            with zipfile.ZipFile(target) as zf:
                names = set(zf.namelist())
                config = yaml.safe_load(zf.read("set_v2/data.yaml"))
                self.assertNotIn("path", config)                      # 절대 경로가 남아 있으면 다른 PC 에서 안 열린다
                self.assertEqual(config["names"], {0: "fixed_wing", 1: "multirotor"})
                self.assertIn("set_v2/labels/train/a.b.txt", names)
                self.assertFalse(any(n.endswith(".cache") for n in names))
                self.assertEqual(zf.read("set_v2/external_test.txt").decode(), "./images/test/e.png\n")
                self.assertIn("https://universe.roboflow.com/", zf.read("set_v2/README.md").decode())
            self.assertFalse(list((Path(d) / "out").glob("*.part")))

    def test_broken_dataset_is_refused(self):
        for damage in (lambda r: (r / "images/train/a.b.jpg").unlink(), lambda r: (r / "labels/val/c.txt").unlink(),
                       lambda r: (r / "labels/val/c.txt").write_text("5 0.5 0.5 0.1 0.1\n"),
                       lambda r: (r / "images/test/extra.jpg").write_bytes(b"x")):
            with tempfile.TemporaryDirectory() as d:
                root = self.dataset(Path(d))
                damage(root)
                with self.assertRaises(SystemExit):
                    package.build(root, Path(d) / "out")
                self.assertFalse((Path(d) / "out" / "set_v2.zip").exists())


if __name__ == "__main__":
    unittest.main()
