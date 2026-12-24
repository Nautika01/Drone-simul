"""데이터 정제 도구(data/prepare.py) 테스트.

중복, 영상 프레임, 잘못된 라벨, 대응 안 되는 클래스가 섞인 가짜 데이터셋을 만들어
각 단계가 의도대로 걸러내는지 확인한다.

실행:  python3 -m unittest discover tests -v
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import types
import unittest
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "data"))

import prepare  # noqa: E402


def picture(seed: int, size=(480, 640)) -> np.ndarray:
    """서로 뚜렷이 다른 이미지: 무작위 색 배경 + 큰 도형 여러 개."""
    rng = np.random.default_rng(seed)
    h, w = size
    image = np.full((h, w, 3), rng.integers(0, 255, 3), np.uint8)
    for _ in range(12):
        x1, y1 = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
        x2, y2 = x1 + int(rng.integers(40, w // 2)), y1 + int(rng.integers(40, h // 2))
        cv2.rectangle(image, (x1, y1), (x2, y2), [int(v) for v in rng.integers(0, 255, 3)], -1)
    return image


def add(root: Path, split: str, name: str, image: np.ndarray, label: str | None, ext=".jpg") -> Path:
    (root / split / "images").mkdir(parents=True, exist_ok=True)
    (root / split / "labels").mkdir(parents=True, exist_ok=True)
    path = root / split / "images" / (name + ext)
    cv2.imwrite(str(path), image)
    if label is not None:
        (root / split / "labels" / (name + ".txt")).write_text(label, encoding="utf-8")
    return path


def data_yaml(root: Path, project: str, names: list[str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(
        f"train: ../train/images\nval: ../valid/images\nnc: {len(names)}\nnames: {json.dumps(names)}\n"
        f"roboflow:\n  workspace: w\n  project: {project}\n  version: 1\n  license: CC BY 4.0\n"
        f"  url: https://universe.roboflow.com/w/{project}/dataset/1\n", encoding="utf-8")


BOX = "0.5 0.5 0.3 0.2\n"


class PrepareEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        zips = cls.tmp / "zips"
        zips.mkdir()

        # --- 주력: 3클래스, 여러 가지 문제를 섞어 둔다
        main = cls.tmp / "build" / "main"
        data_yaml(main, "drone-tbxzo", ["Fixed-Wing-Drones", "Fixed-Wing-Hybrid-VTOL-Drone", "Multi-Rotor-Drone"])
        for i in range(30):
            split = ("train", "valid", "test")[i % 3]
            add(main, split, f"img{i:03d}_jpg.rf.{i:08x}", picture(i), f"{i % 3} 0.5 0.5 0.3 0.2\n")
        base = picture(0)
        shutil.copy2(main / "train" / "images" / "img000_jpg.rf.00000000.jpg",
                     main / "train" / "images" / "copy_of_img000_jpg.rf.aaaa.jpg")           # 완전 중복
        (main / "train" / "labels" / "copy_of_img000_jpg.rf.aaaa.txt").write_text("0 " + BOX)
        add(main, "valid", "resized_img000_jpg.rf.bbbb", cv2.resize(base, (320, 240)), "0 " + BOX)  # 비슷한 이미지
        add(main, "train", "zero_area_jpg.rf.dddd", picture(101), "0 0.5 0.5 0.0 0.2\n1 " + BOX)  # 넓이 0 + 정상
        add(main, "train", "polygon_jpg.rf.eeee", picture(102), "2 0.2 0.2 0.6 0.2 0.6 0.5 0.2 0.5\n")  # 다각형
        add(main, "train", "no_label_jpg.rf.ffff", picture(103), None)                        # 라벨 파일 없음
        add(main, "train", "tiny_jpg.rf.1111", picture(104), "0 0.5 0.5 0.004 0.004\n")       # 너무 작은 박스
        (main / "train" / "images" / "broken_jpg.rf.3333.jpg").write_bytes(b"not an image")   # 깨진 파일
        (main / "train" / "labels" / "broken_jpg.rf.3333.txt").write_text("0 " + BOX)
        with zipfile.ZipFile(zips / "Drone.v1i.yolov8.zip", "w") as zf:                        # zip 으로 넣는다
            for f in main.rglob("*"):
                if f.is_file():
                    zf.write(f, f.relative_to(main))

        # --- FPV: 영상 두 개에서 뽑은 프레임. 프레임마다 장면이 조금씩 달라진다
        fpv = zips / "fpv_unzipped"
        data_yaml(fpv, "fpv-drone-dataset", ["Drone"])
        for video, seed in (("clipA", 200), ("clipB", 300)):
            for frame in range(50):
                add(fpv, "train", f"{video}_mp4-{frame:04d}_jpg.rf.{frame:04x}", picture(seed + frame), "0 " + BOX)
        shutil.copy2(main / "valid" / "images" / "img001_jpg.rf.00000001.jpg",
                     fpv / "train" / "images" / "stolen_jpg.rf.9999.jpg")                     # 다른 출처와 중복
        (fpv / "train" / "labels" / "stolen_jpg.rf.9999.txt").write_text("0 " + BOX)

        add(fpv, "train", "bad_class_jpg.rf.cccc", picture(100), "7 " + BOX)                  # 없는 클래스 번호
        add(fpv, "train", "background_jpg.rf.2222", picture(105), "")                         # 배경(빈 라벨)

        # --- Letspro: 외부 시험용. Single-Rotor 는 버리는 클래스
        lets = zips / "letspro_unzipped"
        data_yaml(lets, "drone-dqeaq", ["Fixed-wing drone", "Hexacopter drone", "Quadcopter drone", "Single-Rotor drone"])
        for i in range(8):
            add(lets, "train", f"lp{i}_jpg.rf.{i:04x}", picture(430 + i), f"{i % 4} 0.5 0.5 0.4 0.4\n")

        # --- 설정에 없는 데이터셋: 규칙으로만 대응한다
        other = zips / "mystery_unzipped"
        data_yaml(other, "mystery-set", ["bird", "aeroplane"])
        add(other, "train", "m0_jpg.rf.0", picture(500), "0 " + BOX)             # 새: 대응 없음
        add(other, "train", "m1_jpg.rf.1", picture(501), "1 " + BOX)             # 비행기: 규칙으로 고정익
        add(other, "train", "m2_jpg.rf.2", picture(502), "1 " + BOX + "0 0.2 0.2 0.1 0.1\n")  # 섞여 있음

        cls.out = cls.tmp / "out"
        cls.args = types.SimpleNamespace(
            zips=[str(zips)], out=str(cls.out), raw=str(cls.tmp / "raw"), config=str(prepare.CONFIG),
            near_dup=5, max_per_video=20, scene=10, max_scene=200, min_box=6.0, val=0.15, test=0.15,
            review_samples=12, seed=0)
        cls.summary = prepare.run(cls.args)
        with (cls.out / "manifest.csv").open(encoding="utf-8-sig") as f:
            cls.rows = list(csv.DictReader(f))
        cls.by_file = {r["original_file"]: r for r in cls.rows}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def status(self, prefix: str) -> tuple[str, str]:
        row = next(r for name, r in self.by_file.items() if name.startswith(prefix))
        return row["status"], row["reason"]

    def test_format_problems_are_caught(self):
        self.assertEqual(self.status("no_label"), ("drop", "label_file_missing"))
        self.assertEqual(self.status("tiny"), ("drop", "only_tiny_boxes"))
        self.assertNotIn("broken_jpg.rf.3333.jpg", self.by_file)             # 깨진 파일은 읽는 단계에서 빠진다
        self.assertEqual(self.status("bad_class")[0], "keep")                # 잘못된 줄만 빠지고 배경으로 남는다
        self.assertEqual(self.by_file["bad_class_jpg.rf.cccc.jpg"]["boxes"], "0")
        self.assertEqual(self.by_file["zero_area_jpg.rf.dddd.jpg"]["boxes"], "1")
        self.assertEqual(self.by_file["polygon_jpg.rf.eeee.jpg"]["classes"], "multirotor")
        self.assertEqual(self.status("background"), ("keep", ""))
        report = (self.out / "report.md").read_text(encoding="utf-8")
        for word in ("unreadable_image 1", "class_id_out_of_range 1", "zero_area_box 1", "polygon_converted 1"):
            self.assertIn(word, report)

    def test_duplicates_are_removed(self):
        # 완전히 같은 두 파일 중 하나만 남는다 (어느 쪽이 남는지는 중요하지 않다)
        pair = sorted([self.status("copy_of_img000"), self.status("img000_jpg")])
        self.assertEqual(pair, [("drop", "exact_duplicate"), ("keep", "")])
        self.assertEqual(self.status("resized_img000"), ("drop", "near_duplicate"))   # 해상도가 낮은 쪽이 빠진다
        # 다른 출처에 있는 같은 이미지는 우선순위가 낮은 쪽이 빠진다
        self.assertEqual(self.status("stolen"), ("drop", "exact_duplicate"))
        self.assertEqual(self.status("img001_jpg"), ("keep", ""))

    def test_video_frames_are_thinned_and_kept_together(self):
        for video in ("clipA", "clipB"):
            frames = [r for name, r in self.by_file.items() if name.startswith(video)]
            kept = [r for r in frames if r["status"] == "keep"]
            self.assertEqual(len(frames), 50)
            self.assertEqual(len(kept), 20)                                   # 영상당 최대 20장
            self.assertEqual(len({r["split"] for r in kept}), 1)              # 한 영상은 한쪽에만
            self.assertEqual(Counter(r["reason"] for r in frames)["video_frame_thinned"], 30)

    def test_class_mapping(self):
        report = (self.out / "report.md").read_text(encoding="utf-8")
        self.assertIn("| drone-tbxzo | Fixed-Wing-Hybrid-VTOL-Drone | vtol | 규칙 |", report)
        self.assertIn("| drone-tbxzo | Fixed-Wing-Drones | fixed_wing | 규칙 |", report)
        self.assertIn("| fpv-drone-dataset | Drone | multirotor | 지정 |", report)
        self.assertIn("| drone-dqeaq | Single-Rotor drone | **버림** | 지정 |", report)
        self.assertIn("| mystery-set | bird | **버림** | 대응 없음 |", report)
        self.assertEqual(self.status("m0_"), ("drop", "only_unmapped_classes"))
        self.assertEqual(self.status("m1_"), ("keep", ""))
        self.assertEqual(self.status("m2_"), ("drop", "contains_unmapped_class"))   # 라벨 없는 물체가 남으면 안 된다
        self.assertEqual(self.by_file["m1_jpg.rf.1.jpg"]["classes"], "fixed_wing")

    def test_test_role_source_goes_entirely_to_test(self):
        lets = [r for r in self.rows if r["source"] == "drone-dqeaq"]
        kept = [r for r in lets if r["status"] == "keep"]
        self.assertEqual(len(lets), 8)
        self.assertEqual(len(kept), 6)                                        # Single-Rotor 2장 제외
        self.assertEqual({r["split"] for r in kept}, {"test"})

    def test_output_dataset_is_consistent(self):
        kept = [r for r in self.rows if r["status"] == "keep"]
        self.assertEqual(self.summary["kept"], len(kept))
        self.assertEqual(self.summary["received"], len(self.rows))
        for r in kept:
            image = self.out / "images" / r["split"] / r["output_file"]
            label = self.out / "labels" / r["split"] / (Path(r["output_file"]).stem + ".txt")
            self.assertTrue(image.is_file() and label.is_file(), r["output_file"])
            for line in label.read_text().splitlines():
                cls, *xywh = line.split()
                self.assertIn(int(cls), (0, 1, 2))
                self.assertTrue(all(0 <= float(v) <= 1 for v in xywh))
        n_images = sum(1 for _ in (self.out / "images").rglob("*.jpg"))
        self.assertEqual(n_images, len(kept))
        self.assertEqual(len({r["output_file"] for r in kept}), len(kept))    # 이름 충돌 없음
        yaml_text = (self.out / "data.yaml").read_text()
        self.assertIn("0: fixed_wing", yaml_text)
        self.assertIn("2: vtol", yaml_text)
        self.assertTrue(any((self.out / "review").glob("drone-tbxzo__vtol.jpg")))
        self.assertEqual(self.summary["similar_to_train"], {"val": 0, "test": 0})

    def test_rerun_gives_same_split(self):
        before = {r["original_file"]: (r["status"], r["split"]) for r in self.rows}
        prepare.run(self.args)
        with (self.out / "manifest.csv").open(encoding="utf-8-sig") as f:
            after = {r["original_file"]: (r["status"], r["split"]) for r in csv.DictReader(f)}
        self.assertEqual(before, after)


class FlipsAndSchemes(unittest.TestCase):
    """증강본을 원본처럼 올린 데이터셋과 2종 분류 체계."""

    def build(self, tmp: Path) -> Path:
        zips = tmp / "zips"
        root = zips / "main_unzipped"
        data_yaml(root, "drone-tbxzo-abcde", ["Fixed-Wing-Drone", "Fixed-wing-hybrid-VTOL-Drone", "Multi-Rotor-Drone"])
        rng = np.random.default_rng(0)
        for i in range(6):
            image = picture(700 + i)
            add(root, "train", f"orig{i}_jpg.rf.{i:04x}", image, f"{i % 3} " + BOX)
            noisy = image.copy()                                             # 잡음 섞은 사본을 뒤집고 돌려서 저장
            dots = rng.random(noisy.shape[:2]) < 0.01
            noisy[dots] = 255
            add(root, "train", f"flip{i}_jpg.rf.{i:04x}", cv2.flip(noisy, 1), f"{i % 3} " + BOX)
            add(root, "valid", f"turn{i}_jpg.rf.{i:04x}", cv2.rotate(noisy, cv2.ROTATE_90_CLOCKWISE), f"{i % 3} " + BOX)
            add(root, "test", f"gray{i}_jpg.rf.{i:04x}",
                cv2.cvtColor(cv2.cvtColor(cv2.flip(noisy, 0), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR), f"{i % 3} " + BOX)
        return zips

    def args(self, tmp: Path, zips: Path, **extra):
        base = dict(zips=[str(zips)], out=str(tmp / "out"), raw=str(tmp / "raw"), config=str(prepare.CONFIG),
                    near_dup=5, max_per_video=20, scene=10, max_scene=200, min_box=6.0, val=0.15, test=0.15,
                    review_samples=12, seed=0)
        return types.SimpleNamespace(**(base | extra))

    def test_flipped_and_rotated_copies_are_removed(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            summary = prepare.run(self.args(tmp, self.build(tmp)))
            self.assertEqual(summary["kept"], 6)
            self.assertEqual(summary["dropped"].get("flipped_duplicate"), 18)
            self.assertEqual(summary["similar_to_train"], {"val": 0, "test": 0})
            self.assertIn("뒤집기·회전 사본", (tmp / "out" / "report.md").read_text(encoding="utf-8"))

    def test_keep_flips_turns_it_off(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            summary = prepare.run(self.args(tmp, self.build(tmp), keep_flips=True))
            self.assertEqual(summary["kept"], 24)
            self.assertNotIn("flipped_duplicate", summary["dropped"])

    def test_two_class_scheme_merges_vtol_into_fixed_wing(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            prepare.run(self.args(tmp, self.build(tmp), scheme="2class"))
            out = tmp / "out"
            text = (out / "data.yaml").read_text(encoding="utf-8")
            self.assertIn("fixed_wing", text)
            self.assertNotIn("vtol", text)
            ids = Counter(line.split()[0] for f in (out / "labels").rglob("*.txt") for line in f.read_text().splitlines())
            self.assertEqual(ids, Counter({"0": 4, "1": 2}))     # 고정익 2 + VTOL 2 -> 0번, 멀티콥터 2 -> 1번
            self.assertIn("vtol 을 합침", (out / "report.md").read_text(encoding="utf-8"))

    def test_default_output_folder_follows_scheme(self):
        config = json.loads(prepare.CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(prepare.apply_scheme(config, "2class")["classes"], ["fixed_wing", "multirotor"])
        self.assertEqual(prepare.apply_scheme(config, "3class")["classes"], ["fixed_wing", "multirotor", "vtol"])
        with self.assertRaises(SystemExit):
            prepare.apply_scheme(config, "5class")

    def test_chained_scenes_are_split_but_close_ones_stay_together(self):
        """비슷한 이미지가 사슬처럼 이어져 큰 묶음이 되면, 가까운 것끼리만 남기고 쪼갠다."""
        import random
        rng = random.Random(3)
        masks = [0b000000111, 0b000111000, 0b111000000]           # 한 덩어리 안에서는 서로 6비트 차이
        base, items = rng.getrandbits(64) & ~0x1FF, []
        for clump in range(100):
            for k, mask in enumerate(masks):
                items.append({"source": "s", "path": f"c{clump}_{k}.jpg", "w": 640, "h": 480,
                              "stem": f"c{clump:03d}_{k}", "video": None, "sequence": None, "sequence_scope": "s",
                              "black_corner": False, "md5": f"{clump}-{k}",
                              "dhash": base ^ mask, "dhash_var": [rng.getrandbits(64) for _ in range(7)],
                              "status": "keep", "reason": ""})
            flip = 0
            for bit in rng.sample(range(9, 64), 9):               # 다음 덩어리와는 9비트 차이
                flip |= 1 << bit
            base ^= flip
        info = prepare.deduplicate(items, {"s": {"priority": 1}}, 5, 30, scene_distance=10, max_scene=200)
        self.assertTrue(all(it["status"] == "keep" for it in items))
        groups = defaultdict(set)
        for it in items:
            groups[it["group"]].add(it["stem"][:4])
        self.assertEqual(len(groups), 100)                         # 300장짜리 사슬이 100개 덩어리로
        self.assertTrue(all(len(clumps) == 1 for clumps in groups.values()))
        self.assertEqual(info["split_up_images"], 300)
        self.assertEqual(info["oversized_scene_images"], 0)

    def test_orientation_clusters_only_links_true_copies(self):
        grays = [cv2.cvtColor(picture(900 + i), cv2.COLOR_BGR2GRAY) for i in range(5)]
        grays.append(cv2.rotate(grays[0], cv2.ROTATE_180))
        grays.append(cv2.flip(grays[1], 0))
        hashes = [prepare.dhash(g) for g in grays]
        variants = [prepare.dhash_variants(g) for g in grays]
        self.assertEqual(len(variants[0]), 7)
        plain = prepare.near_duplicate_clusters(hashes, 5)
        self.assertEqual(len(set(plain)), 7)                      # 방향을 안 보면 전부 다른 이미지
        turned = prepare.orientation_clusters(hashes, variants, 5)
        self.assertEqual(len(set(turned)), 5)
        self.assertEqual(turned[5], turned[0])
        self.assertEqual(turned[6], turned[1])


class LeaksAndWatermarks(unittest.TestCase):
    """이름으로만 알 수 있는 사본·연속 프레임과 스톡 사진 워터마크."""

    @staticmethod
    def stock(image: np.ndarray) -> np.ndarray:
        """아래에 흰 띠와 가운데 작은 글자를 붙인다."""
        out = image.copy()
        h, w = out.shape[:2]
        top = int(h * 0.93)
        out[top:] = 255
        cv2.putText(out, "stockphoto.example - 123456789", (int(w * 0.27), int(h * 0.98)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 2, cv2.LINE_AA)
        return out

    def run_on(self, tmp: Path, **extra) -> tuple[dict, list[dict]]:
        args = types.SimpleNamespace(**(dict(
            zips=[str(tmp / "zips")], out=str(tmp / "out"), raw=str(tmp / "raw"), config=str(prepare.CONFIG),
            near_dup=5, max_per_video=20, scene=10, max_scene=200, min_box=6.0, val=0.15, test=0.15,
            review_samples=4, seed=0) | extra))
        summary = prepare.run(args)
        with (tmp / "out" / "manifest.csv").open(encoding="utf-8-sig") as f:
            return summary, list(csv.DictReader(f))

    def test_tilted_copies_keep_the_clean_one(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            fpv = tmp / "zips" / "fpv"
            data_yaml(fpv, "fpv-drone-dataset", ["Drone"])
            for i in range(40):
                image = np.maximum(picture(1000 + i), 40)
                h, w = image.shape[:2]
                # 이름순으로 앞에 오는 쪽을 기울인 사본으로 두어, 이름순이 아니라 깨끗한 쪽이 남는지 본다
                turn = cv2.getRotationMatrix2D((w / 2, h / 2), 14, 1.0)
                add(fpv, "train", f"{i:03d}_jpg.rf.0a{i:04x}", cv2.warpAffine(image, turn, (w, h)), "0 " + BOX)
                add(fpv, "test", f"{i:03d}_jpg.rf.0b{i:04x}", image, "0 " + BOX)
            summary, rows = self.run_on(tmp)
            self.assertEqual(summary["kept"], 40)
            self.assertTrue(all(".rf.0b" in r["original_file"] for r in rows if r["status"] == "keep"))
            self.assertGreater(summary["dropped"]["same_name_copy"], 30)

    def test_same_name_is_not_a_copy_in_other_sources(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            main = tmp / "zips" / "main"
            data_yaml(main, "drone-tbxzo", ["Multi-Rotor-Drone"])
            for i in range(3):
                add(main, "train", f"images_jpg.rf.{i:04x}", picture(1100 + i), "0 " + BOX)
            self.assertEqual(self.run_on(tmp)[0]["kept"], 3)

    def test_unmarked_sequences_stay_in_one_split(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            fpv = tmp / "zips" / "fpv"
            data_yaml(fpv, "fpv-drone-dataset", ["Drone"])
            for i in range(60):
                name = ("video17", "tello", "video18")[i % 3]
                add(fpv, "train", f"{name}_{i:04d}_JPEG_jpg.rf.{i:04x}", picture(1200 + i), "0 " + BOX)
            summary, rows = self.run_on(tmp)
            self.assertEqual(summary["kept"], 60)                  # 묶기만 하고 솎아내지는 않는다
            for name in ("video17", "video18", "tello"):
                self.assertEqual(len({r["split"] for r in rows if r["original_file"].startswith(name)}), 1, name)
            self.assertEqual(summary["same_origin_in_train"], {"val": 0, "test": 0})

    def test_scene_across_two_videos_keeps_both_videos_whole(self):
        rng = np.random.default_rng(5)
        def item(name, video, value):
            return {"source": "s", "path": name, "w": 640, "h": 480, "stem": name, "video": video, "sequence": None, "sequence_scope": "s",
                    "black_corner": False, "md5": name, "dhash": value, "status": "keep", "reason": "",
                    "dhash_var": [int(v) for v in rng.integers(0, 2 ** 63, 7)]}
        far = [int(v) for v in rng.integers(0, 2 ** 63, 5)]
        for bits, joined in ((0b11111111, False), (0b111111, True)):   # a2 와 b2 의 차이: 8비트 / 6비트
            items = [item("a1", "A", far[0]), item("a2", "A", far[1]), item("b1", "B", far[2]),
                     item("b2", "B", far[1] ^ bits), item("alone", None, far[3])]
            prepare.deduplicate(items, {"s": {"priority": 1}}, 5, 30)
            group = {it["stem"]: it["group"] for it in items}
            self.assertEqual(group["a1"], group["a2"])
            self.assertEqual(group["b1"], group["b2"])
            self.assertEqual(group["a1"] == group["b1"], joined)
            self.assertNotIn(group["alone"], (group["a1"], group["b1"]))

    def test_stock_images_are_dropped_unless_kept(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            main = tmp / "zips" / "main"
            data_yaml(main, "drone-tbxzo", ["Multi-Rotor-Drone"])
            for i in range(5):
                add(main, "train", f"plain{i}_jpg.rf.{i:04x}", picture(1300 + i), "0 " + BOX)
                add(main, "train", f"stock{i}_jpg.rf.{i:04x}", self.stock(picture(1400 + i)), "0 " + BOX)
            product = np.full((480, 640, 3), 255, np.uint8)        # 흰 배경 상품 사진은 워터마크가 아니다
            cv2.rectangle(product, (40, 100), (600, 470), (50, 50, 50), 6)
            add(main, "train", "product_jpg.rf.0", product, "0 " + BOX)
            summary, rows = self.run_on(tmp)
            self.assertEqual(summary["dropped"], {"stock_watermark": 5})
            self.assertTrue(all(r["original_file"].startswith("stock") for r in rows if r["status"] == "drop"))
            self.assertEqual(self.run_on(tmp, keep_stock=True)[0]["kept"], 11)
            add(main, "train", "city-park-2016-260nw-438993364_jpg.rf.9", picture(1450), "0 " + BOX)   # 띠가 안 보여도 이름으로
            self.assertEqual(self.run_on(tmp)[0]["dropped"], {"stock_watermark": 6})

    def test_unlabeled_aircraft_are_not_used_as_background(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            main, fpv = tmp / "zips" / "main", tmp / "zips" / "fpv"
            data_yaml(main, "drone-tbxzo", ["Multi-Rotor-Drone"])
            data_yaml(fpv, "fpv-drone-dataset", ["Drone"])
            add(main, "train", "drone_jpg.rf.0", picture(1500), "0 " + BOX)
            add(main, "train", "airliner_jpg.rf.1", picture(1501), "")
            add(fpv, "train", "ground_jpg.rf.0", picture(1502), "")                # 진짜 배경은 남긴다
            add(fpv, "train", "plane-video_001_jpg.rf.1", picture(1503), "")
            summary, rows = self.run_on(tmp)
            self.assertEqual(summary["dropped"], {"unlabeled_aircraft": 2})
            self.assertEqual({r["original_file"][:5] for r in rows if r["status"] == "keep"}, {"drone", "groun"})

    def test_excluded_image_is_not_replaced_by_its_copy(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            main = tmp / "zips" / "main"
            data_yaml(main, "drone-tbxzo", ["Multi-Rotor-Drone"])
            add(main, "train", "bad_jpg.rf.0", picture(1600), "0 " + BOX)
            add(main, "train", "small_jpg.rf.1", cv2.resize(picture(1600), (320, 240)), "0 " + BOX)
            add(main, "train", "good_jpg.rf.2", picture(1601), "0 " + BOX)
            listing = tmp / "exclude.csv"
            listing.write_text("source,original_file,reason\ndrone-tbxzo,bad_jpg.rf.0.jpg,클래스 오류\n", encoding="utf-8")
            summary, rows = self.run_on(tmp, exclude=str(listing))
            self.assertEqual([r["original_file"] for r in rows if r["status"] == "keep"], ["good_jpg.rf.2.jpg"])
            self.assertEqual(summary["dropped"], {"near_duplicate": 1, "manual_exclude": 1})

    def test_shipped_exclusion_list_is_valid(self):
        sources = json.loads(prepare.CONFIG.read_text(encoding="utf-8"))["sources"]
        listed = prepare.load_exclusions(prepare.EXCLUDE)
        self.assertEqual(len(listed), 75)
        with prepare.EXCLUDE.open(encoding="utf-8", newline="") as f:
            self.assertTrue(all(row["reason"] and row["evidence"] for row in csv.DictReader(f)))      # 근거 없이 빼지 않는다
        self.assertTrue(all(sources[s]["role"] == "train" for s, _ in listed))

    def test_external_test_source_is_left_alone(self):
        sources = json.loads(prepare.CONFIG.read_text(encoding="utf-8"))["sources"]
        for key, spec in sources.items():
            if spec["role"] == "test":                             # 예전 점수와 계속 비교할 수 있어야 한다
                self.assertFalse(spec.get("drop_stock_bar") or spec.get("drop_empty") or spec.get("same_name_is_copy"), key)


class PrepareUnits(unittest.TestCase):
    def test_forked_copies_are_recognised(self):
        config = json.loads(prepare.CONFIG.read_text(encoding="utf-8"))
        find = lambda project, names, assign=None: prepare.identify_source(project, "folder", names, config, assign)  # noqa: E731
        self.assertEqual(find("drone-dqeaq", ["a"]), ("drone-dqeaq", "프로젝트 이름"))
        # 자기 워크스페이스로 복사하면 이름 뒤에 글자가 붙는다
        self.assertEqual(find("drone-dqeaq-byunl", ["a"]), ("drone-dqeaq", "복사본 이름"))
        self.assertEqual(find("drone-tbxzo-x1y2z", ["a", "b", "c"]), ("drone-tbxzo", "복사본 이름"))
        self.assertEqual(find("fpv-drone-dataset-abcde", ["Drone"]), ("fpv-drone-dataset", "복사본 이름"))
        # 이름이 완전히 달라도 클래스 구성으로 알아본다
        self.assertEqual(find("my-copy", ["drone"]), ("fpv-drone-dataset", "클래스 구성"))
        self.assertEqual(find("my-copy", ["FixedWing"]), ("uav-1xjsf", "클래스 구성"))
        self.assertEqual(find("my-copy", ["Fixed-wing drone", "Single-Rotor drone"]), ("drone-dqeaq", "클래스 구성"))
        # 못 알아보면 근거가 없다
        self.assertEqual(find("my-copy", ["bird"]), ("my-copy", None))
        self.assertEqual(find("drone", ["x"]), ("drone", None))
        # 직접 지정이 가장 우선
        self.assertEqual(find("my-copy", ["bird"], {"folder": "drone-tbxzo"}), ("drone-tbxzo", "직접 지정"))
        with self.assertRaises(SystemExit):
            find("my-copy", ["bird"], {"folder": "없는출처"})

    def test_original_stem_and_video_group(self):
        self.assertEqual(prepare.original_stem("flight1_mp4-0034_jpg.rf.3f9a2b.jpg"), "flight1_mp4-0034")
        self.assertEqual(prepare.original_stem("IMG_2022_png.rf.abc.png"), "IMG_2022")
        self.assertEqual(prepare.video_group("flight1_mp4-0034"), "flight1")
        self.assertEqual(prepare.video_group("dji-video.mov-12"), "dji-video")
        self.assertIsNone(prepare.video_group("IMG_20220527_153839"))

    def test_dhash_survives_resize_and_compression(self):
        image = cv2.cvtColor(picture(7), cv2.COLOR_BGR2GRAY)
        small = cv2.resize(image, (200, 200))                                 # 비율까지 바뀐 경우
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 40])
        recompressed = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
        other = cv2.cvtColor(picture(8), cv2.COLOR_BGR2GRAY)
        h = prepare.dhash(image)
        self.assertLessEqual((h ^ prepare.dhash(small)).bit_count(), 5)
        self.assertLessEqual((h ^ prepare.dhash(recompressed)).bit_count(), 5)
        self.assertGreater((h ^ prepare.dhash(other)).bit_count(), 10)

    def test_clustering_matches_brute_force(self):
        rng = np.random.default_rng(3)
        hashes = [int(v) for v in rng.integers(0, 2 ** 63, 300)]
        for i in range(0, 300, 5):                                            # 일부는 몇 비트만 다른 사본
            flips = rng.choice(64, size=int(rng.integers(1, 8)), replace=False)
            copy = hashes[i]
            for bit in flips:
                copy ^= 1 << int(bit)
            hashes.append(copy)
        for distance in (3, 5, 10):
            clusters = prepare.near_duplicate_clusters(hashes, distance)
            for i in range(len(hashes)):
                for j in range(i + 1, len(hashes)):
                    if (hashes[i] ^ hashes[j]).bit_count() <= distance:
                        self.assertEqual(clusters[i], clusters[j], (distance, i, j))
            self.assertEqual(prepare.similar_across(hashes[:300], hashes[300:], distance),
                             sum(any((a ^ b).bit_count() <= distance for b in hashes[300:]) for a in hashes[:300]))


class FourClass(unittest.TestCase):
    """새와 유인 항공기를 더한 4종 체계."""

    @classmethod
    def setUpClass(cls):
        raw = json.loads(prepare.CONFIG.read_text(encoding="utf-8"))
        cls.config = prepare.apply_scheme(raw, "4class")

    def test_helicopter_and_plane_are_manned(self):
        """규칙에 맡기면 helicopter 는 멀티콥터(copter), plane 은 고정익 드론이 된다. 출처마다 직접 지정해야 한다."""
        for key in ("flying-objects-yulsy", "flying-planes", "drone-detection-vg2iu"):
            for name in self.config["sources"][key]["class_map"]:
                target, why = prepare.map_class(name, self.config["sources"][key], self.config)
                self.assertEqual(why, "지정")
                if any(word in name for word in ("helicopter", "plane", "jet")):
                    self.assertIn(target, (None, "manned_aircraft"))

    def test_same_video_in_two_datasets_is_one_clip(self):
        def key(source, stem):
            spec = self.config["sources"][source]
            return prepare.clip_key({"source": source, "video": None, "sequence_scope": spec.get("sequence_scope") or source,
                                     "sequence": prepare.sequence_name(stem, spec.get("sequence_names") or [],
                                                                       spec.get("sequence_patterns") or [])})
        self.assertEqual(key("fpv-drone-dataset", "video17_0100"), key("drone-detection-vg2iu", "video17_33"))
        self.assertEqual(key("fpv-drone-dataset", "video17_0100"), key("drone-bird-detection-3nl79", "video17_5_JPEG"))
        self.assertNotEqual(key("airborne-uav-detection", "video_11_frame_105-2FPS"),
                            key("airborne-uav-detection", "video_12_frame_105-2FPS"))
        self.assertEqual(key("det-fly-jafoc", "0105001"), key("det-fly-jafoc", "0200977"))
        self.assertEqual(key("flying-objects-yulsy", "12"), key("flying-objects-yulsy", "1385"))
        self.assertIsNone(key("flying-objects-yulsy", "00000885"))


class RawFrames(unittest.TestCase):
    """증강하지 않은 영상 원본: 배경이 같아도 기체 자리가 다르면 다른 표본이다."""

    def run_dedup(self, raw: bool) -> list[str]:
        def item(name, x):
            return {"source": "s", "path": Path(name), "w": 640, "h": 480, "stem": name, "video": None,
                    "sequence": "v1", "sequence_scope": "s", "black_corner": False, "md5": name, "dhash": 0,
                    "dhash_var": [0] * 7, "boxes": [(0, x, .4, x + .1, .5)], "status": "keep", "reason": ""}
        items = [item("a", .1), item("b", .11), item("c", .6)]
        prepare.deduplicate(items, {"s": {"priority": 1, "raw_frames": raw}}, 5, 30)
        return [it["stem"] for it in items if it["status"] == "keep"]

    def test_same_sky_different_place_is_kept(self):
        self.assertEqual(self.run_dedup(True), ["a", "c"])

    def test_photos_keep_the_old_rule(self):
        self.assertEqual(self.run_dedup(False), ["a"])


if __name__ == "__main__":
    unittest.main()
