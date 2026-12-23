#!/usr/bin/env python3
"""정제한 데이터셋을 팀원에게 넘길 zip 하나로 묶는다. 받은 사람은 압축만 풀면 바로 학습할 수 있다.

data/prepare.py 가 만든 data.yaml 에는 이 PC 의 절대 경로가 들어 있어 다른 PC 에서는 열리지 않는다.
여기서는 경로를 뺀 data.yaml 과 설명서(README.md), 외부 시험용 목록을 새로 만들어 넣는다.
묶기 전에 이미지와 라벨의 짝, 클래스 번호, 좌표를 검사하고, 문제가 있으면 만들지 않는다.

사용 예:
  python3 data/package.py --data aircraft_2class_v2 --out /mnt/c/Users/이름/Downloads
"""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCES = Path(__file__).resolve().parent / "sources.json"
EXCLUDE = Path(__file__).resolve().parent / "exclude.csv"
DOCS = REPO / "docs"
SPLITS = {"train": "학습", "val": "검증", "test": "시험"}


def check(root: Path, rows: list[dict], n_classes: int) -> tuple[list[str], dict[str, Counter]]:
    """짝이 안 맞거나 잘못된 라벨을 찾는다. (문제 목록, 분할별 집계)"""
    problems, stats = [], {split: Counter() for split in SPLITS}
    for split in SPLITS:
        listed = {r["output_file"] for r in rows if r["split"] == split}
        images = {p.name for p in (root / "images" / split).iterdir() if p.is_file()}
        labels = {p.stem for p in (root / "labels" / split).glob("*.txt")}
        problems += [f"{split}: 목록에 있는데 이미지가 없음: {n}" for n in sorted(listed - images)]
        problems += [f"{split}: 목록에 없는 이미지: {n}" for n in sorted(images - listed)]
        problems += [f"{split}: 라벨 파일이 없음: {n}" for n in sorted(images) if Path(n).stem not in labels]
        for name in sorted(images & listed):
            path = root / "labels" / split / (Path(name).stem + ".txt")
            seen = set()
            for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
                try:
                    cls, *box = line.split()
                    cls, (cx, cy, w, h) = int(cls), map(float, box)
                    ok = 0 <= cls < n_classes and 0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1
                except ValueError:
                    ok = False
                if not ok:
                    problems.append(f"{split}: 잘못된 라벨 줄: {name}: {line}")
                    continue
                stats[split][f"box{cls}"] += 1
                seen.add(cls)
            stats[split]["images"] += 1
            stats[split]["background"] += not seen
            stats[split].update(f"img{cls}" for cls in seen)
    return problems, stats


def documents(name: str, names: list[str], stats: dict) -> dict[str, Path]:
    """docs/<데이터셋 이름>/ 의 설명 문서. 문서에 적힌 장수와 실제 데이터가 다르면 틀린 문서이므로 넣지 않는다."""
    folder = DOCS / name
    if not (folder / "stats.json").is_file():
        return {}
    said = json.loads((folder / "stats.json").read_text(encoding="utf-8"))
    actual = {"images": {s: stats[s]["images"] for s in SPLITS},
              "boxes": {s: {n: stats[s][f"box{i}"] for i, n in enumerate(names)} for s in SPLITS}}
    if any(said[key] != actual[key] for key in actual):
        print(f"  [주의] docs/{name} 의 설명 문서와 실제 장수가 달라 문서를 넣지 않습니다.\n"
              f"         문서: {said['images']}\n         실제: {actual['images']}")
        return {}
    return {p.relative_to(folder).as_posix(): p for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != "stats.json"}


def readme(name: str, names: list[str], stats: dict, rows: list[dict], sources: dict, external: int,
           docs: dict) -> str:
    ko = {"fixed_wing": "고정익형 (VTOL 포함)", "multirotor": "멀티콥터", "vtol": "VTOL",
          "bird": "새", "manned_aircraft": "유인 항공기 (여객기, 전투기, 헬기)"}
    lines = [f"# {name}", "", f"비행체 탐지용 데이터셋 (YOLO 형식). 만든 날: {date.today()}", "",
             "## 바로 학습하기", "", "압축을 푼 폴더에서 실행한다.", "", "```bash", "pip install ultralytics",
             "yolo detect train data=data.yaml model=yolo11n.pt epochs=100 imgsz=640",
             "yolo detect val data=data.yaml split=test model=runs/detect/train/weights/best.pt", "```", "",
             "NVIDIA GPU 가 있는데 학습 시작 화면에 `CPU` 라고 나오면 PyTorch 를 GPU 용으로 다시 설치한다 "
             "(Windows 에서 흔하다. 설치 명령은 https://pytorch.org/get-started/locally/ 에서 고른다).",
             "두 번째 학습부터는 결과 폴더 이름이 `train2`, `train3` 처럼 바뀐다. 학습 끝에 나오는 경로를 쓴다.",
             "작은 표적이 중요하면 `imgsz=960` 으로 올린다 (느려지고 GPU 메모리를 더 쓴다).", ""]
    if external:
        lines += [f"시험용 가운데 {external}장은 학습에 쓰지 않은 다른 데이터셋에서 왔다. 따로 채점하려면:", "", "```bash",
                  "yolo detect val data=data_external.yaml model=runs/detect/train/weights/best.pt", "```", ""]
    if "PROCESS.md" in docs:
        lines += ["## 문서", "", "- [PROCESS.md](PROCESS.md): 어디서 받았는지, 어떻게 정제했는지, 눈으로 판단한 근거",
                  "- [EDA.md](EDA.md): 클래스, 박스 크기, 해상도 분포와 학습할 때 주의할 점",
                  "- `exclude.csv`: 눈으로 보고 뺀 이미지와 이미지별 판단 근거", ""]
    lines += ["## 구성", "", "| 번호 | 클래스 | 뜻 |", "|---|---|---|"]
    lines += [f"| {i} | {n} | {ko.get(n, n)} |" for i, n in enumerate(names)]
    lines += ["", "| 분할 | 이미지 | 배경 | " + " | ".join(f"{n} 이미지 / 박스" for n in names) + " |",
              "|---|---|---|" + "---|" * len(names)]
    for split, label in SPLITS.items():
        s = stats[split]
        cells = " | ".join(f"{s[f'img{i}']:,} / {s[f'box{i}']:,}" for i in range(len(names)))
        lines.append(f"| {label} ({split}) | {s['images']:,} | {s['background']:,} | {cells} |")
    lines += ["", "- `data.yaml`: 학습 설정. 폴더 안 상대 경로라 어디에 풀어도 된다",
              "- `images/`, `labels/`: 이미지와 라벨 (한 줄에 `클래스 중심x 중심y 너비 높이`, 0~1)",
              "- `manifest.csv`: 이미지마다 원본 파일 이름과 처리 결과. `report.md`: 단계별로 빠진 장수와 이유", "",
              "## 꼭 지킬 것", "",
              "- **분할을 다시 섞지 않는다.** 같은 영상과 증강 사본이 학습과 시험에 갈라지지 않게 나눠 두었다. 섞으면 점수가 부풀려진다.",
              "- **시험용(test)은 마지막 채점에만 쓴다.** 모델이나 기준값을 고를 때는 검증용(val)을 쓴다.",
              "- **팀 밖으로 공유하지 않는다.** 아래 라이선스는 게시자가 고른 표기이고, 원본 사진의 권리까지 보증하지 않는다.", "",
              "## 알려진 한계", ""]
    if "bird" not in names:
        lines += [
              "- 여객기·전투기 같은 유인 항공기는 뺐다. 이 데이터로 학습한 모델은 유인 항공기를 드론으로 잘못 알릴 수 있다.",
              "- 새처럼 헷갈리기 쉬운 배경이 거의 없어 오탐이 날 수 있다.",
              "- 멀리 작게 찍힌 고정익형이 적다."]
    lines += ["- 외부 시험용에는 작은 표적이 없어, 그 점수는 먼 거리 성능의 근거가 아니다.",
              "- 라벨은 의심되는 것을 골라 확인했다. 남은 이미지에도 오류가 있을 수 있다.", "",
              "## 출처", "", "| 데이터셋 | 이미지 | 라이선스 | 주소 |", "|---|---|---|---|"]
    for key, n in Counter(r["source"] for r in rows).most_common():
        info = sources.get(key, {})
        lines.append(f"| {info.get('title', key)} | {n:,} | {info.get('license', '미확인')} | {info.get('url', '')} |")
    return "\n".join(lines) + "\n"


def build(root: Path, out_dir: Path) -> Path:
    import yaml
    if not (root / "manifest.csv").is_file():
        raise SystemExit(f"manifest.csv 가 없습니다: {root}\ndata/prepare.py 로 만든 데이터셋을 지정하세요.")
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "keep"]
    problems, stats = check(root, rows, len(names))
    if problems:
        raise SystemExit(f"문제가 {len(problems)}건 있어 묶지 않았습니다:\n  " + "\n  ".join(problems[:10]))

    sources = json.loads(SOURCES.read_text(encoding="utf-8"))["sources"]
    outside = sorted(r["output_file"] for r in rows
                     if r["split"] == "test" and sources.get(r["source"], {}).get("role") == "test")
    docs = documents(root.name, names, stats)
    classes = "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
    texts = {"data.yaml": "train: images/train\nval: images/val\ntest: images/test\n" + classes,
             "README.md": readme(root.name, names, stats, rows, sources, len(outside), docs)}
    if outside:
        texts["external_test.txt"] = "".join(f"./images/test/{n}\n" for n in outside)
        texts["data_external.yaml"] = "train: images/train\nval: external_test.txt\n" + classes

    out_dir.mkdir(parents=True, exist_ok=True)
    target, partial = out_dir / f"{root.name}.zip", out_dir / f"{root.name}.zip.part"
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as zf:      # 사진은 이미 압축돼 있어 그대로 담는다
        for name, text in texts.items():
            zf.writestr(f"{root.name}/{name}", text)
        for name in ("manifest.csv", "report.md"):
            if (root / name).is_file():
                zf.write(root / name, f"{root.name}/{name}")
        for name, path in docs.items():
            zf.write(path, f"{root.name}/{name}")
        for path in (EXCLUDE, EXCLUDE.with_name(f"exclude_{len(names)}class.csv")) if docs else ():
            if path.is_file():
                zf.write(path, f"{root.name}/{path.name}")
        for r in rows:
            for kind, file in (("images", r["output_file"]), ("labels", Path(r["output_file"]).stem + ".txt")):
                zf.write(root / kind / r["split"] / file, f"{root.name}/{kind}/{r['split']}/{file}")
    with zipfile.ZipFile(partial) as zf:
        broken = zf.testzip()
    if broken:
        raise SystemExit(f"압축 파일이 손상됐습니다: {broken}. 디스크 여유 공간을 확인하고 다시 실행하세요.")
    partial.replace(target)
    for split, label in SPLITS.items():
        s = stats[split]
        print(f"  {label:<3} {s['images']:>6,}장  " + "  ".join(f"{n} {s[f'box{i}']:,}개" for i, n in enumerate(names)))
    print(f"\n완성: {target}  ({target.stat().st_size / 1e6:,.0f} MB, 이미지 {len(rows):,}장)")
    return target


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="데이터셋 이름(datasets/<이름>) 또는 폴더 경로")
    ap.add_argument("--out", required=True, help="zip 을 만들 폴더")
    args = ap.parse_args()
    root = Path(args.data) if Path(args.data).is_dir() else REPO / "datasets" / args.data
    build(root.resolve(), Path(args.out))


if __name__ == "__main__":
    main()
