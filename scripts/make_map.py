#!/usr/bin/env python3
"""OpenStreetMap 자료를 시뮬 배경용 지도 파일로 바꾼다 (건물, 도로, 녹지, 물, 나무).

한 번만 하면 된다. 결과(config/maps/*.json)를 저장소에 넣어 두면 다른 사람은 내려받을 필요가 없다.
입력은 https://www.openstreetmap.org/export 에서 받은 .osm 파일이다. 한 번에 받을 수 있는 양이 정해져 있어
넓은 곳은 나눠 받아야 하며, 여러 개를 주면 합친다.

사용 예:
  python3 scripts/make_map.py map*.osm --center 37.5665,126.978 --radius 1000 --out config/maps/seoul.json

좌표는 center 를 원점으로 한 미터 단위(동쪽 x, 북쪽 y)로 바꾼다.
이 파일은 표준 라이브러리만 쓴다. 지도 자료: © OpenStreetMap contributors (ODbL)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

FLOOR = 3.5             # 층수만 있을 때 한 층의 높이 (m)
UNKNOWN_HEIGHT = 10.0   # 높이도 층수도 없는 건물
LANE = 3.3
# 도로 종류별 기본 너비 (m). 차로 수가 적혀 있으면 그것을 쓴다. 여기 없는 종류(보행로, 계단 등)는 넣지 않는다
ROADS = {"motorway": 20, "trunk": 24, "primary": 22, "secondary": 16, "tertiary": 11, "unclassified": 7,
         "residential": 6, "living_street": 5, "service": 4, "pedestrian": 6}


def read(paths: list[Path]) -> list[dict]:
    """.osm 파일들을 읽어 합친다. 겹쳐 들어 있는 것은 한 번만 센다. 선에는 점들의 좌표(geometry)를 채운다."""
    nodes, ways, relations = {}, {}, {}
    for path in paths:
        for e in ET.parse(path).getroot():
            tags = {t.get("k"): t.get("v") for t in e.findall("tag")}
            if e.tag == "node":
                nodes[e.get("id")] = {"type": "node", "id": e.get("id"), "tags": tags,
                                      "lat": float(e.get("lat")), "lon": float(e.get("lon"))}
            elif e.tag == "way":
                ways[e.get("id")] = {"type": "way", "id": e.get("id"), "tags": tags,
                                     "refs": [n.get("ref") for n in e.findall("nd")]}
            elif e.tag == "relation":
                relations[e.get("id")] = {"type": "relation", "id": e.get("id"), "tags": tags, "members": [
                    {"ref": m.get("ref"), "role": m.get("role")} for m in e.findall("member") if m.get("type") == "way"]}
    for w in ways.values():
        w["geometry"] = [{"lat": nodes[r]["lat"], "lon": nodes[r]["lon"]} for r in w["refs"] if r in nodes]
    for r in relations.values():
        for m in r["members"]:
            m["geometry"] = ways.get(m["ref"], {}).get("geometry")
    return [*(n for n in nodes.values() if n["tags"].get("natural") == "tree"), *ways.values(), *relations.values()]


def number(text: str | None) -> float | None:
    m = re.match(r"\s*(\d+(?:\.\d+)?)", text or "")
    return float(m.group(1)) if m else None


def height_of(tags: dict) -> tuple[float, bool]:
    """(건물 높이 m, 지도에 근거가 있는지)."""
    height, floors = number(tags.get("height")), number(tags.get("building:levels"))
    if height:
        return height, True
    return (floors * FLOOR, True) if floors else (UNKNOWN_HEIGHT, False)


def road_width(tags: dict) -> float | None:
    kind = tags.get("highway", "").removesuffix("_link")
    if kind not in ROADS or tags.get("tunnel") == "yes" or tags.get("area") == "yes" or (number(tags.get("layer")) is None
                                                                                       and "layer" in tags):
        return None         # 지하차도(layer 가 음수)와 면으로 그린 광장은 뺀다
    lanes = number(tags.get("lanes"))
    return round(lanes * LANE, 1) if lanes else float(ROADS[kind])


def rings(element: dict) -> list[list[dict]]:
    """건물·녹지의 바깥 테두리들. 관계(relation)는 끊어진 선을 이어 붙인다."""
    if element["type"] == "way":
        return [element.get("geometry") or []]
    parts = [list(m["geometry"]) for m in element.get("members", []) if m.get("role") == "outer" and m.get("geometry")]
    done = []
    while parts:
        ring = parts.pop()
        while ring[0] != ring[-1]:
            for i, p in enumerate(parts):
                if ring[-1] in (p[0], p[-1]):
                    ring += (p if p[0] == ring[-1] else p[::-1])[1:]
                    parts.pop(i)
                    break
            else:
                break
        done.append(ring)
    return done


def convert(elements: list[dict], lat0: float, lon0: float, radius: float) -> dict:
    kx, ky = 111320 * math.cos(math.radians(lat0)), 110950

    def local(p: dict) -> list[float]:
        return [round((p["lon"] - lon0) * kx, 1), round((p["lat"] - lat0) * ky, 1)]

    def near(points: list) -> bool:
        return any(math.hypot(*p) <= radius for p in points)

    out = {"buildings": [], "roads": [], "green": [], "water": [], "trees": []}
    in_relation = {m["ref"] for e in elements if e["type"] == "relation" and "building" in e.get("tags", {})
                   for m in e.get("members", []) if m.get("role") == "outer"}
    for e in elements:
        tags = e.get("tags", {})
        if e["type"] == "node":
            p = local(e)
            if near([p]):
                out["trees"].append(p)
        elif "building" in tags:
            if e["type"] == "way" and e["id"] in in_relation or tags.get("location") == "underground":
                continue
            height, known = height_of(tags)
            base = number(tags.get("min_height")) or 0
            for ring in rings(e):
                points = [local(p) for p in ring]
                if len(points) > 3 and points[0] == points[-1] and near(points) and height > base:
                    out["buildings"].append({"height": round(height, 1), "base": base, "known": known,
                                             "name": tags.get("name", ""), "outline": points[:-1]})
        elif "highway" in tags:
            width, points = road_width(tags), [local(p) for p in e.get("geometry", [])]
            if width and near(points):
                out["roads"].append({"width": width, "line": points})
        else:
            kind = ("water" if tags.get("natural") == "water" or tags.get("waterway") == "riverbank"
                    else "green" if tags.get("natural") in ("wood", "scrub", "grassland")
                    or tags.get("leisure") in ("park", "garden", "pitch")
                    or tags.get("landuse") in ("grass", "forest", "recreation_ground") else None)
            for ring in rings(e) if kind else []:
                points = [local(p) for p in ring]
                if len(points) > 3 and points[0] == points[-1] and near(points):
                    out[kind].append(points[:-1])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("osm", nargs="+", type=Path, help=".osm 파일 (여러 개 가능)")
    ap.add_argument("--center", required=True, help="위도,경도")
    ap.add_argument("--radius", type=float, default=1000, help="반경 m")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lat, lon = (float(v) for v in args.center.split(","))
    result = convert(read(args.osm), lat, lon, args.radius)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    head = {"출처": "© OpenStreetMap contributors (ODbL, https://www.openstreetmap.org/copyright)",
            "lat": lat, "lon": lon, "radius": args.radius}
    out.write_text(json.dumps({**head, **result}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    b = result["buildings"]
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"건물 {len(b)}채 (높이 근거 있음 {sum(x['known'] for x in b)}채), 도로 {len(result['roads'])}개, "
          f"녹지 {len(result['green'])}곳, 물 {len(result['water'])}곳, 나무 {len(result['trees'])}그루")


if __name__ == "__main__":
    main()
