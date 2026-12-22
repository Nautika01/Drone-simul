#!/usr/bin/env python3
"""시뮬레이션의 위치(지도상 원점)를 정한다.

Gazebo 안의 세계는 어디서나 같은 평지다. 여기서 바꾸는 것은 '그 평지가 지구의 어디에 있는가'이고,
그 결과 QGC 지도에 드론이 표시되는 위치와 GPS 좌표가 달라진다.

  python3 scripts/location.py seoul              # 프리셋 (config/locations.json)
  python3 scripts/location.py 36.35,127.38       # 위도,경도
  python3 scripts/location.py 36.35,127.38,60    # 위도,경도,해발고도(m)

직접 실행하면 PX4 에 넘길 환경 변수 설정을 출력한다 (run_sim.sh 가 eval 로 받아 쓴다).
이 파일은 표준 라이브러리만 쓴다.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PRESETS = Path(__file__).resolve().parents[1] / "config" / "locations.json"


def names() -> list[str]:
    return [k for k in json.loads(PRESETS.read_text(encoding="utf-8")) if not k.startswith("_")]


def resolve(spec: str | None) -> dict | None:
    """프리셋 이름이나 '위도,경도[,고도]' 를 {"lat", "lon", "alt", "이름"} 으로 바꾼다. 빈 값이면 None (바꾸지 않음)."""
    if not spec or spec == "default":
        return None
    presets = {k: v for k, v in json.loads(PRESETS.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    if spec in presets:
        return dict(presets[spec])
    parts = [p.strip() for p in spec.split(",")]
    try:
        values = [float(p) for p in parts]
    except ValueError:
        raise SystemExit(f"위치 '{spec}' 를 알 수 없습니다. 프리셋: {', '.join(presets)}  또는  위도,경도[,고도]") from None
    if len(values) not in (2, 3) or not -90 <= values[0] <= 90 or not -180 <= values[1] <= 180:
        raise SystemExit(f"위치는 '위도,경도' 또는 '위도,경도,고도' 로 적습니다 (위도 -90~90, 경도 -180~180): {spec}")
    return {"이름": f"{values[0]:.5f}, {values[1]:.5f}", "lat": values[0], "lon": values[1],
            "alt": values[2] if len(values) == 3 else 0.0}


def block(loc: dict) -> str:
    return f"""    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>{loc['lat']}</latitude_deg>
      <longitude_deg>{loc['lon']}</longitude_deg>
      <elevation>{loc['alt']}</elevation>
    </spherical_coordinates>"""


def apply(text: str, loc: dict | None) -> str:
    """월드 텍스트의 원점 좌표를 바꾼다. 좌표 항목이 없으면 새로 넣는다."""
    if loc is None:
        return text
    text, n = re.subn(r"[ \t]*<spherical_coordinates>.*?</spherical_coordinates>", lambda m: block(loc), text,
                      count=1, flags=re.S)
    if not n:
        head, tail = text.rsplit("</world>", 1)
        text = head + block(loc) + "\n  </world>" + tail
    return text


if __name__ == "__main__":
    found = resolve(sys.argv[1] if len(sys.argv) > 1 else None)
    if found:
        # PX4 버전에 따라 월드 파일의 좌표를 쓰기도 하고 이 환경 변수를 쓰기도 해서 둘 다 맞춰 둔다
        print(f"export PX4_HOME_LAT={found['lat']} PX4_HOME_LON={found['lon']} PX4_HOME_ALT={found['alt']}")
        print(f"echo '위치: {found['이름']} (위도 {found['lat']}, 경도 {found['lon']}, 해발 {found['alt']}m)'")
