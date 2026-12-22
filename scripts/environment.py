"""환경 프리셋(조명, 하늘, 지면 색)을 월드 파일에 적용한다.

프리셋은 config/environments.json 에 있다. 두 가지 방식으로 쓴다.
  - scene_xml / sun_xml : 새로 만드는 월드(하늘 감시 월드)에 넣을 XML
  - apply              : PX4 기본 월드를 복사한 텍스트의 조명·지면을 바꿔 치움

이 파일은 표준 라이브러리만 쓴다.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

PRESETS = Path(__file__).resolve().parents[1] / "config" / "environments.json"


def load(name: str | None) -> dict | None:
    """프리셋을 읽는다. name 이 없거나 'default' 면 None (아무것도 바꾸지 않음)."""
    if not name or name == "default":
        return None
    presets = {k: v for k, v in json.loads(PRESETS.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    if name not in presets:
        raise SystemExit(f"환경 프리셋 '{name}' 이 없습니다. 쓸 수 있는 값: default, {', '.join(presets)}")
    return presets[name]


def names() -> list[str]:
    return [k for k in json.loads(PRESETS.read_text(encoding="utf-8")) if not k.startswith("_")]


def _rgb(values, alpha: float = 1.0) -> str:
    return " ".join(f"{float(v):.3f}" for v in values) + f" {alpha:g}"


def scene_xml(p: dict) -> str:
    sky = "\n      <sky/>" if p.get("sky") else ""
    return f"""    <scene>
      <grid>false</grid>
      <ambient>{_rgb(p['ambient'])}</ambient>
      <background>{_rgb(p['background'])}</background>
      <shadows>{'true' if p.get('shadows', True) else 'false'}</shadows>{sky}
    </scene>"""


def sun_xml(p: dict, name: str = "sun") -> str:
    specular = [min(1.0, 0.3 * float(v)) for v in p["sun"]]
    return f"""    <light name="{name}" type="directional">
      <pose>0 0 500 0 0 0</pose>
      <cast_shadows>{'true' if p.get('shadows', True) else 'false'}</cast_shadows>
      <intensity>1</intensity>
      <direction>{' '.join(f'{float(v):.3f}' for v in p['sun_direction'])}</direction>
      <diffuse>{_rgb(p['sun'])}</diffuse>
      <specular>{_rgb(specular)}</specular>
      <attenuation><range>2000</range><linear>0</linear><constant>1</constant><quadratic>0</quadratic></attenuation>
    </light>"""


def ground_material_xml(p: dict) -> str:
    color = _rgb(p["ground"])
    return f"<material><ambient>{color}</ambient><diffuse>{color}</diffuse><specular>0.05 0.05 0.05 1</specular></material>"


def apply(text: str, p: dict | None) -> tuple[str, list[str]]:
    """PX4 월드 텍스트의 장면·태양·지면을 프리셋으로 바꾼다. (바뀐 텍스트, 못 바꾼 항목) 을 돌려준다."""
    if p is None:
        return text, []
    missed = []

    text, n = re.subn(r"[ \t]*<scene>.*?</scene>", lambda m: scene_xml(p), text, count=1, flags=re.S)
    if not n:
        missed.append("장면(scene)")

    text, n = re.subn(r'[ \t]*<light\b[^>]*type="directional"[^>]*>.*?</light>',
                      lambda m: sun_xml(p, re.search(r'name="([^"]+)"', m.group(0)).group(1)
                                        if re.search(r'name="([^"]+)"', m.group(0)) else "sun"),
                      text, count=1, flags=re.S)
    if not n:
        missed.append("태양(directional light)")

    if p.get("ground"):
        def recolor(m):
            return re.sub(r"<material>.*?</material>", lambda _: ground_material_xml(p), m.group(0), count=1, flags=re.S)
        text, n = re.subn(r'<model name="ground_plane">.*?</model>', recolor, text, count=1, flags=re.S)
        if not n or ground_material_xml(p) not in text:
            missed.append("지면 색")
    return text, missed
