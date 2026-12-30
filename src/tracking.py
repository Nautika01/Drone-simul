"""작고 빠른 물체도 추적으로 이어지게, 겹침을 잴 때만 상자를 키우는 BoT-SORT.

기본 BoT-SORT 는 새 물체가 다음 장면에서 30% 넘게 겹쳐야 번호를 준다. 이 값은 설정으로 못 바꾼다.
작은 새는 한 장 사이에 제 크기만큼 움직여서 이 단계에서 버려진다. 그래서 상자를 box_grow 배로
키워서 겹침을 잰다 (config/tracker.yaml). 기록하고 화면에 그리는 상자는 그대로다.
"""

import numpy as np
from ultralytics.trackers import track
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.utils.metrics import bbox_ioa


def grown(tracks, scale: float) -> np.ndarray:
    box = np.array([t.xyxy for t in tracks], dtype=np.float32).reshape(-1, 4)
    half = (box[:, 2:] - box[:, :2]) * scale / 2
    center = (box[:, 2:] + box[:, :2]) / 2
    return np.hstack([center - half, center + half])


class WideBOTSORT(BOTSORT):
    def get_dists(self, tracks, detections):
        scale = getattr(self.args, "box_grow", 1.0)
        if scale == 1.0 or not tracks or not detections:
            return super().get_dists(tracks, detections)
        return 1 - bbox_ioa(grown(tracks, scale), grown(detections, scale), iou=True)


def install() -> None:
    """model.track() 이 tracker_type: botsort 일 때 이 추적기를 쓰게 한다."""
    track.TRACKER_MAP["botsort"] = WideBOTSORT
