"""Gazebo 카메라 영상을 파이썬(numpy/OpenCV)으로 받아오는 헬퍼.

ROS 2 없이 Gazebo 자체 통신(gz-transport)으로 카메라 토픽을 구독한다.
PX4 설치 스크립트가 깔아주는 Gazebo Harmonic 기준이며,
다른 Gazebo 버전의 파이썬 바인딩도 순서대로 시도한다.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

# (transport 모듈, msgs 모듈) - Harmonic, Ionic, Jetty, 버전 없는 이름 순
_GZ_MODULES = (
    ("gz.transport13", "gz.msgs10"),
    ("gz.transport14", "gz.msgs11"),
    ("gz.transport15", "gz.msgs12"),
    ("gz.transport", "gz.msgs"),
)

# gz.msgs.PixelFormatType 값 (enum 조회 실패 시 사용하는 기본값)
_FALLBACK_FORMATS = {"L_INT8": 1, "RGB_INT8": 3, "RGBA_INT8": 4, "BGRA_INT8": 5, "BGR_INT8": 8}


def _import_gz(message_module: str = "image_pb2"):
    for transport_name, msgs_name in _GZ_MODULES:
        try:
            node_cls = importlib.import_module(transport_name).Node
            msg_pb2 = importlib.import_module(msgs_name + "." + message_module)
            return node_cls, msg_pb2
        except ImportError:
            continue
    raise SystemExit(
        "Gazebo 파이썬 바인딩을 찾지 못했습니다.\n"
        "  sudo apt install python3-gz-transport13 python3-gz-msgs10\n"
        "가상환경은 --system-site-packages 옵션으로 만들어야 합니다 (scripts/setup_px4.sh 참고)."
    )


def _format_value(image_pb2, name: str) -> int:
    try:
        return image_pb2.PixelFormatType.Value(name)
    except Exception:
        return _FALLBACK_FORMATS[name]


def _list_topics() -> list[str]:
    try:
        out = subprocess.run(
            ["gz", "topic", "-l"], capture_output=True, text=True, timeout=10
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def list_image_topics() -> list[str]:
    """현재 실행 중인 Gazebo에서 카메라 영상으로 보이는 토픽 목록."""
    topics = []
    for t in _list_topics():
        if "depth" in t:
            continue
        if t.endswith("/image") or t == "/camera" or t.endswith("/camera"):
            topics.append(t)
    return topics


def find_truth_topic() -> str | None:
    """정답 센서(scripts/gt_sensor.py 가 추가한 바운딩박스 카메라) 토픽. 없으면 None."""
    for t in _list_topics():
        if t.endswith("gt_boxes"):
            return t
    return None


def wait_for_image_topic(timeout: float = 60.0) -> str:
    """카메라 토픽이 나타날 때까지 기다렸다가 첫 번째 토픽을 돌려준다."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        topics = list_image_topics()
        if topics:
            return topics[0]
        time.sleep(2.0)
    raise SystemExit(
        "카메라 토픽을 찾지 못했습니다. 시뮬레이션이 카메라 모델(gz_x500_mono_cam)로 "
        "실행 중인지 확인하세요. (확인: gz topic -l | grep image)"
    )


def image_to_bgr(msg, image_pb2=None) -> np.ndarray:
    """gz.msgs.Image -> OpenCV BGR 배열 (H, W, 3)."""
    h, w = int(msg.height), int(msg.width)
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    step = int(getattr(msg, "step", 0)) or (len(buf) // h)
    ch = step // w
    arr = buf[: h * step].reshape(h, step)[:, : w * ch].reshape(h, w, ch)

    fmt = int(msg.pixel_format_type)

    def is_fmt(name: str) -> bool:
        value = _format_value(image_pb2, name) if image_pb2 else _FALLBACK_FORMATS[name]
        return fmt == value

    if ch == 1 or is_fmt("L_INT8"):
        return np.repeat(arr[:, :, :1], 3, axis=2)
    if is_fmt("BGR_INT8") or is_fmt("BGRA_INT8"):
        return np.ascontiguousarray(arr[:, :, :3])
    # RGB_INT8, RGBA_INT8 및 그 외: RGB 순서로 보고 뒤집는다
    return np.ascontiguousarray(arr[:, :, 2::-1])


class GzCamera:
    """Gazebo 카메라 토픽을 구독하고 가장 최근 프레임을 보관한다."""

    def __init__(self, topic: str | None = None, wait: float = 60.0):
        node_cls, self._image_pb2 = _import_gz()
        self.topic = topic or wait_for_image_topic(wait)
        self._cond = threading.Condition()
        self._frame = None
        self._stamp = 0.0
        self._count = 0
        self._node = node_cls()
        if not self._node.subscribe(self._image_pb2.Image, self.topic, self._on_image):
            raise SystemExit(f"토픽 구독 실패: {self.topic}")

    def _on_image(self, msg) -> None:
        frame = image_to_bgr(msg, self._image_pb2)
        stamp = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        with self._cond:
            self._frame, self._stamp = frame, stamp
            self._count += 1
            self._cond.notify_all()

    def read(self, last_count: int = 0, timeout: float = 5.0):
        """last_count 이후의 새 프레임을 기다린다.

        반환: (frame, 시뮬레이션 시각[초], 프레임 번호). 시간 내에 새 프레임이 없으면 (None, 0.0, last_count).
        """
        with self._cond:
            if not self._cond.wait_for(lambda: self._count > last_count, timeout):
                return None, 0.0, last_count
            return self._frame, self._stamp, self._count


class GtBoxes:
    """정답 센서가 내보내는 박스를 받아 최근 것들을 보관한다."""

    def __init__(self, topic: str, keep: int = 120):
        node_cls, self._pb2 = _import_gz("annotated_axis_aligned_2d_box_v_pb2")
        self.topic = topic
        self._lock = threading.Lock()
        self._items: list[tuple[float, list[dict]]] = []
        self._keep = keep
        self.received = 0
        self._node = node_cls()
        if not self._node.subscribe(self._pb2.AnnotatedAxisAligned2DBox_V, topic, self._on_boxes):
            raise SystemExit(f"토픽 구독 실패: {topic}")

    def _on_boxes(self, msg) -> None:
        stamp = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        boxes = [{"label": int(b.label),
                  "box": [b.box.min_corner.x, b.box.min_corner.y, b.box.max_corner.x, b.box.max_corner.y]}
                 for b in msg.annotated_box]
        with self._lock:
            if self._items and stamp < self._items[-1][0] - 1.0:
                self._items.clear()  # 시뮬레이션 재시작
            self._items.append((stamp, boxes))
            del self._items[: -self._keep]
            self.received += 1

    def nearest(self, sim_t: float, tolerance: float = 0.11):
        """(정답 박스, 시각 차이). sim_t 와 가장 가까운 것을 고르며, 허용 오차 안에 없으면 (None, 차이)."""
        with self._lock:
            if not self._items:
                return None, float("inf")
            stamp, boxes = min(self._items, key=lambda item: abs(item[0] - sim_t))
        dt = abs(stamp - sim_t)
        return (boxes if dt <= tolerance else None), dt

    def latest(self) -> float | None:
        """가장 최근에 받은 정답의 시각."""
        with self._lock:
            return self._items[-1][0] if self._items else None

    def wait_nearest(self, sim_t: float, tolerance: float, max_wait: float):
        """nearest 와 같되, 정답이 아직 그 시각까지 도착하지 않았으면 잠깐 기다린다.

        정답 센서는 카메라 영상보다 늦게 도착한다 (같은 장면을 한 번 더 그려야 해서). 느린 PC 일수록 차이가 크다.
        정답이 이미 그 시각을 지나갔는데 맞는 것이 없으면, 그 프레임에는 정답이 없는 것이므로 기다리지 않는다.
        """
        deadline = time.time() + max_wait
        while True:
            boxes, dt = self.nearest(sim_t, tolerance)
            if boxes is not None or time.time() >= deadline:
                return boxes, dt
            newest = self.latest()
            if newest is not None and newest >= sim_t + tolerance:
                return boxes, dt
            if not self.expects(sim_t, tolerance):
                return boxes, dt
            time.sleep(0.01)

    def period(self) -> float | None:
        """정답이 나오는 간격(초). 아직 몇 개 못 받았으면 None."""
        with self._lock:
            stamps = [s for s, _ in self._items[-12:]]
        gaps = sorted(b - a for a, b in zip(stamps, stamps[1:]) if b - a > 1e-6)
        return gaps[len(gaps) // 2] if len(gaps) >= 3 else None

    def expects(self, sim_t: float, tolerance: float) -> bool:
        """이 시각에 맞는 정답이 앞으로 올 수 있는가.

        정답 센서는 카메라보다 드물게 찍는다 (예: 카메라 30Hz, 정답 10Hz). 정답이 찍히는 시각은 일정한 간격으로
        이어지므로, 그 사이에 낀 프레임은 기다려도 정답이 오지 않는다. 그런 프레임은 기다리지 않게 한다.
        간격을 아직 모르면 올 수 있다고 본다.
        """
        period, newest = self.period(), self.latest()
        if period is None or newest is None:
            return True
        steps = round((sim_t - newest) / period)
        return abs(newest + steps * period - sim_t) <= tolerance


def run_and_exit(main) -> None:
    """main() 을 실행한 뒤 프로세스를 즉시 끝낸다.

    Gazebo 파이썬 바인딩은 구독 중인 상태로 파이썬이 정상 종료 절차를 밟으면
    'pybind11 ... GIL' 오류와 함께 비정상 종료(core dumped)할 때가 있다.
    결과 파일을 모두 닫은 뒤 그 절차를 건너뛰어 이를 피한다.
    """
    code = 0
    try:
        main()
    except SystemExit as exc:
        if isinstance(exc.code, int):
            code = exc.code
        elif exc.code is not None:
            print(exc.code, file=sys.stderr)
            code = 1
    except KeyboardInterrupt:
        print("\n중단됨")
        code = 130
    except Exception:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
