#!/usr/bin/env bash
# 시뮬레이션 실행: PX4 SITL + Gazebo + 카메라 드론.
# 사용: bash scripts/run_sim.sh
#   WORLD=default bash scripts/run_sim.sh            # 물체 없는 기본 월드
#   MODEL=gz_x500_mono_cam_down bash scripts/run_sim.sh   # 아래를 보는 카메라
#   HEADLESS=1 bash scripts/run_sim.sh               # Gazebo 창 없이 실행
#   GT=0 bash scripts/run_sim.sh                     # 정답 센서 없이 실행
#   OBJECTS=config/objects_b.json bash scripts/run_sim.sh   # 다른 물체 배치(평가용)
#   ENV=dusk bash scripts/run_sim.sh                 # 환경 프리셋 (day overcast dusk night desert snow sea)
#   SEED=3 bash scripts/run_sim.sh                   # 물체 배치를 무작위로 (숫자가 같으면 같은 배치)
#   SEED=3 VEHICLES=6 PEOPLE=3 BUILDINGS=8 bash scripts/run_sim.sh
#   LOCATION=busan bash scripts/run_sim.sh           # 지도상 위치 (기본: seoul). seoul incheon daejeon daegu gwangju busan jeju zurich
#   LOCATION=36.35,127.38,60 bash scripts/run_sim.sh # 위도,경도[,해발고도] 로 직접 지정
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
source "$REPO_DIR/scripts/gpu.sh"
WORLD="${WORLD:-atr_test}"
MODEL="${MODEL:-gz_x500_mono_cam}"

if [ ! -d "$PX4_DIR" ]; then
  echo "PX4 가 없습니다: $PX4_DIR  ->  먼저 bash scripts/setup_px4.sh" >&2
  exit 1
fi

# 이미 떠 있는 시뮬레이션이 있으면 새로 띄울 수 없으므로 먼저 종료한다
if pgrep -x px4 >/dev/null || pgrep -f "gz sim" >/dev/null; then
  echo "실행 중인 시뮬레이션을 종료하고 다시 시작합니다..."
  pkill -x px4 2>/dev/null || true
  pkill -f "gz sim" 2>/dev/null || true
  sleep 2
  pkill -9 -x px4 2>/dev/null || true
  pkill -9 -f "gz sim" 2>/dev/null || true
  sleep 1
fi

# PX4 빌드는 시스템 파이썬을 써야 한다. 탐지용 가상환경(.venv)이 켜진 탭에서 실행해도 영향이 없게 한다
if [ -n "${VIRTUAL_ENV:-}" ]; then
  PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -vxF "$VIRTUAL_ENV/bin" | paste -sd: -)"
  export PATH
  unset VIRTUAL_ENV
fi

# 테스트 월드는 config/objects.json 을 반영하도록 매번 다시 만든다 (PX4 기본 월드는 건드리지 않음)
WORLD_FILE="$PX4_DIR/Tools/simulation/gz/worlds/$WORLD.sdf"
if [ "$WORLD" = "atr_test" ] || [ ! -f "$WORLD_FILE" ]; then
  # 이번 실행에 쓴 배치를 active.json 으로 남겨, 탐지·채점 쪽이 같은 라벨 정보를 읽게 한다
  OBJECTS_FILE="${OBJECTS:-$REPO_DIR/config/objects.json}"
  case "$OBJECTS_FILE" in /*) ;; *) OBJECTS_FILE="$REPO_DIR/$OBJECTS_FILE" ;; esac
  if [ -n "${SEED:-}" ]; then
    # 기준 배치의 모델들을 재료로, 비행 경로를 피해 무작위로 다시 놓는다
    LAYOUT_ARGS=(--seed "$SEED" --base "$OBJECTS_FILE" --buildings "${BUILDINGS:-4}")
    [ -n "${VEHICLES:-}" ] && LAYOUT_ARGS+=(--vehicles "$VEHICLES")
    [ -n "${PEOPLE:-}" ] && LAYOUT_ARGS+=(--people "$PEOPLE")
    python3 "$REPO_DIR/scripts/make_layout.py" "${LAYOUT_ARGS[@]}"
    OBJECTS_FILE="$REPO_DIR/config/layout_seed$SEED.json"
  fi
  if [ ! -f "$OBJECTS_FILE" ]; then
    echo "물체 배치 파일이 없습니다: $OBJECTS_FILE" >&2
    exit 1
  fi
  cp "$OBJECTS_FILE" "$REPO_DIR/config/active.json"
  echo "물체 배치: $OBJECTS_FILE"
  python3 "$REPO_DIR/scripts/make_world.py" --px4-dir "$PX4_DIR" --name "$WORLD" --config "$REPO_DIR/config/active.json" \
    --env "${ENV:-default}" --location "${LOCATION:-seoul}"
  # PX4 버전에 따라 월드 파일의 좌표 대신 환경 변수를 쓰기도 해서 같은 값을 넘겨 둔다
  eval "$(python3 "$REPO_DIR/scripts/location.py" "${LOCATION:-seoul}")"
fi

# 정답 센서: 탐지 결과 채점용. 문제가 생기면 GT=0 으로 끄고 실행
if [ "${GT:-1}" = "1" ]; then
  python3 "$REPO_DIR/scripts/gt_sensor.py" --px4-dir "$PX4_DIR" --camera-forward "${CAMERA_FORWARD:-0}"
else
  python3 "$REPO_DIR/scripts/gt_sensor.py" --px4-dir "$PX4_DIR" --camera-forward "${CAMERA_FORWARD:-0}" --remove
fi

echo "WSL IP (Windows 쪽 QGC 연결용): $(hostname -I | awk '{print $1}')  포트 18570"
echo "모델: $MODEL / 월드: $WORLD  (첫 실행은 빌드 때문에 오래 걸림)"

# PX4 와 Gazebo 는 한쪽만 꺼지면 다른 쪽이 그대로 남는다. Gazebo 가 죽으면 알리고 PX4 도 끄며, 끝날 때는 둘 다 정리한다
SERVER="gz sim.*-s .*/worlds/$WORLD.sdf"
(
  until pgrep -f "$SERVER" >/dev/null; do sleep 2; done
  while pgrep -f "$SERVER" >/dev/null; do sleep 2; done
  echo "[오류] Gazebo 가 꺼져서 PX4 도 종료합니다. 창을 닫지 않았는데 이 메시지가 나왔다면 비정상 종료입니다." >&2
  pkill -x px4
) &
WATCHDOG=$!
cleanup() {
  kill "$WATCHDOG" 2>/dev/null || true
  pkill -x px4 2>/dev/null || true
  pkill -f "$SERVER" 2>/dev/null || true
  for _ in 1 2 3 4 5; do
    pgrep -f "$SERVER" >/dev/null || return 0
    sleep 1
  done
  pkill -9 -f "$SERVER" 2>/dev/null || true
}
trap cleanup EXIT

cd "$PX4_DIR"
PX4_GZ_WORLD="$WORLD" make px4_sitl "$MODEL"
