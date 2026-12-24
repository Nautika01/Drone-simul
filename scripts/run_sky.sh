#!/usr/bin/env bash
# 하늘 감시 월드 실행: 지상 카메라 + 날아다니는 멀티콥터·고정익·VTOL 표적. PX4 와 QGC 는 필요 없다.
# 사용: bash scripts/run_sky.sh
#   ENV=dusk bash scripts/run_sky.sh             # 환경 프리셋 (day overcast dusk night desert snow sea)
#   TARGETS=8 SEED=3 bash scripts/run_sky.sh     # 표적 8대를 무작위로 배치 (SEED 가 같으면 같은 배치)
#   SCHEME=2class bash scripts/run_sky.sh        # VTOL 을 고정익형으로 채점 (2종 모델을 평가할 때)
#   HEADLESS=1 bash scripts/run_sky.sh           # Gazebo 창 없이 실행
#   CONFIG=내설정.json bash scripts/run_sky.sh    # config/sky.json 대신 다른 설정 파일
#   APPROACH=4 bash scripts/run_sky.sh           # 카메라로 곧장 다가오는 표적 4대 추가 (시작 30초 뒤부터 90초 동안 차례로 도착)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
source "$REPO_DIR/scripts/gpu.sh"
MODELS_DIR="${MODELS_DIR:-$PX4_DIR/Tools/simulation/gz/models}"

if [ ! -d "$MODELS_DIR" ]; then
  echo "PX4 기체 모델 폴더가 없습니다: $MODELS_DIR  ->  먼저 bash scripts/setup_px4.sh" >&2
  exit 1
fi

if pgrep -x px4 >/dev/null || pgrep -f "gz sim" >/dev/null; then
  echo "실행 중인 시뮬레이션을 종료하고 다시 시작합니다..."
  pkill -x px4 2>/dev/null || true
  pkill -f "gz sim" 2>/dev/null || true
  sleep 2
  pkill -9 -x px4 2>/dev/null || true
  pkill -9 -f "gz sim" 2>/dev/null || true
  sleep 1
fi

# Gazebo 의 파이썬 도구는 시스템 파이썬을 쓴다. 가상환경(.venv)이 켜진 탭에서 실행해도 영향이 없게 한다
if [ -n "${VIRTUAL_ENV:-}" ]; then
  PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -vxF "$VIRTUAL_ENV/bin" | paste -sd: -)"
  export PATH
  unset VIRTUAL_ENV
fi

ARGS=(--models-dir "$MODELS_DIR" --env "${ENV:-day}" --scheme "${SCHEME:-3class}" --seed "${SEED:-0}")
if [ -n "${CONFIG:-}" ]; then
  ARGS+=(--config "$CONFIG")
fi
ARGS+=(--location "${LOCATION:-seoul}")
if [ -n "${APPROACH:-}" ]; then
  ARGS+=(--approach "$APPROACH" --approach-window "${APPROACH_WINDOW:-90}" --approach-delay "${APPROACH_DELAY:-30}")
fi
if [ -n "${TARGETS:-}" ]; then
  ARGS+=(--random "$TARGETS")
fi
python3 "$REPO_DIR/scripts/make_sky_world.py" "${ARGS[@]}"

# 표적의 겉모습(메쉬)을 PX4 기체 모델 폴더에서 읽어 온다
export GZ_SIM_RESOURCE_PATH="$MODELS_DIR${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"

echo "카메라 토픽: /sky_cam/image   정답 토픽: /gt_boxes"
echo "다른 탭에서:  python3 src/detect.py --model <가중치> --save-dataset sky   (종료는 Ctrl+C)"
if [ "${HEADLESS:-0}" = "1" ]; then
  exec gz sim -s -r --headless-rendering "$REPO_DIR/worlds/sky.sdf"
else
  exec gz sim -r "$REPO_DIR/worlds/sky.sdf"
fi
