#!/usr/bin/env bash
# 시뮬레이션 실행: PX4 SITL + Gazebo + 카메라 드론.
# 사용: bash scripts/run_sim.sh
#   WORLD=default bash scripts/run_sim.sh            # 물체 없는 기본 월드
#   MODEL=gz_x500_mono_cam_down bash scripts/run_sim.sh   # 아래를 보는 카메라
#   HEADLESS=1 bash scripts/run_sim.sh               # Gazebo 창 없이 실행
#   GT=0 bash scripts/run_sim.sh                     # 정답 센서 없이 실행
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
WORLD="${WORLD:-atr_test}"
MODEL="${MODEL:-gz_x500_mono_cam}"

if [ ! -d "$PX4_DIR" ]; then
  echo "PX4 가 없습니다: $PX4_DIR  ->  먼저 bash scripts/setup_px4.sh" >&2
  exit 1
fi

# 테스트 월드는 config/objects.json 을 반영하도록 매번 다시 만든다 (PX4 기본 월드는 건드리지 않음)
WORLD_FILE="$PX4_DIR/Tools/simulation/gz/worlds/$WORLD.sdf"
if [ "$WORLD" = "atr_test" ] || [ ! -f "$WORLD_FILE" ]; then
  python3 "$REPO_DIR/scripts/make_world.py" --px4-dir "$PX4_DIR" --name "$WORLD"
fi

# 정답 센서: 탐지 결과 채점용. 문제가 생기면 GT=0 으로 끄고 실행
if [ "${GT:-1}" = "1" ]; then
  python3 "$REPO_DIR/scripts/gt_sensor.py" --px4-dir "$PX4_DIR"
else
  python3 "$REPO_DIR/scripts/gt_sensor.py" --px4-dir "$PX4_DIR" --remove
fi

echo "WSL IP (Windows 쪽 QGC 연결용): $(hostname -I | awk '{print $1}')  포트 18570"
echo "모델: $MODEL / 월드: $WORLD  (첫 실행은 빌드 때문에 오래 걸림)"

cd "$PX4_DIR"
PX4_GZ_WORLD="$WORLD" make px4_sitl "$MODEL"
