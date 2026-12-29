#!/usr/bin/env bash
# 드론 시점 시뮬 실행: 우리 드론(PX4)이 떠서 앞 카메라로 날아다니는 비행체를 찾는다. QGC 로 볼 수도, 조종할 수도 있다.
# 사용: bash scripts/run_air.sh
#   ALT=50 bash scripts/run_air.sh        # 우리 드론 고도 (m, 기본 20). 표적도 같은 만큼 올라간다
#   ENV=overcast bash scripts/run_air.sh  # 환경 프리셋 (config/environments.json)
#   AROUND=1 bash scripts/run_air.sh       # 표적이 우리 드론 둘레를 돈다 (둘러보는 비행: config/air_route_look.json)
#   ONLY=quad_far,plane_mid,bird_near bash scripts/run_air.sh   # 이 표적만 띄운다 (이름은 config/air.json)
#   HEADLESS=1, LOCATION=busan, GT=0 은 run_sim.sh 와 같다
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
LOCATION="${LOCATION:-seoul}"

python3 "$REPO_DIR/scripts/make_air_world.py" --px4-dir "$PX4_DIR" --altitude "${ALT:-20}" --env "${ENV:-day}" \
  --scheme "${SCHEME:-2class}" --location "$LOCATION" --only "${ONLY:-}" ${AROUND:+--around}
eval "$(python3 "$REPO_DIR/scripts/location.py" "$LOCATION")"

echo "다른 탭에서:  python3 src/detect.py --model <가중치> --fly worlds/air_route.json   (q 로 끝내면 드론이 돌아온다)"
# 카메라를 25cm 앞으로 옮긴다. 원래 자리에서는 우리 드론의 프로펠러가 화면에 걸려 비행체로 잘못 탐지된다
WORLD=air CAMERA_FORWARD=0.25 exec bash "$REPO_DIR/scripts/run_sim.sh"
