#!/usr/bin/env bash
# WSL2 Ubuntu 안에서 한 번만 실행: PX4 + Gazebo 설치, 파이썬 환경 구성.
# 사용: bash scripts/setup_px4.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"

case "$REPO_DIR" in
  /mnt/*) echo "[경고] 이 저장소가 Windows 드라이브($REPO_DIR)에 있습니다. WSL 홈(~) 아래로 옮기면 훨씬 빠릅니다." ;;
esac

echo "== 1/3 PX4 소스 받기 ($PX4_DIR) =="
if [ ! -d "$PX4_DIR/.git" ]; then
  git clone https://github.com/PX4/PX4-Autopilot.git --recursive "$PX4_DIR"
else
  echo "이미 있음 - 건너뜀"
fi

echo "== 2/3 PX4 개발 환경 + Gazebo 설치 (sudo 비밀번호 필요, 수십 분 걸릴 수 있음) =="
# --no-nuttx: 실제 비행 컨트롤러용 툴체인은 시뮬레이션에 필요 없어서 제외
bash "$PX4_DIR/Tools/setup/ubuntu.sh" --no-nuttx

echo "== 3/3 파이썬 환경 (카메라 수신 + 탐지) =="
sudo apt-get install -y python3-venv python3-gz-transport13 python3-gz-msgs10
# Gazebo 파이썬 바인딩은 apt 로만 설치되므로 --system-site-packages 가 필요하다
python3 -m venv --system-site-packages "$REPO_DIR/.venv"
"$REPO_DIR/.venv/bin/pip" install --upgrade pip
"$REPO_DIR/.venv/bin/pip" install -r "$REPO_DIR/requirements.txt"

cat <<EOF

설치 완료. 이제 WSL 을 한 번 재시작하세요:
  1) 이 터미널에서:        exit
  2) Windows 명령 프롬프트: wsl --shutdown
  3) 다시 Ubuntu 를 열고:   cd $REPO_DIR && bash scripts/run_sim.sh
EOF
