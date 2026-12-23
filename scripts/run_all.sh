#!/usr/bin/env bash
# 밀린 작업을 차례로 실행하고 결과를 Windows 쪽 공유 폴더로 복사한다. 돌려 두고 자리를 비워도 된다.
#   1) 학습한 모델을 시험용 이미지로 채점
#   2) 지금까지의 시뮬 실행 기록을 공유 폴더로 복사 (환경 변화 감지 검증용)
#   3) 하늘 감시 월드를 낮 시간대의 여러 조건으로 돌려 표로 정리 (가장 오래 걸린다. 조합 13개)
#   4) 결과와 기록을 공유 폴더로 복사
# 한 단계가 실패해도 다음 단계로 넘어간다. 전체 기록은 공유 폴더의 results/run_all.log 에 남는다.
#
# 사용:  cd ~/Drone-simul && git pull && bash scripts/run_all.sh
#   MODEL=models/다른모델/weights/best.pt DATA=aircraft_2class SCHEME=2class bash scripts/run_all.sh
#   SHARE=/mnt/c/Users/이름/Downloads/aircraft_report bash scripts/run_all.sh   # 공유 폴더를 직접 지정
#   SKIP_SWEEP=1 bash scripts/run_all.sh                                        # 일괄 실험은 건너뜀
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
DATA="${DATA:-aircraft_2class}"
SCHEME="${SCHEME:-2class}"
MODEL="${MODEL:-models/$DATA/weights/best.pt}"

if [ -z "${SHARE:-}" ]; then
  WIN_HOME="$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')"
  if [ -n "$WIN_HOME" ] && command -v wslpath >/dev/null; then
    SHARE="$(wslpath "$WIN_HOME")/Downloads/aircraft_report"
  elif [ -d "/mnt/c/Users/$USER/Downloads" ]; then
    SHARE="/mnt/c/Users/$USER/Downloads/aircraft_report"   # Windows 사용자 이름이 WSL 과 같은 경우
  else
    SHARE="$REPO_DIR/share"
    echo "[주의] Windows 다운로드 폴더를 찾지 못해 $SHARE 에 저장합니다. SHARE=<경로> 로 직접 지정할 수 있습니다."
  fi
fi
OUT="$SHARE/results"
mkdir -p "$OUT" "$SHARE/runs"
LOG="$OUT/run_all.log"
exec > >(tee "$LOG") 2>&1
echo "시작: $(date '+%F %T')   모델: $MODEL   결과 폴더: $OUT"

if [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

# 진행 상황이 끝날 때 한꺼번에 나오지 않고 그때그때 화면에 보이게 한다
export PYTHONUNBUFFERED=1

step() { echo; echo "=================== $1 ==================="; }

step "1/4 시험용 이미지로 채점"
if [ -f "$MODEL" ] && [ -d "datasets/$DATA" ]; then
  python3 src/evaluate.py --model "$MODEL" --data "$DATA" 2>&1 | grep -v "^val: \|Scanning\|it/s\]" | tee "$OUT/evaluate.txt" \
    || echo "[실패] 채점"
  cp "$(dirname "$(dirname "$MODEL")")/evaluation_$DATA.json" "$OUT/" 2>/dev/null
  cp "$(dirname "$(dirname "$MODEL")")/results.csv" "$OUT/training_results.csv" 2>/dev/null
else
  echo "[건너뜀] 모델($MODEL) 또는 데이터셋(datasets/$DATA)이 없습니다. 학습이 끝났는지 확인하세요."
fi

step "2/4 시뮬 실행 기록 복사"
copied=0
for d in runs/*/; do
  [ -f "$d/frames.jsonl" ] || continue
  n="$(basename "$d")"
  mkdir -p "$SHARE/runs/$n"
  cp "$d"/frames.jsonl "$d"/truth.jsonl "$d"/meta.json "$d"/objects.json "$d"/drift.jsonl "$SHARE/runs/$n/" 2>/dev/null
  copied=$((copied + 1))
done
echo "실행 기록 ${copied}개 복사 -> $SHARE/runs"

step "3/4 환경별 일괄 실험"
if [ "${SKIP_SWEEP:-0}" = "1" ]; then
  echo "[건너뜀] SKIP_SWEEP=1"
elif [ ! -f "$MODEL" ]; then
  echo "[건너뜀] 모델이 없습니다: $MODEL"
else
  GUI_FLAG=()
  # 창 없는 실행과 창을 띄운 실행 중 어느 쪽이 되는지, 어느 쪽이 빠른지 짧게 재 본다.
  # 창 없는 실행은 PC 에 따라 GPU 를 못 쓰고 훨씬 느려질 수 있다 (되긴 하지만 몇 배 오래 걸린다)
  probe() {   # $1 = 기록 파일, 나머지 = sweep.py 에 더 줄 옵션.  시뮬 속도(배)를 출력한다. 실패하면 0
    local file="$1"; shift
    python3 scripts/sweep.py --model "$MODEL" --scheme "$SCHEME" --envs day --seeds 1 --targets 4 --approach 0 \
        --duration 15 --no-drift --out "$REPO_DIR/runs/_probe" ${SKY_CONFIG:+--config "$SKY_CONFIG"} "$@" > "$file" 2>&1
    local speed
    speed="$(grep -o '시뮬 속도 [0-9.]*' "$file" | tail -1 | grep -o '[0-9.]*$')"
    if grep -q "완료:" "$file"; then echo "${speed:-0.01}"; else echo 0; fi
  }
  HEADLESS_SPEED="$(probe "$OUT/sweep_probe_headless.txt")"
  echo "창 없는 실행: 시뮬 속도 ${HEADLESS_SPEED}배 (0 = 실행 안 됨)"
  if awk -v s="$HEADLESS_SPEED" 'BEGIN { exit !(s < 0.3) }'; then
    GUI_SPEED="$(probe "$OUT/sweep_probe_gui.txt" --gui)"
    echo "창을 띄운 실행: 시뮬 속도 ${GUI_SPEED}배"
    if awk -v g="$GUI_SPEED" -v h="$HEADLESS_SPEED" 'BEGIN { exit !(g > h) }'; then
      echo "창을 띄운 쪽이 빨라서 그 방식으로 진행합니다 (Gazebo 창이 떴다 사라지기를 반복합니다)"
      GUI_FLAG=(--gui)
    fi
  fi
  if [ "$HEADLESS_SPEED" = "0" ] && [ "${GUI_SPEED:-0}" = "0" ]; then
    echo "[실패] 하늘 감시 월드를 실행하지 못해 일괄 실험을 건너뜁니다."
    echo "       기록: $OUT/sweep_probe_headless.txt, $OUT/sweep_probe_gui.txt"
    tail -5 "$OUT/sweep_probe_headless.txt"
  else
    # 운용 범위는 낮: 낮 안에서의 변화를 돌고, 밤은 '범위 밖 경고가 뜨는지' 확인용으로 한 번만 돈다
    python3 scripts/sweep.py --model "$MODEL" --scheme "$SCHEME" \
      --envs "${ENVS:-day,overcast,frontlight,backlight,pale,storm}" --scope-check "${SCOPE_CHECK-night}" \
      --seeds "${SEEDS:-1,2}" --targets "${TARGETS:-8}" --approach "${APPROACH:-3}" --duration "${DURATION:-90}" \
      ${SKY_CONFIG:+--config "$SKY_CONFIG"} "${GUI_FLAG[@]}" 2>&1 | tee "$OUT/sweep.txt" || echo "[실패] 일괄 실험"
  fi
  for d in $(ls -d runs/*/ 2>/dev/null | tail -16); do
    [ -f "$d/objects.json" ] && python3 src/range_report.py "$d" > "$d/range_report.txt" 2>/dev/null
  done
fi

step "4/4 결과 복사"
cp runs/sweep_*.csv "$OUT/" 2>/dev/null
for d in runs/*/; do
  [ -f "$d/frames.jsonl" ] || [ -f "$d/truth.jsonl" ] || continue
  n="$(basename "$d")"
  mkdir -p "$SHARE/runs/$n"
  cp "$d"/frames.jsonl "$d"/truth.jsonl "$d"/meta.json "$d"/objects.json "$d"/drift.jsonl "$d"/alerts.jsonl \
     "$d"/range_report.txt "$d"/range_report.json "$SHARE/runs/$n/" 2>/dev/null
  # 눈으로 확인할 사진 몇 장 (알림 사진 앞쪽 3장)
  ls "$d"/alerts/*.jpg 2>/dev/null | head -3 | while read -r f; do cp "$f" "$SHARE/runs/$n/" 2>/dev/null; done
done
echo
echo "끝: $(date '+%F %T')"
echo "결과 폴더: $OUT"
echo "이제 Claude 에게 '다 돌렸어' 라고 알려주면 결과를 직접 읽습니다."
