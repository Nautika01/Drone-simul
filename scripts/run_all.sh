#!/usr/bin/env bash
# 밀린 작업을 차례로 실행하고 결과를 Windows 쪽 공유 폴더로 복사한다. 돌려 두고 자리를 비워도 된다.
#   1) 학습한 모델을 시험용 이미지로 채점
#   2) 지금까지의 시뮬 실행 기록을 공유 폴더로 복사 (환경 변화 감지 검증용)
#   3) 하늘 감시 월드를 여러 환경으로 돌려 표로 정리 (가장 오래 걸린다)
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
  else
    SHARE="$REPO_DIR/share"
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
  # 창 없는 실행이 이 PC 에서 되는지 짧게 확인하고, 안 되면 창을 띄우는 방식으로 바꾼다
  python3 scripts/sweep.py --model "$MODEL" --scheme "$SCHEME" --envs day --seeds 1 --targets 4 --approach 0 \
      --duration 8 --no-drift --out "$REPO_DIR/runs/_probe" ${SKY_CONFIG:+--config "$SKY_CONFIG"} > "$OUT/sweep_probe.txt" 2>&1
  if grep -q "완료:" "$OUT/sweep_probe.txt"; then
    echo "창 없는 실행 확인됨"
  else
    echo "창 없는 실행이 되지 않아 Gazebo 창을 띄우는 방식으로 진행합니다"
    GUI_FLAG=(--gui)
  fi
  python3 scripts/sweep.py --model "$MODEL" --scheme "$SCHEME" --envs "${ENVS:-day,overcast,dusk,night}" \
    --seeds "${SEEDS:-1,2}" --targets "${TARGETS:-8}" --approach "${APPROACH:-3}" --duration "${DURATION:-90}" \
    ${SKY_CONFIG:+--config "$SKY_CONFIG"} "${GUI_FLAG[@]}" 2>&1 | tee "$OUT/sweep.txt" || echo "[실패] 일괄 실험"
  for d in $(ls -d runs/*/ 2>/dev/null | tail -12); do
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
