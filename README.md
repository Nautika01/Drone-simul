# Drone-simul

드론 시뮬레이션에서 카메라 영상을 받아 객체 탐지를 돌려보는 최소 구성.
시뮬레이션으로 탐지 모델을 학습·평가하고, 오탐/미탐과 검토 필요 이벤트를 담당자에게 전달하는 흐름을
처음부터 끝까지 한 번 돌려보는 것이 목표다.

```
[Windows]                         [WSL2 Ubuntu]
QGroundControl  <-- MAVLink -->   PX4 SITL (가상 비행 컨트롤러)
(조종, 미션)       UDP 18570            |
                                  Gazebo (물리 + 카메라 렌더링)
                                        | 카메라 영상 (gz-transport)
                                  src/view_camera.py  영상 확인
                                  src/detect.py       YOLO 탐지 + 추적 + 정답 채점
                                  app/review.py       담당자 검토 화면
```

- **PX4 SITL**: 실제 드론에 들어가는 비행 제어 소프트웨어를 PC에서 그대로 실행한 것
- **Gazebo**: 드론 물리와 카메라 영상을 계산하는 시뮬레이터
- **QGC**: 가상 드론에 이륙/미션 명령을 보내는 관제 화면. 실제 드론일 때와 사용법이 같다

> 2026-12 기준 PX4 `main` 브랜치와 공식 문서를 보고 작성했다. PX4 버전에 따라 세부가 다를 수 있다.

## 상공 표적 탐지: 지금까지 한 것 (2026-12-24)

| 내용 | 문서 |
|---|---|
| **1차 모델 결과** (YOLOv8n, 시험용 mAP50 0.770) | [RESULTS.md](docs/aircraft_3class_v1/RESULTS.md) |
| 데이터 분석 (21,763장) | [EDA.md](docs/aircraft_3class_v1/EDA.md) |
| 데이터 출처와 정제 과정 | [PROCESS.md](docs/aircraft_3class_v1/PROCESS.md) |
| 정제 코드 (중복 제거 포함) | [data/prepare.py](data/prepare.py) |
| 학습·채점 코드 | [src/train.py](src/train.py), [src/evaluate.py](src/evaluate.py) |

클래스 번호는 **0 회전익(multirotor), 1 고정익(fixed_wing), 2 새(bird)** 이다. 사진 데이터와 모델 파일은 저장소에 없고 팀 드라이브로 공유한다.

## 밀린 작업 한 번에 돌리기

학습이 끝난 뒤, 채점 → 실행 기록 복사 → 환경별 일괄 실험 → 결과 복사를 차례로 실행한다. 돌려 두고 자리를 비워도 된다.

```bash
cd ~/Drone-simul && git pull && bash scripts/run_all.sh
```

결과는 Windows 의 `다운로드\aircraft_report\results` 에 모인다 (`run_all.log` 에 전체 기록). 한 단계가 실패해도 다음으로 넘어간다.
일괄 실험 전에 Gazebo 를 창 없이 돌리는 방식과 창을 띄우는 방식을 짧게 재 보고 빠른 쪽을 쓴다
(창 없는 방식은 PC 에 따라 GPU 를 쓰지 못해 몇 배 느릴 수 있다).

## 매번 실행하는 순서 (설치가 끝난 뒤)

우분투 탭 두 개를 쓴다.

```bash
# 탭 1 (시뮬 탭): 시뮬레이션. 켜둔 채로 둔다
cd ~/Drone-simul && git pull && bash scripts/run_sim.sh

# 탭 2 (탐지 탭): 자동 비행 + 탐지 + 채점. 5~7분 뒤 스스로 끝난다
cd ~/Drone-simul && source .venv/bin/activate
python3 src/detect.py --fly

python3 src/analyze.py        # 기준값별 분석
bash scripts/review.sh        # 담당자 검토 화면 (브라우저에서 http://localhost:8501)
```

저장소를 새로 받은 뒤(`git pull`)에는 탭 2에서 `pip install -r requirements.txt` 를 한 번 실행한다.

## 0. 준비물 (Windows)

- Windows 11 (또는 WSL GUI가 되는 Windows 10 최신 빌드), 디스크 여유 30GB 이상
- 최신 그래픽 드라이버
- [QGroundControl Windows 버전](https://docs.qgroundcontrol.com/master/en/qgc-user-guide/getting_started/download_and_install.html)

## 1. WSL2 + Ubuntu 설치

관리자 권한 명령 프롬프트(cmd)에서:

```bat
wsl --install -d Ubuntu-24.04
```

재부팅 후 Ubuntu 사용자 이름과 비밀번호를 만든다. 이후 작업은 전부 Ubuntu 터미널에서 한다.

## 2. 이 저장소 받기 + 설치

반드시 WSL 홈(`~`) 아래에 받는다. `/mnt/c/...` 같은 Windows 드라이브에서는 빌드가 매우 느리다.

```bash
cd ~
git clone https://github.com/Nautika01/Drone-simul.git
cd Drone-simul
bash scripts/setup_px4.sh
```

PX4 소스, Gazebo Harmonic, 파이썬 환경(`.venv`)이 설치된다. 끝나면 안내대로 WSL을 재시작한다
(`exit` → Windows cmd에서 `wsl --shutdown` → Ubuntu 다시 열기).

## 3. 시뮬레이션 실행

```bash
cd ~/Drone-simul
bash scripts/run_sim.sh
```

- 첫 실행은 PX4 빌드와 물체 모델 다운로드 때문에 10분 이상 걸릴 수 있다.
- Gazebo 창에 드론과 그 앞에 놓인 차량 3대, 사람 모형 1개가 보이면 성공이다.
- 터미널에 `pxh>` 프롬프트가 뜬다. 여기에 `commander takeoff` 를 입력하면 이륙한다.

| 실행 옵션 | 의미 |
|---|---|
| `WORLD=default bash scripts/run_sim.sh` | 물체 없는 기본 월드 |
| `MODEL=gz_x500_mono_cam_down bash scripts/run_sim.sh` | 아래를 보는 카메라 드론 |
| `HEADLESS=1 bash scripts/run_sim.sh` | Gazebo 창 없이 실행(가벼움) |
| `GT=0 bash scripts/run_sim.sh` | 정답 센서 없이 실행 (7번 참고) |

## 4. QGC 연결 (Windows)

WSL의 IP는 재시작할 때마다 바뀐다. `run_sim.sh` 가 시작할 때 IP를 출력해 준다
(직접 확인: `ip addr | grep eth0`).

1. QGC → Application Settings → Comm Links → Add
2. Type: **UDP**, Port: **18570**, Server Address: **`<WSL IP>:18570`**
3. 저장 후 Connect

연결되면 QGC 지도에 드론이 나타난다. Fly 화면에서 Takeoff, Plan 화면에서 웨이포인트 미션을 만들어 올릴 수 있다.

> QGC 화면에는 이 드론의 카메라 영상이 나오지 않는다(PX4 문서에 미지원으로 명시). 영상은 아래 5번 방법으로 본다.

## 5. 카메라 영상 확인

시뮬레이션을 켜 둔 채로 **새 Ubuntu 터미널**에서:

```bash
cd ~/Drone-simul
source .venv/bin/activate
python3 src/view_camera.py --list      # 카메라 토픽 확인
python3 src/view_camera.py             # 영상 창 (q 종료)
python3 src/view_camera.py --save 30   # 30프레임마다 captures/ 에 저장
```

Gazebo 창 오른쪽 위 메뉴(⋮)에서 "Image Display"를 추가해도 같은 영상을 볼 수 있다.

## 6. 객체 탐지 + 추적

```bash
python3 src/detect.py
```

사전학습된 YOLO 모델로 탐지하고, 같은 물체를 프레임 간에 추적해 **물체 한 개 = 이벤트 한 건**으로 묶는다.

- **알림**: 물체가 5프레임 연속 추적되는 즉시(약 1초) 한 줄이 찍힌다. "지금 이런 것이 보인다"는 빠른 통지다.
- **이벤트**: 물체가 화면에서 6초 이상 사라지면(또는 `q`/`Ctrl+C` 로 종료하면) 관측 전체를 정리해 닫는다.

```
[알림 #1] car 포착 · 신뢰도 0.82 · 확정 수준 (처음 보인 뒤 0.8초)
[이벤트 #1] car 확정 | 41.2초 관측, 198프레임, 최고 0.89
[이벤트 #2] car 검토 (low_confidence, class_conflict) | 12.0초 관측, 55프레임, 최고 0.57
```

| 상태 | 의미 |
|---|---|
| confirmed (확정) | 충분히 오래, 높은 신뢰도로, 한 가지 클래스로 관측됨 |
| review (검토) | 담당자 확인 필요. 이유가 `reasons` 에 기록됨 |
| noise (노이즈) | 몇 프레임 스치고 사라진 약한 탐지. 기록만 하고 전달하지 않음 |

| 검토 이유 | 의미 |
|---|---|
| `low_confidence` | 최고 신뢰도가 확정 기준(`--conf-high`, 기본 0.60)에 못 미침 |
| `unstable_confidence` | 기준을 넘긴 프레임이 전체의 30% 미만 |
| `class_conflict` | 프레임마다 클래스가 바뀜 (예: car ↔ truck) |
| `short_track` | 관측 프레임이 너무 적음 (`--min-frames`, 기본 5) |

결과는 `runs/<시각>/` 에 남는다.

- `events.jsonl`: 물체 한 개당 한 줄. 담당자에게 넘길 단위
- `alerts.jsonl`, `alerts/`: 알림 기록과 그 순간의 이미지
- `frames.jsonl`: 프레임별 원본 탐지 기록 (분석용)
- `review/`, `confirmed/`: 각 이벤트에서 신뢰도가 가장 높았던 순간의 이미지

화면의 박스에는 추적 번호가 `id3 car 0.82` 처럼 붙는다. 같은 물체인데 번호가 자꾸 바뀌면 추적이 끊기는 것이고,
그만큼 이벤트가 여러 건으로 쪼개진다. `--max-fps`(기본 15)를 올리면 추적이 안정되고, PC 가 버거우면 5 로 낮춘다. 화면의 30% 보다 큰 탐지는 버린다(`--max-box`).

한 사람에게 전신 박스와 상반신 박스가 함께 잡히는 식의 중복은, 다른 박스에 90% 이상 포함된 같은 종류의
약한 탐지를 버리는 방식으로 줄인다(`--merge-contained`, 0 이면 끔). 실제로 겹쳐 있는 물체를 지울 수도 있는 절충이다.

판정 규칙은 `src/events.py` 의 `Rules` 에 모여 있다.

사전학습 모델은 실제 사진으로 학습됐기 때문에 시뮬 영상에서는 놓치거나 틀리는 경우가 많다.
이게 정상이고, 다음 단계(시뮬 데이터로 학습, 오탐/미탐 분석)의 출발점이다.

## 7. 정답과 비교해 오탐/미탐 집계

시뮬레이터는 화면 속 물체가 무엇이고 어디 있는지 정확히 안다. `run_sim.sh` 는 드론 카메라 옆에
**정답 센서**(Gazebo 바운딩박스 카메라)를 함께 켜고, `detect.py` 는 탐지 결과를 그 정답과 비교해 채점한다.
탐지 모델은 정답을 보지 않는다. 채점에만 쓴다.

| 구분 | 의미 | 화면 표시 |
|---|---|---|
| 정탐 | 정답 물체를 같은 종류로 탐지 | 박스 옆에 `= car_pickup`, 정답 박스는 하늘색 가는 선 |
| 미탐 | 화면에 보이는데 탐지하지 못함 | 빨간 굵은 박스 `MISSED car_hatchback` |
| 오탐 | 정답에 없는 것을 탐지 | 자홍색 박스 `= FALSE ALARM` |

오탐은 다시 중복(같은 물체를 두 번), 종류 틀림(차량을 사람으로), 배경(아무것도 없는 곳)으로 나뉜다.
너무 작게 보이는 물체(12픽셀 미만)는 못 잡아도 미탐으로 세지 않는다.

정답 센서는 카메라(초당 30장)보다 느리게(초당 10번) 갱신된다. 드론이 움직이는 중에는 0.03초 차이로도
박스가 어긋나므로, 영상과 정답의 시각이 0.02초 안으로 맞는 프레임만 채점한다(`--truth-tolerance`).
그래서 처리한 프레임의 3분의 1 정도만 채점되는 것이 정상이다. 나머지 프레임도 탐지와 이벤트에는 그대로 쓰인다.

`q` 로 종료하면 물체별 탐지율과 오탐 건수가 요약되고, 이벤트 줄 끝에 정답이 붙는다.

```
[이벤트 #2] truck 검토 (low_confidence) | 47.8초 관측, 246프레임, 최고 0.53 -> 정답: car_pickup
[이벤트 #5] person 검토 (low_confidence) | 2.1초 관측, 9프레임, 최고 0.41 -> 정답 없음(오탐)

정답 비교 (채점한 프레임 246개)
  물체            보인 프레임   탐지됨   탐지율   평균 신뢰도
  car_hatchback        246        0      0%          -
  car_pickup           246      246    100%       0.51
```

신뢰도 기준을 얼마로 둘지는 다음 명령으로 본다. 기준별 정탐/오탐/미탐과 정밀도·재현율,
화면에 보이는 크기별 탐지율이 표로 나온다.

```bash
python3 src/analyze.py            # 가장 최근 실행 결과
```

추가로 남는 파일:

- `truth.jsonl`: 프레임별 채점 결과
- `missed/`, `false_alarm/`: 미탐·오탐 장면 이미지 (같은 대상은 5초에 한 장)

물체 배치와 정답 라벨은 `config/objects.json` 에서 바꾼다. 수정 후 시뮬레이션을 다시 실행하면 반영된다.
정답 센서 때문에 시뮬이 느려지거나 문제가 생기면 `GT=0 bash scripts/run_sim.sh` 로 끄고 실행한다
(PX4 의 카메라 모델 파일을 수정하는 방식이며, `GT=0` 으로 실행하면 원래대로 되돌린다).

## 8. 자동 비행

지도를 찍어가며 날리는 대신, 정해진 경로를 자동으로 돈다. 매번 같은 경로라서 모델이나 기준값을 바꿨을 때
전후를 공정하게 비교할 수 있다. QGC 는 없어도 되고, 켜 두면 지도에서 비행을 볼 수 있다.

```bash
python3 src/detect.py --fly                # 비행을 함께 시작하고, 착륙하면 탐지도 끝난다
python3 scripts/fly_route.py               # 비행만
python3 scripts/fly_route.py --dry-run     # 날지 않고 경유 지점만 출력
```

기본 경로(`config/route.json`)는 물체들의 중심을 바라보면서 반경 14m·고도 6m 로 한 바퀴,
반경 32m·고도 15m 로 한 바퀴 돈 뒤 출발점에 착륙한다. 시뮬 시간으로 약 4분이고,
시뮬이 실시간보다 느리게 도는 PC에서는 5~7분 걸린다.
드론 카메라는 앞을 보기 때문에 물체 위를 지나가는 대신 둘레를 돌며 안쪽을 보게 했다.
비행 중 탐지 창을 `q` 로 닫거나 `Ctrl+C` 를 누르면 드론은 출발점으로 복귀한다.

물체 배치(`config/objects.json`)를 바꾸면 경로가 물체나 나무에 닿지 않는지 `--dry-run` 으로 확인한다.

## 9. 시뮬 데이터로 모델 학습

정답 센서가 주는 박스를 그대로 학습 라벨로 쓴다. 사람이 라벨을 그릴 필요가 없다.

```bash
# 1) 데이터 모으기 (비행하면서 0.5초마다 한 장)
python3 src/detect.py --fly --save-dataset sim --label 기본모델

# 2) 학습. 끝나면 models/sim/weights/best.pt 가 생긴다
python3 src/train.py --data sim

# 3) 학습한 모델로 같은 경로를 다시 평가
python3 src/detect.py --model models/sim/weights/best.pt --fly --label 학습후

# 4) 전후 비교
python3 src/analyze.py --last 2
```

데이터는 `datasets/sim/` 에 쌓이고, 여러 번 비행하면 계속 추가된다.
검증용(val) 데이터는 시간을 10초 단위로 끊어 5구간 중 1구간을 통째로 떼어 만든다
(연속 프레임은 서로 거의 같아서 프레임 단위로 섞으면 점수가 부풀려진다).

**학습한 장면에서 평가하면 점수가 실제보다 좋게 나온다.** 같은 물체와 배경을 외운 결과이기 때문이다.
학습에 쓰지 않은 배치에서 평가해야 한다. 탭 1(시뮬 탭)에서:

```bash
OBJECTS=config/objects_b.json bash scripts/run_sim.sh
```

그 상태에서 기본 모델과 학습한 모델을 각각 `--fly` 로 돌려 비교한다.
다만 `objects_b.json` 도 같은 차량·사람 모델을 위치와 방향만 바꿔 놓은 것이라, 처음 보는 종류의 물체에 대한
성능까지 말해 주지는 않는다. 시뮬 영상으로 학습한 모델이 실제 영상에서도 잘 된다는 보장도 없다.

## 10. 담당자 검토 화면

```bash
bash scripts/review.sh
```

브라우저에서 `http://localhost:8501` 을 연다 (Windows 브라우저에서 그대로 열린다). 종료는 `Ctrl+C`.

| 탭 | 내용 |
|---|---|
| 검토 대기 | 검토 필요 이벤트를 한 건씩 보여준다. 이미지, 검토가 필요한 이유, 신뢰도를 보고 정탐/오탐/판단 불가를 누른다 |
| 검토 완료 | 판정 기록. 시뮬레이션에서는 정답과 일치했는지도 보여준다 |
| 미탐 장면 | 화면에 보였는데 모델이 놓친 물체 |
| 오탐 장면 | 대응하는 실제 물체가 없는 탐지 |
| 확정 이벤트 | 검토 없이 확정된 이벤트 |
| 요약 | 물체별 탐지율, 오탐 건수, 신뢰도 기준에 따른 정밀도·재현율 |

판정은 `runs/<실행>/reviews.jsonl` 에 한 줄씩 쌓인다. 왼쪽에서 다른 실행을 골라 볼 수 있다.

## 11. 공개 데이터셋 정제 (비행체 유형 분류용)

고정익·멀티콥터·VTOL 을 구분하는 모델을 실제 이미지로 학습하기 위한 준비 단계다.
Roboflow 에서 받은 YOLOv8 형식 zip 여러 개를 점검하고 하나의 학습용 데이터셋으로 합친다.

```bash
python3 data/prepare.py --zips /mnt/c/Users/<이름>/Downloads/roboflow --scheme 2class   # 고정익형 / 멀티콥터
python3 data/prepare.py --zips <기존 zip 폴더> <새 zip 폴더> --scheme 4class              # 고정익 드론 / 멀티콥터 / 새 / 유인 항공기
python3 data/prepare.py --zips /mnt/c/Users/<이름>/Downloads/roboflow                    # 고정익 / 멀티콥터 / VTOL
```

**4종(`--scheme 4class`)** 은 새와 유인 항공기를 더한 것이다. 출처, 규칙, 판단 근거는 `docs/aircraft_4class_v1/` 에 있다.
새나 비행기가 라벨 없이 찍힌 사진은 `data/exclude_4class.csv` 로 빼며, 4종일 때만 적용된다.

**VTOL 은 따로 나누지 않는다(`2class`, `4class`).** 실제로 받아서 확인해 보니 데이터셋마다 VTOL 기준이 달랐다.
주력 데이터셋은 하이브리드 VTOL 을 따로 나누지만 DATR 와 Letspro 는 같은 모양의 기체를 고정익에 넣어 두었다.
3종으로 합치면 같은 모양에 서로 다른 라벨이 붙어 학습도 채점도 어긋난다. 2종은 VTOL 을 고정익형에 합쳐서 이 충돌을 없앤다.
3종으로 가려면 고정익 사진을 사람이 보고 VTOL 을 골라내는 작업이 먼저 필요하다 (VTOL 로 분류된 사진은 정제 후 81장뿐이었다).

zip 은 풀지 않고 한 폴더에 모아 두면 된다. 어떤 데이터셋인지는 zip 안의 정보로 구분한다.

받는 방법: Roboflow 에서 데이터셋을 자기 워크스페이스로 복사(Fork)한 뒤, 프로젝트의 **Versions** 에서 새 버전을 만든다.
이때 **Preprocessing 의 Resize 는 빼고 Augmentation 은 넣지 않는다** (증강본이 섞이면 중복 제거가 어려워지고 크레딧도 더 든다).
만들어진 버전에서 **Download Dataset → YOLOv8 → zip** 으로 받는다. 복사하면 프로젝트 이름 뒤에 글자가 붙는데
(예: `drone-dqeaq-byunl`) 도구가 이름 앞부분이나 클래스 구성으로 알아본다. 못 알아본 것은 실행 중에 알려주며,
`--assign <zip 이름>=<출처>` 로 직접 지정할 수 있다.

| 단계 | 하는 일 |
|---|---|
| 형식 점검 | 깨진 이미지, 라벨 없는 이미지, 잘못된 좌표·클래스 번호, 넓이 0 박스 |
| 클래스 통일 | `data/sources.json` 의 규칙으로 `fixed_wing` / `multirotor` / `vtol` 에 대응. 대응 안 되는 것은 버리고 기록 |
| 중복 제거 | 완전히 같은 파일, 크기·압축만 다른 거의 같은 이미지, 뒤집거나 90도 돌린 사본, 원본 이름이 같은 사본, 영상 프레임 솎아내기(영상당 30장) |
| 워터마크 제외 | 아래쪽에 스톡 사진 사이트의 흰 띠가 있거나 스톡 사이트식 파일 이름인 이미지 (끄려면 `--keep-stock`) |
| 라벨 정리 | 라벨 없이 배경으로 들어 있던 유인 항공기(여객기·전투기), `data/exclude.csv` 에 적은 라벨 오류 이미지 |
| 통계 | 클래스별 장수, 박스 크기 분포, 화면을 덮는 박스 비율 |
| 분할 | 같은 영상·비슷한 이미지가 학습/검증/시험 중 한쪽에만 들어가게 나눔 |

뒤집기·회전 사본을 지우는 이유: FPV 데이터셋은 게시자가 증강본(뒤집기, 회전, 잡음, 흑백)을 원본처럼 올려 두었다.
그대로 두면 같은 사진이 학습과 시험 양쪽에 들어가 점수가 부풀려진다. 끄려면 `--keep-flips`.

조금만 기울인 사본은 이미지 비교로 잡지 못하지만 **원본 파일 이름이 그대로 남아 있어** 이름으로 찾는다. 이름이 같아도 다른 사진인
데이터셋이 있으므로, 이미지로 확인한 출처(FPV)에만 켜 두었다(`data/sources.json` 의 `same_name_is_copy`).
`video17_0100` 처럼 확장자 표시가 없는 연속 프레임도 같은 파일의 `sequence_names` 에 적은 것은 학습/검증/시험 중 한쪽에만 들어간다.
`report.md` 8번의 "원본 이름이나 영상·연속 프레임 묶음이 학습용에도 있는 이미지"가 0인지 확인한다.

워터마크를 빼는 이유: 주력 데이터는 멀티콥터 사진의 37%에 워터마크가 있고 고정익형에는 거의 없다. 그대로 두면 모델이 기체 모양 대신
글자 띠를 보고 멀티콥터라고 배울 수 있다. 외부 시험용(Letspro)은 예전 점수와 비교할 수 있도록 빼지 않는다.

결과는 3종이면 `datasets/aircraft_v1/`, 2종이면 `datasets/aircraft_2class/` 에 생긴다.

- `report.md`: 단계별로 몇 장이 왜 빠졌는지, 클래스 대응표, 경고 항목. **먼저 읽는다**
- `review/`: 출처·클래스별 표본 이미지에 박스를 그린 것. 라벨이 맞는지 사람이 눈으로 확인하는 용도
- `manifest.csv`: 이미지 한 장마다 어떻게 처리됐는지
- `images/`, `labels/`, `data.yaml`: 학습에 바로 쓰는 데이터셋

확인이 끝나면 같은 학습 스크립트로 학습한다. 팀에 나눈 `aircraft_3class_v1.zip` 은 이 과정을 마친 데이터라 풀기만 하면 된다.

```bash
mkdir -p datasets
unzip -q <받은 폴더>/aircraft_3class_v1.zip -d datasets              # 0 회전익, 1 고정익, 2 새
unzip -q <받은 폴더>/aircraft_manned_test_v1.zip -d datasets         # 비행기·헬기 (학습 금지, 잘못 알리는 비율 확인용)
pip install ultralytics
python3 src/train.py --data aircraft_3class_v1 --epochs 1 --name test_run      # 한 바퀴만 돌려 오류와 걸리는 시간 확인
python3 src/train.py --data aircraft_3class_v1 --name aircraft_3class_v8n     # YOLOv8n 전이학습
python3 src/evaluate.py --model models/aircraft_3class_v8n/weights/best.pt --data aircraft_3class_v1 --no-target aircraft_manned_test_v1
```

- `--patience 20`: 검증 점수가 20 epoch 동안 좋아지지 않으면 일찍 멈춘다. 점수가 가장 좋았던 때의 모델이 `best.pt` 로 남는다
- `--batch 16`: GPU 메모리가 부족하다고 나오면 8, 4 로 줄인다. `--imgsz 960` 은 작은 물체에 유리하지만 느리고 메모리를 더 쓴다
- 채점 결과의 **무엇을 무엇으로 봤나** 에서 새를 드론으로 본 수와 놓친 수를 확인한다

예전 2종 데이터로 학습할 때:

```bash
python3 src/train.py --data aircraft_2class --name aircraft_2class --batch 16
python3 src/evaluate.py --model models/aircraft_2class/weights/best.pt --data aircraft_2class
```

`evaluate.py` 는 학습에 쓰지 않은 시험용 이미지로 채점한다. **같은 출처 시험용**(학습 데이터와 같은 데이터셋에서 떼어 둔 것)과
**외부 시험용**(학습에 한 장도 쓰지 않은 Letspro)을 따로 보여준다. 같은 출처 쪽은 비슷한 장면이 섞여 있어 후하게 나오므로,
외부 쪽 점수를 실제 성능에 가까운 값으로 본다. 다만 외부는 장수가 적어 점수가 크게 흔들린다.

자동으로 못 하는 것: 박스가 정확한지, 그림·장난감·합성 이미지가 섞였는지, 클래스 이름과 실제 기체가 맞는지는
`review/` 를 보고 사람이 판단해야 한다. 클래스 대응을 바꾸려면 `data/sources.json` 을 고치고 다시 실행한다
(결과 폴더는 매번 새로 만들고, 분할은 다시 실행해도 같게 나온다).

유인 항공기를 빼는 이유: 주력 데이터의 '배경' 이미지는 거의 다 라벨 없는 여객기·전투기 사진이었다. 멀리서는 고정익 드론과 모양이 비슷해서
배경으로 가르치면 진짜 드론도 놓칠 수 있다. 대신 **이 모델은 유인 항공기를 드론으로 잘못 알릴 수 있다.** 구분이 필요하면 라벨이 있는 자료로 따로 가르친다.

라벨 오류를 새로 찾으면 `data/exclude.csv` 에 한 줄 추가한다 (`manifest.csv` 의 `source`, `original_file` 값, 이유, 그렇게 판단한 근거).

**팀원에게 넘기기.** 압축만 풀면 바로 학습할 수 있는 zip 을 만든다 (경로를 뺀 `data.yaml`, 설명서, 출처 포함). 팀 밖으로는 공유하지 않는다.

```bash
python3 data/package.py --data aircraft_2class_v2 --out /mnt/c/Users/<이름>/Downloads
```

**정제 규칙이 바뀌면 분할도 바뀐다.** 예전 모델은 새 시험용 이미지 일부를 이미 학습했으므로 새 시험용으로 채점하지 않는다.
예전 결과와 비교하려면 `--out datasets/aircraft_2class_v2` 처럼 폴더를 나눠 만들고 다시 학습한다.

라이선스 표기는 게시자가 고른 값이라 원본 이미지의 권리까지 보증하지 않는다.
실제로 주력 데이터셋에는 스톡 사진 사이트의 워터마크가 찍힌 사진과 영상 화면 캡처가 섞여 있다. 발표 자료나 외부 배포에는 쓰지 않는다.
받은 이미지와 정제한 데이터셋은 저장소에 올리지 않는다(`datasets/` 는 제외돼 있다).

## 12. 환경 변화 감지

모델은 학습 때 보지 못한 환경에서 조용히 성능이 떨어진다. 실제 운용에서는 정답이 없어 인식률을 잴 수 없으므로,
**정답 없이도 볼 수 있는 신호**로 "지금 탐지 결과를 평소만큼 믿어도 되는가"를 판단해 담당자에게 알린다.

순서는 세 단계다.

```bash
# 1) 모델이 잘 동작한 실행으로 '평소 모습(기준)'을 만든다. 실행을 여러 개 줘도 된다
python3 src/drift.py baseline runs/<잘 동작한 실행>

# 2) 다른 실행에서 경고가 어떻게 떴는지 보고, 정답이 있으면 경고가 맞았는지 검증한다
python3 src/drift.py check runs/<다른 환경의 실행>

# 3) 기준이 있으면 그 뒤로는 탐지할 때 자동으로 켜진다 (끄려면 --baseline none)
python3 src/detect.py --model models/sim/weights/best.pt --fly
```

기준은 모델별로 `baselines/<모델 이름>.json` 에 저장된다 (`models/sim/weights/best.pt` → `sim`, `yolov8n.pt` → `yolov8n`).

시뮬 시간 10초 구간마다 아래 신호를 계산해 기준과 비교한다.

| 신호 | 뜻 |
|---|---|
| 신뢰도 낮은 탐지 비율 | 확정 기준에 못 미치는 탐지가 늘었는가 |
| 신뢰도 분포 변화 | 신뢰도의 분포 모양이 평소와 다른가 |
| 추적 깜빡임 | 추적 중인 물체가 잡혔다 놓쳤다 하는가 |
| 추적 끊김 | 같은 물체에 추적 번호가 자꾸 새로 붙는가 |
| 종류가 바뀌는 물체 비율 | 한 물체의 종류 판정이 오락가락하는가 |
| 작게 보이는 물체 비율 | 평소보다 멀거나 높은 곳에서 보고 있는가 |
| 탐지 수 급감 | 초당 탐지 수가 기준에서 가장 한산했던 때의 절반 아래로 떨어졌는가 |

마지막 신호만 줄어드는 쪽을 본다. 모델이 거의 아무것도 못 잡게 되면 다른 신호를 계산할 탐지 자체가 없어서,
이 신호가 없으면 가장 심한 실패가 "판단 보류"로 넘어간다. 화면에 물체가 정말 없어서 줄어든 것과는 구분하지 못하므로
"물체가 없거나, 있는데 못 잡고 있음"으로 알린다. 기준 실행에도 한산한 구간이 있었다면 이 신호는 울리지 않는다.

판정은 **정상 / 주의**(신호 1개가 기준을 넘음) **/ 경고**(2개 이상이거나 두 구간 연속) **/ 판단 보류**(탐지가 너무 적음)다.
탐지 중에는 터미널에 `[환경 경고] ...` 가 뜨고, 화면 위에 `ENV WARNING` 이 표시되며, 그때 나간 알림에도 환경 상태가 붙는다.
검토 화면의 **환경 판정** 탭에서 구간별 판정과 (시뮬이라면) 실제 인식률을 나란히 볼 수 있다.

`check` 의 **[검증]** 부분이 이 기능의 성적표다.

- **포착률**: 실제로 인식률이 떨어진 구간 중 주의·경고가 뜬 비율 (높을수록 좋다)
- **헛경고율**: 멀쩡한 구간 중 주의·경고가 뜬 비율 (낮을수록 좋다)

주의할 점:

- **경고는 최대 10초 늦다.** 구간이 끝나야 판정이 나오기 때문이다. 환경이 바뀐 직후 10초 안에 나간 알림에는
  바뀌기 전 상태가 붙는다 (`alerts.jsonl` 의 `env_level` 은 알림 시점에 알려져 있던 판정). 검토 화면은 나중에 확정된 구간 판정으로 보여준다.
- **한 번도 탐지되지 않은 물체는 신호를 남기지 않는다.** 잡혔다 놓쳤다 하는 식의 저하만 드러난다. '정상'이 '놓친 것 없음'을 뜻하지 않는다.
- 기준은 **모델이 잘 동작한 실행**으로 만든다. 인식률이 낮은 실행을 기준으로 삼으면 못하는 상태가 평소가 된다.
- 기준과 비교 대상은 **같은 비행 경로**로 얻은 것이어야 공정하다. 경로가 다르면 거리·각도가 달라져 그것만으로 신호가 움직인다.
- 새 환경을 검증해 학습에 넣었다면 그 실행을 포함해 기준을 다시 만든다.
- 기준값의 여유 폭은 `src/drift.py` 의 `SIGNALS` 에 있다. 실제 기록으로 포착률·헛경고율을 보면서 조정한다.

## 13. 환경 바꾸기 (위치, 조명, 배치)

같은 모델이라도 환경이 바뀌면 성능이 달라진다. 조명과 물체 배치를 명령 한 줄로 바꿔 가며 확인할 수 있다.

```bash
ENV=dusk bash scripts/run_sim.sh                 # 조명·지면 프리셋
SEED=3 bash scripts/run_sim.sh                   # 물체 배치를 무작위로 (숫자가 같으면 같은 배치)
SEED=3 VEHICLES=6 PEOPLE=3 BUILDINGS=8 ENV=overcast bash scripts/run_sim.sh
LOCATION=busan bash scripts/run_sim.sh           # 지도상 위치 (기본: seoul)
LOCATION=36.35,127.38,60 bash scripts/run_sim.sh # 위도,경도[,해발고도] 로 직접 지정
```

**위치.** 시뮬레이션은 기본으로 한국(서울 시청 부근 좌표)에서 뜬다. QGC 지도에 드론이 그 위치에 표시되고 GPS 좌표도 그에 맞게 나온다.
프리셋은 `seoul incheon daejeon daegu gwangju busan jeju zurich` 이고 `config/locations.json` 에 추가할 수 있다.
바뀌는 것은 좌표뿐이다. Gazebo 안의 지형은 어디서나 같은 평지이고, 그 지역의 실제 지형·건물·위성사진이 나오는 것은 아니다.
QGC 지도에는 실제 위성사진이 깔리지만 그건 QGC 의 배경일 뿐 드론 카메라에는 찍히지 않는다.

| 프리셋 | 내용 |
|---|---|
| `default` | PX4 기본 그대로 (회색 지면, 밝은 조명). `ENV` 를 주지 않으면 이것 |
| `day` | 맑은 낮, 구름 낀 하늘, 풀색 지면 |
| `overcast` | 흐림. 그림자 없음, 균일한 회색 하늘 |
| `frontlight` | 순광. 해가 카메라 뒤에 있어 물체의 보이는 면이 밝다 |
| `backlight` | 역광. 해가 카메라 앞에 있어 물체가 어두운 실루엣으로 보인다 |
| `pale` | 옅고 밝은 하늘. 배경이 거의 흰색 |
| `storm` | 먹구름 낀 어두운 낮. 어두운 회색 하늘이라 어두운 물체와의 대비가 낮다 |
| `dusk` | 해질녘. 낮은 주황빛 해, 긴 그림자 (운용 범위 밖) |
| `night` | 밤. 아주 어두움 (운용 범위 밖) |
| `desert` / `snow` / `sea` | 낮 조명에 지면 색만 모래 / 눈 / 물색 |

프리셋 값은 `config/environments.json` 에 있고, 항목을 추가하면 바로 쓸 수 있다.

**운용 범위는 낮이다.** 일반(가시광) 카메라로는 밤에 비행체를 거의 잡을 수 없고, 밤에는 열화상·레이더·음향처럼
빛에 의존하지 않는 센서가 필요하다. 그래서 성능 평가는 낮 안에서의 변화(맑음, 흐림, 순광, 역광, 옅은 하늘, 먹구름)로 하고,
밤은 "운용 범위를 벗어났을 때 시스템이 스스로 알리는가"를 확인하는 용도로만 쓴다.
안개와 비는 Gazebo 에서 표현하지 못해 넣지 않았다 (`pale`, `storm` 은 하늘 밝기만 바꾼다. 거리에 따라 흐려지는 효과는 없다).

무작위 배치(`SEED`)는 기준 배치(`config/objects.json`)의 모델을 재료로 쓴다. 차량·사람은 드론이 도는 원 안쪽에,
나무와 상자 모양 건물은 바깥 원보다 더 바깥에 놓아서 자동 비행 경로와 부딪히지 않는다. 만든 배치는 `config/layout_seed<숫자>.json` 에 남는다.

환경 변화 감지(12번)를 시험할 때는 **잘 되는 환경 하나로 기준을 만들고, 다른 프리셋·시드에서 경고가 뜨는지** 본다.

## 14. 하늘 감시 월드 (지상 카메라로 비행체 탐지)

지상에 고정된 카메라가 하늘을 올려다보고, 멀티콥터·고정익·VTOL 표적이 날아다니는 환경이다.
**PX4 와 QGC 가 필요 없다.** 표적은 PX4 기체 모델의 겉모습만 빌려 와서 정해진 원을 따라 움직이고, 표적마다 정답 박스가 나온다.

```bash
bash scripts/run_sky.sh                          # config/sky.json 의 표적 6대
ENV=dusk bash scripts/run_sky.sh                 # 환경 프리셋
TARGETS=8 SEED=3 bash scripts/run_sky.sh         # 표적 8대를 무작위로 (크기, 거리, 고도, 속도, 방향)
SCHEME=2class bash scripts/run_sky.sh            # VTOL 을 고정익형으로 채점 (2종 모델 평가용)
APPROACH=4 bash scripts/run_sky.sh               # 카메라로 곧장 다가오는 표적 4대 추가 (조기경보 시험용)
```

다른 탭에서 탐지·채점·데이터 저장은 지상 월드와 같은 명령을 쓴다. 자동 비행이 없으므로 `--duration` 으로 끝낼 시각을 준다.

```bash
python3 src/detect.py --model models/aircraft_2class/weights/best.pt --duration 120 --label 하늘_낮
python3 src/detect.py --model models/aircraft_2class/weights/best.pt --duration 120 --save-dataset sky   # 학습 데이터도 저장
```

- 표적 종류: `x500`(멀티콥터), `rc_cessna`·`advanced_plane`(고정익), `standard_vtol`·`tiltrotor`(VTOL)
- 정답 분류 순서는 정제 데이터셋(11번)과 같아서(`fixed_wing`, `multirotor`, `vtol`), 저장한 시뮬 데이터를 실제 사진 데이터와 합쳐 학습할 수 있다
- `config/sky.json` 의 `distractors` 는 정답에 넣지 않는 방해 물체(풍선)다. 여기에 탐지가 붙으면 오탐으로 집계된다
- 학습 데이터로 저장할 때 긴 변이 6픽셀 미만인 표적은 라벨에 넣지 않는다 (`--dataset-min-box`). 그보다 작은 점 같은 표적은
  사진에는 찍히지만 정답이 없으므로, 아주 먼 표적까지 학습시키려면 카메라 해상도를 높이거나 화각을 좁힌다
- 멀리 지평선에 상자 모양 건물이 있어, 표적이 하늘이 아닌 배경 앞을 지나는 장면도 나온다

**거리 분석.** 표적은 정해진 원을 돌기 때문에 시뮬 시각만으로 실제 위치를 계산할 수 있다
(계산한 위치를 화면에 투영하면 정답 박스 중심과 2픽셀 안팎으로 맞는다). 이것으로 조기경보 지표를 낸다.

```bash
python3 src/range_report.py            # 가장 최근 실행
```

- 거리 구간별 탐지율: 멀어질수록 얼마나 놓치는가
- 탐지 한계: 탐지율이 50% 이상인 가장 먼 거리
- 처음 잡은 거리와 경보 시간: 다가오는 표적을 처음 탐지한 거리, 그 뒤 가장 가까워질 때까지 남은 시간.
  원을 도는 표적보다 곧장 다가오는 표적(`APPROACH`, 이름이 `in` 으로 시작)의 값이 실제 위협에 가깝다
- 방향 정확도: 알림에는 표적이 보이는 방향(정면 기준 좌우 각도, 올려다보는 각도)이 붙는다. 그 방향이 실제와 몇 도 차이 나는지 잰다.
  카메라 한 대로는 방향만 알 수 있고 거리는 알 수 없다

**환경별 일괄 실험.** 조명과 표적 배치를 바꿔 가며 차례로 돌리고 표 하나로 정리한다. 첫 환경을 기준으로 삼아
(그 환경의 모든 시드를 합쳐) 환경 변화 감지의 기준을 만들고, 나머지 환경에서 경고가 얼마나 뜨는지도 같이 본다.
표의 탐지율은 "화면에 보인 프레임 중 탐지한 비율"이고, 몇 픽셀로 아주 작게 보인 프레임도 분모에 들어간다.
탐지 중에 터미널에 나오는 인식률은 12픽셀 미만으로 보인 물체를 빼고 계산하므로 두 숫자는 다르다.

```bash
python3 scripts/sweep.py --model models/aircraft_2class/weights/best.pt --scheme 2class --seeds 1,2 --targets 8 --duration 90
```

기본으로 낮 안의 여섯 조건(`day,overcast,frontlight,backlight,pale,storm`)을 시드마다 돌고, 마지막에 범위 밖인 `night` 를
한 번 돈다 (표에 `*` 로 표시). 환경은 `--envs`, 범위 밖 확인은 `--scope-check` 로 바꾼다 (빈 값이면 생략).

조합마다 시뮬을 켜고 끄는 것까지 알아서 하므로 탭 하나에서 실행하고 자리를 비워도 된다 (가상환경을 켠 탭에서 실행).
Gazebo 창 없이 돌리는데, 그 방식이 PC 에서 안 되면 `--gui` 를 붙인다. 결과 표는 `runs/sweep_<시각>.csv` 에 저장된다.

공개 데이터에서 부족했던 두 가지(VTOL, 멀리 있는 작은 기체)를 여기서 정답과 함께 원하는 만큼 만들 수 있다.
다만 시뮬 기체는 종류가 5가지뿐이고 실제 사진과 질감이 다르므로, 시뮬 데이터만으로 학습하면 실제 영상에서 통한다는 보장이 없다.
실제 사진 데이터에 **보태는** 용도로 쓰고, 효과는 외부 시험용 점수(`evaluate.py`)로 확인한다.

**실제 사진 + 시뮬 데이터로 학습하기.** 실제 사진만으로 학습한 모델은 시뮬 기체를 잘 못 잡을 수 있다 (반대도 마찬가지).
두 데이터를 합쳐 학습하고, 보태기 전후를 같은 시험으로 비교한다.

```bash
# 1) 시뮬 데이터 모으기 (탭 하나에서 시뮬, 다른 탭에서 저장. 시드와 환경을 바꿔 가며 여러 번)
SCHEME=2class TARGETS=8 SEED=101 bash scripts/run_sky.sh
python3 src/detect.py --model models/aircraft_2class/weights/best.pt --duration 120 --save-dataset sky2 --baseline none

# 2) 합치기 (이미지를 복사하지 않고 목록만 만든다). 시뮬 비중이 너무 커지지 않게 장수를 제한할 수 있다
python3 data/merge.py --out aircraft_plus_sim --train aircraft_2class sky2 --limit sky2=2000

# 3) 학습하고 같은 시험으로 비교
python3 src/train.py --data aircraft_plus_sim --name aircraft_plus_sim --batch 16
python3 src/evaluate.py --model models/aircraft_plus_sim/weights/best.pt --data aircraft_2class     # 실제 사진 점수가 떨어지지 않았는가
python3 scripts/sweep.py --model models/aircraft_plus_sim/weights/best.pt --scheme 2class          # 시뮬 점수가 올랐는가
```

검증(val)은 실제 사진만 쓴다. 시뮬 데이터를 모을 때와 평가할 때는 **다른 시드**를 써야 한다
(같은 시드면 같은 표적 배치라 외운 것을 다시 푸는 셈이다. 일괄 실험은 시드 1, 2 를 쓰므로 데이터는 101 처럼 다른 숫자로 모은다).

## 15. 드론 시점 시뮬 (우리 드론에서 비행체 탐지)

우리 드론(PX4)이 떠서 앞 카메라로 다른 비행체를 찾는 환경이다. 표적은 우리보다 높거나 낮게 날아서 하늘, 건물, 땅이 모두 배경이 된다.

```bash
# 탭 1: 시뮬. 켜 둔 채로 둔다
bash scripts/run_air.sh                  # 우리 드론 고도 20m
ALT=50 bash scripts/run_air.sh           # 고도 50m (5~120). 표적도 우리 고도에 맞춰 함께 올라간다

# 탭 2: 이륙 + 탐지 + 채점. 탐지 창에서 q 를 누르면 드론이 돌아와 착륙한다
python3 src/detect.py --model models/aircraft_2class/weights/best.pt --fly worlds/air_route.json
```

**QGC 와 함께 쓰기.** 연결 방법은 4번과 같고 (UDP 18570, 주소는 탭 1에 나오는 WSL IP), 지도에는 서울 위치로 나온다.

- 자동으로 이륙한 뒤 QGC 에서 고도나 위치를 바꾸면 드론이 그대로 따른다. 이때 표적은 처음 고도에 그대로 있다
- QGC 로 직접 이륙하려면 탭 2에서 `--fly worlds/air_route.json` 을 빼고 실행한다
- QGC 없이도 자동 이륙은 된다

**표적 수 줄이기.** 화면을 보거나 추적·따라가기를 시험할 때는 몇 개만 띄우는 편이 알아보기 쉽다: `ONLY=quad_far,plane_mid,vtol_high,bird_near bash scripts/run_air.sh`

**사방을 둘러보기.** `AROUND=1` 이면 표적 5개(회전익 2, 비행기 1, 새 2)가 우리 드론 둘레를 돈다. 드론은 45도씩 돌며 사방을 본다.

```bash
AROUND=1 bash scripts/run_air.sh                                                          # 탭 1
python3 src/detect.py --model <가중치> --fly config/air_route_look.json --duration 180      # 탭 2
```

**움직이면서 찍기.** 기본 경로는 제자리에 떠서 한 방향만 본다. 아래처럼 하면 좌우·앞뒤·위아래로 오가며 찍고, 기체가 기울 때 화면도 함께 기운다 (`ALT` 는 기본 20m 로).

```bash
python3 src/detect.py --model <가중치> --fly config/air_route_move.json --duration 180
```

표적은 회전익 3대, 고정익 3대(VTOL 1대 포함), 새 4마리이고 `config/air.json` 에서 바꾼다. 새는 `scripts/bird.py` 가 만들며, 날갯짓과 활공을 되풀이한다.
`height` 는 우리 드론보다 몇 m 위(+)/아래(-)인지다. 거리 분석(`range_report.py`)은 고정 카메라용이라
여기서는 쓸 수 없다. 카메라는 원래 자리보다 25cm 앞에 단다. 원래 자리에서는 우리 드론의 프로펠러가 화면에 걸려 비행체로 잘못 탐지된다.

**배경.** 서울에서 띄우면(기본) 서울광장에서 이륙하며, 서울시청 반경 1km 의 실제 건물·도로·녹지가 나온다. 드론은 덕수궁 쪽(서쪽)을 본다.
다른 `LOCATION` 이면 바둑판 도로의 가상 마을이 나온다. 설정은 `config/air.json` 의 `scenery` 에 있다.

- 지도 자료는 © OpenStreetMap contributors (ODbL). `config/maps/seoul.json` 에 정리해 두어 따로 받을 필요가 없다
- 건물 2,901채 중 높이나 층수가 지도에 있는 것은 650채이고, 나머지는 10m 로 세웠다
- 남산·인왕산·북악산은 위치와 높이만 맞춘 둥근 모양이고, 땅은 평평하다. 건물과 나무에는 충돌이 없어 드론이 뚫고 지나간다
- 다른 곳을 만들려면 `scripts/make_map.py` 의 설명을 본다

**오래 켜 두고 확인하기.** 시뮬을 켜 둔 채 다른 탭에서 실행한다. 메모리 누수, 멈춤, 비정상 종료를 찾아 판정하고 `runs/soak_*.csv` 에 기록한다.

```bash
python3 scripts/soak.py --minutes 60
```

## 문제 해결

| 증상 | 확인할 것 |
|---|---|
| Gazebo 창이 안 뜨거나 매우 느림 | Windows 그래픽 드라이버 업데이트. PX4 문서는 `sudo add-apt-repository ppa:kisak/kisak-mesa && sudo apt update && sudo apt upgrade` 를 안내한다. `HEADLESS=1` 로 창 없이 실행도 가능 |
| Gazebo 오른쪽 아래 % 가 100 보다 많이 낮음 | `glxinfo -B` (`sudo apt install mesa-utils`) 에 `llvmpipe` 가 나오면 CPU 로 그리는 것이다. `scripts/gpu.sh` 가 WSL 에서 그래픽카드를 지정한다. 화면이 깨지면 `GPU=0` 을 붙여 실행 |
| 월드 로딩이 멈춘 것 같음 | 첫 실행 시 물체 모델을 인터넷에서 받는 중일 수 있다. 계속 안 되면 `python3 scripts/make_world.py --no-fuel` 로 도형만 있는 월드를 만들어 확인 |
| QGC가 연결 안 됨 | WSL IP가 바뀌었는지 확인, Windows 방화벽에서 QGC 허용 |
| `Gazebo 파이썬 바인딩을 찾지 못했습니다` | `sudo apt install python3-gz-transport13 python3-gz-msgs10`, `.venv` 를 `--system-site-packages` 로 만들었는지 확인 |
| 영상 창이 안 뜸 | `--no-show --save 30` 으로 파일 저장만 해서 확인 |
| 프레임이 안 들어옴 | Gazebo가 일시정지 상태가 아닌지, `gz topic -l \| grep image` 에 토픽이 있는지 확인 |

## 구성

```
config/objects.json    테스트 월드의 물체 배치와 정답 라벨 (학습용)
config/objects_b.json  평가용 배치 (학습에 쓰지 않는 장면)
config/route.json      자동 비행 경로
scripts/setup_px4.sh   PX4 + Gazebo + 파이썬 환경 설치 (1회)
scripts/run_sim.sh     시뮬레이션 실행
scripts/make_world.py  기본 월드에 탐지 대상 물체를 추가한 테스트 월드 생성
scripts/gt_sensor.py   드론 카메라에 정답 센서 추가/제거
scripts/fly_route.py   정해진 경로 자동 비행
scripts/review.sh      담당자 검토 화면 실행
scripts/run_sky.sh     하늘 감시 월드 실행 (PX4 없이)
scripts/make_sky_world.py  하늘 감시 월드 생성 (지상 카메라 + 날아다니는 표적)
scripts/aircraft.py    PX4 기체 모델에서 겉모습만 뽑아 표적 모델로 만들기
scripts/environment.py 환경 프리셋(조명·지면)을 월드에 적용
scripts/make_layout.py 물체 배치 무작위 생성 (비행 경로 회피)
scripts/sweep.py       하늘 감시 월드를 여러 환경·배치로 차례로 돌려 표로 정리
scripts/run_all.sh     채점, 기록 복사, 일괄 실험, 결과 복사를 한 번에
config/environments.json  환경 프리셋 값
config/sky.json        하늘 감시 월드의 카메라·표적 설정
src/gz_camera.py       Gazebo 카메라 영상·정답 박스 수신 헬퍼
src/view_camera.py     영상 확인/저장
src/detect.py          YOLO 탐지 + 추적 + 이벤트 기록 + 정답 채점
src/events.py          추적 결과를 물체 단위 이벤트로 묶고 판정하는 규칙
src/truth.py           탐지와 정답을 짝지어 정탐/미탐/오탐으로 나누는 채점
src/dataset.py         정답 박스를 학습 데이터(YOLO 형식)로 저장
src/train.py           시뮬 데이터로 탐지 모델 파인튜닝
src/evaluate.py        정제된 데이터셋의 시험용 이미지로 채점 (같은 출처 / 외부 구분)
src/ranges.py          하늘 감시 월드 표적의 실제 위치·거리·화면 투영 계산
src/range_report.py    거리 구간별 탐지율, 탐지 한계 거리, 경보 시간 분석
src/analyze.py         신뢰도 기준별 정밀도·재현율 분석, 실행 간 비교
src/drift.py           환경 변화 감지: 기준 만들기, 구간별 판정, 정답과 비교한 검증
app/review.py          담당자 검토 화면
scripts/run_air.sh     드론 시점 시뮬 실행 (월드는 make_air_world.py, 표적은 config/air.json)
scripts/scenery.py     드론 시점 월드의 배경 (실제 지도 또는 가상 마을)
scripts/make_map.py    OpenStreetMap 자료를 config/maps/ 의 지도 파일로 변환
scripts/soak.py        장시간 구동 확인 (메모리 누수, 멈춤, 비정상 종료)
data/prepare.py        공개 데이터셋 점검·정제·분할
data/sources.json      데이터셋 출처와 클래스 대응 규칙
data/exclude.csv       사람이 확인해서 빼기로 한 라벨 오류 이미지
data/package.py        정제한 데이터셋을 팀 전달용 zip 으로 묶기
tests/                 시뮬레이션 없이 도는 테스트
```

## 테스트

시뮬레이션 없이 판정·채점 규칙과 도구들을 확인하는 테스트가 있다. 코드를 고친 뒤에는 먼저 돌려 본다.

```bash
python3 -m unittest discover tests -v
```

## 알려진 한계

- **표적 위치를 알려주지 않는다.** 이벤트에는 "무엇을 봤다"만 있고 "어디에 있다"가 없다.
  드론 위치·자세와 카메라 화각으로 지면 좌표를 추정하는 단계가 빠져 있다.
- **미탐은 시뮬레이션에서만 알 수 있다.** 정답 센서가 없는 실제 환경에서는 놓친 것을 놓쳤다고 알 방법이 없다.
  환경 변화 감지(12번)가 "평소와 다르다"는 것까지는 알려주지만, 한 번도 탐지되지 않은 물체는 여전히 알 수 없다.
- **환경 변화 감지는 아직 실제 기록으로 조정하지 않았다.** 기준값의 여유 폭은 합성 데이터로 정한 초기값이다.
  지금까지 확인한 것은 하늘 감시 월드의 한 사례뿐이다: 낮 2회로 기준을 만들었을 때 낮 실행은 6구간 모두 정상,
  밤 실행 2회(탐지율 0~2%)는 판정한 11구간 모두 경고였다. 낮 실행은 기준에 들어간 실행이라 헛경고가 없는 것이 당연하다.
  서로 다른 환경의 실행이 쌓이면 포착률·헛경고율을 보고 다시 맞춰야 한다. 화면 자체(밝기, 흐림)는 보지 않고 탐지 결과만 본다.
- **확정 이벤트 속 오탐은 걸러지지 않는다.** 검토는 신뢰도가 애매한 것만 대상으로 하므로,
  모델이 확신하고 틀린 경우는 담당자에게 가지 않는다. 확정 이벤트 일부를 무작위로 점검하는 절차가 없다.
- **같은 물체를 다시 보면 새 이벤트가 된다.** 화면에서 6초 넘게 벗어났다 돌아오면 다른 물체로 센다.
- **알림은 터미널과 파일에만 남는다.** 담당자에게 바로 보내는 수단(메신저 등)이 없고, 검토 화면도 새로고침해야 갱신된다.
- **시뮬 환경이 단순하다.** 평지에 차량 3종, 사람 1종이고, 조명 프리셋과 무작위 배치로 바꿀 수 있는 것은 빛·지면 색·위치뿐이다.
  하늘은 구름 그림 한 장이거나 단색이고, 지형·질감·날씨(비, 안개)는 없다. 여기서 얻은 수치와 학습한 모델이 실제 영상에서도 통한다는 근거는 없다.
- **하늘 감시 월드의 표적은 실제처럼 날지 않는다.** 일정한 속도로 수평 원을 돌 뿐이다 (고정익·VTOL 은 선회 방향으로 기운다).
  프로펠러는 돌지 않고, 바람에 흔들리지 않으며, 다가오는 표적도 일정한 속도와 고도로 곧게만 난다. 기체도 5종뿐이다.
  바다·선박 환경은 만들지 않았다 (`sea` 는 지면 색만 바꾼다).
- **수치는 프레임 단위 합계다.** 이어진 프레임은 독립된 표본이 아니라서, 한 번의 비행으로 나온 차이가
  우연인지 구분하려면 같은 조건으로 여러 번 돌려 봐야 한다.
- **PX4 버전을 고정하지 않았다.** `setup_px4.sh` 는 최신 개발 버전을 받는다. 새로 설치하면 동작이 달라질 수 있다.
  정답 센서는 PX4 의 카메라 모델 파일을 직접 고치는 방식이다.
- **검토 화면은 한 사람이 쓰는 것을 전제로 한다.** 로그인이 없고 판정은 파일에 쌓인다.

## 다음 단계

1. 표적 위치 추정: 드론 위치·자세로 탐지 박스를 지면 좌표로 바꾸고, 시뮬의 실제 위치와 오차 비교
2. 위치를 이용해 다시 본 물체를 같은 이벤트로 묶기
3. 확정 이벤트 무작위 점검, 기준 미달 탐지를 '의심' 으로 남기기
4. 조명 프리셋·무작위 배치·하늘 감시 월드로 평가와 학습 데이터 넓히기 (도구는 13·14번, 실제 실행과 결과 정리가 남음)
5. 담당자 판정(`reviews.jsonl`)을 다음 학습에 반영하고, 알림을 메신저 등으로 보내기

## 참고 문서

- [PX4 Gazebo 시뮬레이션](https://docs.px4.io/main/en/sim_gazebo_gz/)
- [PX4 Windows(WSL2) 개발 환경](https://docs.px4.io/main/en/dev_setup/dev_env_windows_wsl.html)
- [PX4 Gazebo 기체 목록](https://docs.px4.io/main/en/sim_gazebo_gz/vehicles.html)
