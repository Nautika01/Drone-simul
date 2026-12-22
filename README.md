# Drone-simul

드론 시뮬레이션에서 카메라 영상을 받아 객체 탐지를 돌려보는 최소 구성.
최종 목표는 탐지 결과를 분석해 오탐/미탐과 검토 필요 이벤트를 담당자에게 전달하는 시스템이고,
이 저장소는 그 첫 단계인 "시뮬이 어떻게 굴러가는지 확인"까지를 다룬다.

```
[Windows]                         [WSL2 Ubuntu]
QGroundControl  <-- MAVLink -->   PX4 SITL (가상 비행 컨트롤러)
(조종, 미션)       UDP 18570            |
                                  Gazebo (물리 + 카메라 렌더링)
                                        | 카메라 영상 (gz-transport)
                                  src/view_camera.py  영상 확인
                                  src/detect.py       YOLO 탐지 + 기록
```

- **PX4 SITL**: 실제 드론에 들어가는 비행 제어 소프트웨어를 PC에서 그대로 실행한 것
- **Gazebo**: 드론 물리와 카메라 영상을 계산하는 시뮬레이터
- **QGC**: 가상 드론에 이륙/미션 명령을 보내는 관제 화면. 실제 드론일 때와 사용법이 같다

> 2026-12 기준 PX4 `main` 브랜치와 공식 문서를 보고 작성했다. PX4 버전에 따라 세부가 다를 수 있다.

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

## 6. 객체 탐지 돌려보기

```bash
python3 src/detect.py
```

사전학습된 YOLO 모델로 프레임마다 탐지하고 결과를 `runs/<시각>/` 에 남긴다.

- `events.jsonl`: 탐지 기록 (클래스, 신뢰도, 박스 좌표, 시뮬 시각)
- `review/`: 신뢰도가 애매한(기본 0.25~0.60) 탐지가 포함된 프레임 이미지

초록 박스는 확정(confirmed), 주황 박스는 검토 대상(review)이다. 기준은 `--conf-low`, `--conf-high` 로 바꾼다.

사전학습 모델은 실제 사진으로 학습됐기 때문에 시뮬 영상에서는 놓치거나 틀리는 경우가 많다.
이게 정상이고, 다음 단계(시뮬 데이터로 학습, 오탐/미탐 분석)의 출발점이다.

## 문제 해결

| 증상 | 확인할 것 |
|---|---|
| Gazebo 창이 안 뜨거나 매우 느림 | Windows 그래픽 드라이버 업데이트. PX4 문서는 `sudo add-apt-repository ppa:kisak/kisak-mesa && sudo apt update && sudo apt upgrade` 를 안내한다. `HEADLESS=1` 로 창 없이 실행도 가능 |
| 월드 로딩이 멈춘 것 같음 | 첫 실행 시 물체 모델을 인터넷에서 받는 중일 수 있다. 계속 안 되면 `python3 scripts/make_world.py --no-fuel` 로 도형만 있는 월드를 만들어 확인 |
| QGC가 연결 안 됨 | WSL IP가 바뀌었는지 확인, Windows 방화벽에서 QGC 허용 |
| `Gazebo 파이썬 바인딩을 찾지 못했습니다` | `sudo apt install python3-gz-transport13 python3-gz-msgs10`, `.venv` 를 `--system-site-packages` 로 만들었는지 확인 |
| 영상 창이 안 뜸 | `--no-show --save 30` 으로 파일 저장만 해서 확인 |
| 프레임이 안 들어옴 | Gazebo가 일시정지 상태가 아닌지, `gz topic -l \| grep image` 에 토픽이 있는지 확인 |

## 구성

```
scripts/setup_px4.sh   PX4 + Gazebo + 파이썬 환경 설치 (1회)
scripts/run_sim.sh     시뮬레이션 실행
scripts/make_world.py  기본 월드에 탐지 대상 물체를 추가한 테스트 월드 생성
src/gz_camera.py       Gazebo 카메라 영상 수신 헬퍼
src/view_camera.py     영상 확인/저장
src/detect.py          YOLO 탐지 + 이벤트 기록
```

## 다음 단계

1. QGC로 정찰 미션을 짜서 날리며 영상 수집
2. Gazebo의 바운딩박스 카메라로 정답 라벨 자동 생성 (월드의 물체에 라벨을 이미 달아 둠: 1=차량, 2=사람)
3. 수집한 데이터로 탐지 모델 파인튜닝
4. 정답과 탐지 결과를 비교해 오탐/미탐 자동 집계
5. 검토 이벤트를 담당자에게 보여주는 화면과 판정 기록

## 참고 문서

- [PX4 Gazebo 시뮬레이션](https://docs.px4.io/main/en/sim_gazebo_gz/)
- [PX4 Windows(WSL2) 개발 환경](https://docs.px4.io/main/en/dev_setup/dev_env_windows_wsl.html)
- [PX4 Gazebo 기체 목록](https://docs.px4.io/main/en/sim_gazebo_gz/vehicles.html)
