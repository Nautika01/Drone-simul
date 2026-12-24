# 출처와 정제 과정

- 대상: `aircraft_3class_v1` (비행체 탐지. 회전익 / 고정익 / 새 3종)
- 작성일: 2026-12-24
- 결과: 받은 64,306장 → 최종 21,763장 (학습 16,242 / 검증 2,544 / 시험 2,977)
- `aircraft_4class_v1`에서 두 가지만 바꿈: **클래스 번호를 팀 기준으로 변경**, **비행기·헬기 사진 1,898장 제외**
- 남은 사진과 박스 위치, 학습·검증·시험 나눔은 4종 데이터와 같음

## 1. 출처

Roboflow Universe의 공개 데이터셋 12개. 앞의 4개는 `aircraft_2class_v2`에 쓴 것과 같음.

| 이 문서의 이름 | 주소 | 쓴 클래스 | 받은 장수 | 최종 | 용도 | 게시자 표기 라이선스 |
|---|---|---|---|---|---|---|
| 주력 | [drone-tbxzo](https://universe.roboflow.com/drone-6awy5/drone-tbxzo) | 고정익, 회전익 | 9,624 | 3,739 | 학습·검증·시험 | CC BY 4.0 |
| FPV | [fpv-drone-dataset](https://universe.roboflow.com/fpv-drone-teknofest/fpv-drone-dataset) | 회전익 | 10,393 | 2,428 | 학습·검증·시험 | CC BY 4.0 |
| DATR | [uav-1xjsf](https://universe.roboflow.com/datr/uav-1xjsf) | 고정익 | 1,891 | 1,414 | 학습·검증·시험 | CC BY 4.0 |
| 외부 시험용 | [drone-dqeaq](https://universe.roboflow.com/letspro-vgbyk/drone-dqeaq) | 고정익, 회전익 | 203 | 114 | 시험만 | CC BY 4.0 |
| Airborne | [airborne-uav-detection](https://universe.roboflow.com/team-rbfpa/airborne-uav-detection) | 고정익 | 9,058 | 5,225 | 학습·검증·시험 | Public Domain |
| Det-Fly | [det-fly-jafoc](https://universe.roboflow.com/detfly-iwauj/det-fly-jafoc) | 회전익 | 7,815 | 2,400 | 학습만 | CC BY 4.0. 설명에는 **연구용, 비상업용** |
| NTUT | [ntut-air-to-air](https://universe.roboflow.com/aiotlab-lnkrh/ntut-air-to-air-drone-dataset-dihcc) | 회전익 | 3,236 | 665 | 시험만 | CC BY 4.0 |
| Drone-Bird | [drone-bird-detection-3nl79](https://universe.roboflow.com/myworkspace-0p4nk/drone-bird-detection-3nl79) | 회전익, 새 | 7,395 | 4,105 | 학습·검증·시험 | CC BY 4.0 |
| flying-objects | [flying-objects-yulsy](https://universe.roboflow.com/thesis-gb7nx/flying-objects-yulsy) | 회전익, 새 | 7,351 | 737 | 학습·검증·시험 | MIT |
| drone detection | [drone-detection-vg2iu](https://universe.roboflow.com/drones-lfobz/drone-detection-vg2iu) | 회전익, 새 | 5,079 | 781 | 학습·검증·시험 | CC BY 4.0 |
| flying-planes | [flying-planes](https://universe.roboflow.com/kmutt-neloi/flying-planes) | (비행기·헬기만 있어 쓰지 않음) | 2,029 | 0 | 따로 보관한 시험용 | CC BY 4.0 |
| Birds far away | [birds-far-away](https://universe.roboflow.com/zheng-qing/birds-far-away) | 새 | 232 | 155 | 학습·검증·시험 | CC BY 4.0 |

- 라이선스는 게시자가 고른 표기이며 원본 사진의 권리까지 보증하지 않음. **팀 밖으로 공유 금지**
- Det-Fly는 설명에 비상업용이라고 적혀 있으므로 상업 목적으로 쓰려면 빼거나 허락이 필요

### 받았지만 쓰지 않은 데이터셋

| 데이터셋 | 장수 | 이유 |
|---|---|---|
| [Drone vs Bird Detection](https://universe.roboflow.com/drone-detection-project/drone-vs-bird-detection) | 9,781 | 드론 사진은 다른 데이터와 이름이 많이 겹치고, 점 잡음과 기울이기로 변형됨. 2,259장에서 스톡 사진 흔적 발견. 새 사진은 표본 30장 중 대부분이 앉아 있는 근접 사진이라 상공 목적과 맞지 않음 |
| [Deteksi Drone](https://universe.roboflow.com/deteksi-drone/deteksi-drone-so14o) | 9,095 | 색 변경, 비틀기, 조각 붙이기로 심하게 변형됨 |

## 2. 클래스 통일

| 번호 | 클래스 | 뜻 | 포함한 원본 클래스 | 4종 데이터의 번호 |
|---|---|---|---|---|
| 0 | `multirotor` 회전익 | 날개 없이 프로펠러로만 뜨는 드론 | 멀티로터, 헥사콥터, 쿼드콥터, 나머지 데이터의 Drone·UAV | 1 |
| 1 | `fixed_wing` 고정익 | 날개로 나는 드론 (날개 달린 VTOL 포함) | 고정익, 하이브리드 VTOL, Airborne의 UAV | 0 |
| 2 | `bird` 새 | 새 | Bird, birds, Birds far away의 `0` | 2 |
| - | 제외 | 비행기·헬기 | 여객기, 전투기, 경비행기, 헬기 | 3 |

### 비행기·헬기를 뺀 이유

- 배경으로 넣으면 비슷하게 생긴 고정익 드론까지 무시하도록 배울 위험이 있음
- 빼면 비행기를 드론으로 잘못 알릴 수 있지만, 놓치는 것보다 한 번 더 확인하는 쪽이 안전하다고 판단 (팀 결정)
- 뺀 사진은 `aircraft_manned_test_v1.zip`에 따로 보관. 학습한 모델이 비행기를 드론이나 새로 잘못 부르는 비율을 재는 데 사용

쓰지 않은 원본 클래스와 이유:

| 원본 클래스 | 이유 |
|---|---|
| flying-objects의 insect (3,144장) | 벽이나 천장을 배경으로 한 곤충의 근접 영상. 상공이 아님 |
| flying-planes의 Drone | 군용 고정익 무인기와 회전익이 한 클래스에 섞여 있고 상품 사진이 많음 |
| flying-planes의 Missile, Rocket | 대상이 아님 |
| drone detection의 plane, helicopter | 같은 기체를 배경만 바꿔 붙인 합성 사진. plane에 헬기가 섞여 있음 |
| Det-Fly의 Bird | 다른 공개 데이터의 사진을 돌려 붙인 것. 470장 중 383장은 flying-objects에 같은 이름이 있음 |
| 외부 시험용의 싱글로터 | 헬기 모양 드론. 어느 클래스에도 맞지 않음 |

## 3. 정제 단계

위에서 아래 순서로 적용. 한 이미지는 처음 걸린 단계에서만 집계.

| 단계 | 규칙 | 제외 |
|---|---|---|
| 대상 밖 물체 | 쓰지 않는 클래스가 하나라도 있는 사진 | 4,798 |
| 너무 작은 박스 | 짧은 변 6px 미만 박스를 지우고, 남는 박스가 없으면 제외 | 43 |
| 스톡 사진 | 아래쪽 워터마크 띠, 또는 스톡 사이트식 파일 이름 | 2,310 |
| 빈 라벨의 유인 항공기 | 주력의 빈 라벨 사진 전부, FPV의 `plane-video` | 504 |
| 같은 파일 | 파일 내용이 같음 | 393 |
| 거의 같은 사진 | 지각 해시 차이 5비트 이내. 영상 원본은 아래 규칙 적용 | 20,578 |
| 뒤집기·회전 사본 | 뒤집거나 90도 돌린 뒤 5비트 이내 | 2,129 |
| 이름이 같은 사본 | FPV만 | 1,471 |
| 영상 프레임 솎기 | 이름에 영상 확장자가 있으면 영상당 30장. Airborne은 영상당 150장, Det-Fly는 전체 2,400장 | 7,916 |
| 눈으로 확인 | `exclude.csv`(73장), `exclude_4class.csv`(430장) | 503 |
| 비행기·헬기 | 비행기나 헬기가 찍힌 사진 (새나 회전익이 함께 찍힌 6장 포함) | 1,898 |
| **합계** | | **42,543** |

### 영상 원본용 중복 규칙을 따로 둔 이유

- 처음에는 Det-Fly 7,815장이 186장으로 줄었음. 지각 해시는 배경만 보므로 하늘을 나는 작은 드론은 **위치와 자세가 달라도 같은 사진**이 됨
- 번호가 이어진 두 장에서 드론 자리가 겹치는 비율은 0~4%뿐. 서로 다른 표본이라고 판단
- 그래서 증강하지 않은 영상 원본(Airborne, Det-Fly, NTUT)은 **기체 자리까지 같을 때만**(겹침 0.5 이상) 중복으로 봄
- 대신 한 장소의 사진이 너무 많아지지 않게 장수를 제한. Det-Fly 2,400장과 Airborne 150장은 클래스 균형을 보고 정한 값이며 `data/sources.json`에서 바꿀 수 있음

### 학습·검증·시험 나누기

- 같은 영상, 비슷한 장면은 한 묶음으로 보고 한쪽에만 배정
- `video17_…` 같은 영상은 FPV, Drone-Bird, drone detection에 함께 들어 있어 **데이터셋을 넘어 한 묶음**으로 이음
- Det-Fly는 같은 산과 운동장이, NTUT는 같은 건물이 번호를 가리지 않고 나와 **데이터셋 전체를 한 묶음**으로 둠. 그 결과 Det-Fly는 모두 학습용, NTUT는 모두 시험용
- 배경만 바꿔 붙인 합성 사진(`번호_png` 등)도 한 묶음
- 실제 비율은 75 / 12 / 14

## 4. 눈으로 판단한 것

### 라벨 없이 찍힌 새와 비행기

새와 비행기가 목표 클래스가 되면, 라벨 없이 찍힌 것은 "여기에는 없다"고 잘못 가르치게 됨. 남은 사진 전체에 일반 사물 인식 모델(YOLO11s, COCO)을 돌려 라벨과 겹치지 않는 새·비행기 후보 904장을 찾고, 모두 눈으로 확인해 415장을 제외.

| 종류 | 장수 |
|---|---|
| 드론과 새가 함께 나오는 FPV 영상 5개 (새에 라벨 없음) | 114 |
| 세워 둔 비행기가 계속 나오는 Airborne 38번 영상 | 86 |
| 그 밖의 사진 | 215 |

- 후보 중 제외하지 않은 것: 프로펠러, 가로등, 글자, 건물을 잘못 잡은 것, 새 떼 사진의 가장자리에서 잘린 새

### 클래스가 잘못 붙은 것

- 라벨과 모델의 판단이 어긋난 605장, 그 밖에 의심되는 1,240장을 작은 사진으로 훑어 15장을 제외 (클래스 오류 7, 알아볼 수 없음 3, 스톡 사진 3, 그림 2)

### 확인하지 못한 것

- **라벨 없는 회전익**: 사용한 COCO 모델에 드론 클래스가 없어 체계적으로 찾지 못함
- 모델도 놓친 아주 작은 새와 비행기는 남아 있을 수 있음
- 멀리서 작게 찍힌 고정익은 드론인지 유인기인지 구분할 수 없어 원래 라벨을 따름
- 확인은 사람이 아니라 Claude가 이미지를 보고 수행

## 5. 검증 결과

| 확인 항목 | 결과 |
|---|---|
| 4종 데이터와 비교 | 비행기·헬기 사진을 뺀 21,763장의 박스 위치와 분할이 모두 같고, 클래스 이름도 그대로임 |
| 같은 영상이나 묶음이 학습과 검증·시험에 나뉜 경우 | 외부 시험용 7장만 해당 (외부 시험용은 무조건 시험에 넣기 때문. 학습 사진과 비슷한 장면) |

아래는 4종 데이터에서 잰 값.

| 확인 항목 | 결과 |
|---|---|
| 학습 이미지와 거의 같은 이미지 (6비트 이내, 영상 원본은 자리까지) | 검증 1장, 시험 7장 |

- 학습 이미지와 조금 비슷한 이미지(10비트 이내)는 검증 801장, 시험 964장. 빈 하늘처럼 단순한 배경은 다른 사진도 비슷하게 나와 0이 되지 않음

## 6. 다시 만들기

`aircraft_4class_v1`에서 비행기·헬기(3번)가 있는 사진을 빼고, 라벨 번호를 0→1, 1→0, 2→2로 바꾸면 같은 데이터가 됨.
4종 데이터를 만드는 코드는 저장소 [`Nautika01/Drone-simul`](https://github.com/Nautika01/Drone-simul)의 `data/`에 있음.
