# UR10 온라인 팔레타이징

한 대의 UR10이 컨베이어에서 상자를 골라 두 팔레트 A·B 또는 버퍼에 놓는다. 목표는 같은 시간에 최종 적재를 완료한 고유 상자 수를 늘리는 것이다. [프로젝트 위키](https://github.com/cryscham123/UR10_palletizing/wiki/Team-Overview)

## 시뮬레이션 시작하기

저장소 루트에서 Python 3.10 이상으로 실행한다. 기본 시뮬레이션에는 표준 라이브러리만 필요하다.

```sh
python3 -m palletizer --mode simulation
python3 -m palletizer --mode simulation --menu
python3 -m palletizer --dataset datasets/scenario_001 --environment environments/default.json --planner first_fit --json
```

메뉴에서 데이터셋 폴더, 환경 파일, 알고리즘, RoboDK 재생 여부를 선택할 수 있다. `--json`은 시각별 사건 이력, 상태별 ID, 트럭 잔여 용량과 시간당 처리량을 출력한다. 처리량은 평가 시간 안에 최종 적재된 고유 ID 수에 3,600을 곱하고 평가 시간(초)으로 나눈 값이다. 버퍼 입고와 팔레트 반출은 완료 수를 늘리지 않는다.

| 바꿀 조건 | 입력과 규칙 |
| --- | --- |
| [상자 유입](datasets/scenario_001/boxes.csv) | ID, 입구 도착 시각(초), 길이·폭·높이(mm), 벨트 옆선에서 중심까지의 거리(mm), 회전각(도). 중심이 시야에 들어온 뒤부터 정책에 보인다. |
| [트럭 배차](datasets/scenario_001/trucks.csv) | ID, 도착·출발 시각(초), 팔레트 수용량(장). 전체 일정은 시작 시 공개하며 지연과 취소는 없다. |
| [환경](environments/default.json) | 평가 시간, 벨트 속도와 폭, 시야·집기 범위, 집기·놓기·교체 시간, 버퍼 칸 수, 팔레트 치수와 지지 조건을 지정한다. |

초기 예시는 집기 구간 안에서 작업을 시작하고 구간을 벗어나기 전에 집어야 한다. 로봇이 작업하는 동안에도 벨트가 움직인다. 놓친 상자는 재투입하지 않는다. 버퍼는 크기에 관계없이 칸마다 상자 한 개를 보관한다고 가정한다.

정책은 빈 팔레트가 필요할 때 반출할 자리와 트럭을 고를 수 있다. 예시에서는 트럭 도착 시각부터 출발 직전까지 적재된 팔레트만 반출한다. 반출 즉시 잔여 용량을 한 장 줄이고 그 자리만 `replacement_time_s` 동안 잠근다. 교체는 트럭 출발 이후에 끝나도 된다. 주문과 AMR·지게차 이동은 모델에서 제외했다.

현재 `greedy`와 `first_fit`은 벨트에서 먼저 들어온 상자부터 가능한 적재를 찾고 버퍼에 있는 상자도 확인한다. 팔레트마다 유효한 위치와 회전을 한 개씩 제안한다. 두 방식의 차이는 아래 표에 있다. 지금 집을 상자가 있지만 놓을 수 없으면 교체 중인 자리가 없을 때 반출 가능한 팔레트 중 적재 상자가 많은 쪽을 우선한다. 다음으로 버퍼 보관이나 대기를 검토한다. 예시 입력은 85초 동안 상자 24개와 트럭 3대를 사용하며, 수치는 실측 전 가정이다.

## RoboDK GUI로 보기

Windows에서 표준 위치에 설치한 RoboDK와 바탕화면의 `UR10_EPICK4_Defect_Sorting.rdk`가 있으면 [replay.bat](replay.bat)를 실행한다. 다른 설치 위치는 `ROBODK_HOME`으로 지정한다. 배속은 표시 시간에만 적용된다.

```bat
replay.bat --speed 5
```

RoboDK 앱과 Python API가 설치된 환경에서는 다음 명령으로도 실행할 수 있다.

```sh
python -m palletizer --mode simulation --station desktop --speed 5
python -m palletizer --station ".private/UR10_EPICK4_Defect_Sorting.rdk"
python -m palletizer --mode simulation --animate
```

- `--station desktop`은 사용자 바탕화면과 OneDrive 바탕화면에서 지정한 파일을 찾는다. 파일이 여러 개라면 경로를 직접 지정한다. 신뢰하는 작업장만 사용한다.
- 새 RoboDK 인스턴스에 로컬 작업장 사본을 열어 UR10, RobotiQ EPick Vacuum Gripper (4 Cups), Sorting table 1.5x와 그리퍼의 TCP를 사용한다. 기존 분류용 상자를 숨긴다. 파일과 모델은 저장소에 포함하지 않는다.
- `--animate`만 사용하면 예시 작업장을 만들고 설치된 라이브러리에서 UR10 모델을 찾는다. 모델이 없으면 공구 위치를 표시한다.
- Python에서 결정한 사건을 재생하며 로봇 자세는 역기구학으로 표시한다. 실물 명령을 보내지 않는다. 팔레트·벨트·버퍼 좌표와 이동 시간은 예시값이다. 재생은 충돌 검사나 실제 집기 검증을 대신할 수 없다. 설치 환경에서 API 사용이 제한되면 재생 없이 시뮬레이션을 실행할 수 있다.

## 의사결정 강화학습

선택 환경에 `python -m pip install -r requirements-rl.txt`로 학습 패키지를 설치한다. 아래는 [Gymnasium 환경](palletizer/gym_env.py)과 Maskable PPO의 연결을 점검하는 짧은 예시다. 학습 방법의 성능 비교와 GA·ACO 구현은 이후 과제다.

```python
from pathlib import Path
from sb3_contrib import MaskablePPO
from palletizer.gym_env import PalletizingEnv
from palletizer.scenario import load_scenario

scenario = load_scenario(Path("datasets/scenario_001"), Path("environments/default.json"))
env = PalletizingEnv(scenario)
model = MaskablePPO("MultiInputPolicy", env, n_steps=8, batch_size=8, n_epochs=1, device="cpu")
model.learn(total_timesteps=16)
```

정책은 대기, 적재, 버퍼 보관, 반출 중 현재 가능한 행을 고른다. 보상은 새로 완료한 고유 상자 수다. `action_masks()`로 유효한 행동을 구분한다. 관측 공간을 초과하면 입력을 잘라내지 않고 오류를 표시한다. 로봇 관절과 이동 경로는 학습하지 않는다.

## 카메라 미리보기

저장소 루트에서 Python 3.10 이상을 사용한다. 새 환경에서는 먼저 `python3 -m pip install -r requirements.txt`로 NumPy와 OpenCV를 설치한다. 기존 환경에 ArUco를 지원하는 OpenCV가 있으면 그대로 사용할 수 있다.

```sh
python3 -m palletizer --menu
```

번호나 이름으로 선택한다. 네 번 Enter를 누르면 합성 상자 세 개를 OpenCV로 인식해 A·B·A에 배치한다. 같은 장면을 두 방식으로 비교하려면 다음 명령을 실행한다.

```sh
python3 -m palletizer
python3 -m palletizer --planner first_fit
```

| 옵션 | 고를 수 있는 항목 |
| --- | --- |
| `--camera` | `demo` 합성 장면, `image` 저장 사진, `usb` OpenCV 장치, `frame` 외부 게시 프로그램의 최신 이미지와 메타데이터 |
| `--vision` | `opencv` 빈 배경과 비교해 외곽선 검출, `yolo_pose` 윗면 꼭짓점 네 개 추론 |
| `--planner` | `greedy` 배치 높이가 낮은 팔레트 우선, 같은 높이면 상자가 적은 쪽 우선. `first_fit` A에 자리가 있으면 A 우선 |
| `--frames N` | USB 또는 게시 입력에서 최대 N장 처리. 기본 1장. 데모와 저장 사진은 한 번만 처리 |
| `--json` | 프레임별로 관찰 중심 좌표(m), 방향(rad), 가상 배치 좌표(mm), 회전(도), 제외 사유 출력 |

## 기존 실험 자료로 실행하기

`--smart-fac`에 최신 로컬 작업 폴더를 지정하면 현재 디스크의 `cell/parcel_pose_settings.json`, `cell/config.json`, `cell/calib.json`을 읽어 카메라, 관심 영역, 인식 자료와 팔레트 치수를 가져온다. Git에 올라가지 않은 상자 목록도 설정 경로를 따라 읽는다. 기존 모델, 보정 파일, 사진, 재고는 복사하거나 갱신하지 않는다. 기존의 목적지별 분류와 MILP 설정은 적용하지 않는다.

아래는 두 프로젝트가 나란히 있고 기존 YOLO 가상환경을 사용할 때의 예시다. OpenCV만 사용하려면 일반 `python3`로 실행하고 `--vision opencv`를 지정한다.

```sh
../smart_fac/.venv-pose/bin/python -m palletizer --smart-fac ../smart_fac \
  --camera image --image ../smart_fac/data/parcel/commissioning/current_scene_plan_20261202/scene.png \
  --vision yolo_pose --device cpu --planner greedy
```

YOLO Pose는 기존 환경의 `ultralytics==8.3.237`과 PyTorch로 검증했다. 다른 가중치는 `--model 경로`로 지정한다. 신뢰할 수 있는 로컬 파일 중 단일 클래스 `box_top`, 키포인트 형태 `[4, 3]`인 모델을 사용한다. 장치는 `--device cpu` 또는 GPU 번호로 지정한다.

## 카메라별 설정 저장하기

[데모 설정](configs/demo.json)과 [카메라 설정 예시](configs/camera.example.json)를 참고한다. 장치별로 예시를 `.private/lab.json` 등에 복사해 경로와 치수를 맞춘다. JSON의 상대 경로는 그 파일의 폴더 기준이고 명령행 경로는 실행 폴더 기준이다. 명령행 옵션은 설정값을 덮어쓰며, 메뉴를 열면 마지막에 고른 값을 사용한다.

```sh
python3 -m palletizer --config .private/lab.json --camera image --image .private/scene.png
python3 -m palletizer --config .private/lab.json --camera usb --index 0 --frames 5
python3 -m palletizer --config .private/lab.json --camera frame --frame-path .private/frame.png
```

- 실제 입력에는 같은 고정 카메라 구도와 해상도의 빈 배경 및 평면 보정이 필요하다. 보정 JSON에는 픽셀을 평면 좌표(m)로 변환하는 3×3 행렬 `H`, `z_top`, `ref_rotvec`를 둔다. 선택 항목 `polygon_xy`는 설정 최상위에 평면 좌표 쌍의 배열로 지정한다. 생략하면 전체 화면을 사용한다. 카메라 변경 시 구도와 보정의 일치 여부는 별도로 확인한다.
- `frame`은 기존 게시 프로그램이 갱신하는 이미지와 같은 이름의 JSON을 읽는다. 게시 프로그램은 별도로 실행되어 있어야 한다. 갱신 시간, 유효 상태, 해상도와 제공된 해시를 검사한다.
- [상자 목록](configs/demo-boxes.json)은 높이 60 mm인 상자용이다. `marker_mode`는 `aruco` 또는 `qr`이다. 예를 들어 ArUco 4×4 50 사전의 1번은 B01이다. 마커는 ID 식별에 쓰고 중심과 방향은 상자 외곽에서 계산한다. 미등록, 치수 불일치, 중복 ID 등은 가상 배치에서 제외한다.

## 카메라 결과 해석과 확장

각 프레임은 **빈 팔레트 두 개에서 시작하는 독립적인 미리보기**다. 한 장에서 인식한 상자를 비교 재현을 위해 ID 순으로 넣는다. 두 방식 모두 팔레트 경계, 상자 간격, 높이, 지지 면적과 중심 지지, 0°·90° 회전을 검사한다. 출력 좌표는 각 팔레트에서 상자 바닥의 왼쪽 아래 모서리다. 데모의 300×300×180 mm와 간격 30 mm는 기존 설정에서 가져온 예시값이다.

카메라 미리보기에는 로봇 제어와 실물 재고 갱신이 포함되지 않는다. 연속 프레임의 가상 배치 개수를 더하면 같은 상자가 중복될 수 있다.

모듈을 등록하면 메뉴에서 선택할 수 있다. 연결 흐름은 [runtime.py](palletizer/runtime.py)에서 확인할 수 있다.

| 등록 위치 | 구현할 동작 |
| --- | --- |
| [CAMERAS](palletizer/cameras.py) | 설정을 받아 BGR 이미지와 동기화된 마커용 원본 또는 `None`을 쌍으로 내보내는 제너레이터 |
| [VISION_BACKENDS](palletizer/perception.py) | `detect(frame, roi, qr_frame)`로 관찰 목록을 반환하고 `last_rejections`에 제외 사유를 기록하는 검출기 생성 |
| [PLANNERS](palletizer/planning.py) | `PalletSpec`으로 생성하고 `place(box_id, size_mm)` 호출 시 가상 상태를 갱신한 뒤 `Placement` 또는 배치 불가 시 `None` 반환. 시간 기반 실험에서는 `candidates`, `snapshot`, `confirm`, `release`를 사용 |

장비 없이 테스트하려면 `python3 -m unittest discover -s tests`를 실행한다.
