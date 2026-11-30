# 백엔드 연동 가이드

프론트엔드 연동에 필요한 내용만 정리한 문서다. 설계 배경과 아직 정하지 못한 항목은 api_spec.md에 있다.

Base URL: https://jun-3s--soccer-shot-api-fastapi-app.us-east.modal.run

스웨거 화면: https://jun-3s--soccer-shot-api-fastapi-app.us-east.modal.run/docs

CORS는 모든 출처를 허용하도록 되어 있어 별도 설정 없이 호출할 수 있다.

**영상을 올려 분석하는 것까지 서버에서 동작한다.** 분석 한 번에 30초 안팎이 걸린다.

**한동안 요청이 없으면 서버가 내려간다.** 다시 깨어나는 데 5초 남짓 걸리므로 첫 요청이 느릴 수 있다. **깨어나면서 메모리가 비워지므로, 그 전에 만든 분석 작업과 보정 결과는 사라진다.** 작업을 만들고 한참 뒤에 조회하면 404가 날 수 있다.

**이전 주소(onrender.com)는 더 쓰지 않는다.** 그 환경은 메모리 한도가 512MB인데 분석이 900MB 이상을 써서 업로드할 때마다 서버가 재시작되었다. 위 주소로 바꿔서 쓰면 된다.

직접 서버를 띄워 쓰려면 1장을 참고한다. 그 경우 Base URL은 http://localhost:8000 이다.

---

## 1. 서버 실행

배포된 서버를 쓰면 실행할 것이 없다. 위의 Base URL로 바로 호출하면 된다. 아래는 직접 띄워 쓰고 싶을 때만 해당한다.

### 가볍게 띄우기

연동에 필요한 기능만 쓸 때다. 설치가 금방 끝난다. backend 폴더에서 실행한다.

pip install -r requirements-api.txt
SAMPLE_DATA=1 uvicorn main:app

예시 작업 조회, 결과 조회, 진행률 구독, 보정 상태 조회가 모두 동작한다. 영상을 올려 분석하는 것만 503으로 막힌다.

### 분석까지 띄우기

실제 영상 분석을 직접 돌려볼 때다. **배포된 서버에서도 분석이 동작하므로 반드시 필요하지는 않다.** 설치 용량이 2GB 정도로 크다.

**파이썬은 3.12를 쓴다.** scipy가 3.13용 설치 파일을 제공하지 않아, 3.13에서는 소스 빌드로 넘어가면서 설치가 실패한다.

pip install -r requirements.txt
uvicorn main:app

**모델 파일이 따로 필요하다.** backend 폴더에 yolov8s.pt와 goal_segment_best.pt가 있어야 한다. 용량이 커서 저장소에 포함하지 않으므로 AI 파트에서 받는다. 모델이 없으면 업로드와 검증까지는 동작하지만 분석 단계에서 실패한다.

**설치 후 아래를 확인한다.**

python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'TrackerCSRT_create'))"

**4.13.0과 True가 나와야 한다.** 공 추적에 opencv의 추가 기능 묶음(contrib)이 필요한데, 다른 버전의 opencv가 이미 설치되어 있으면 그쪽이 우선해 추적 단계에서 중단된다. False가 나오면 아래로 맞춘다.

pip install opencv-contrib-python==4.13.0.92

분석 한 번에 20초 안팎이 걸리고 메모리를 1GB 가까이 쓴다.

### 스웨거

어느 쪽으로 띄우든 아래에서 요청과 응답 형태를 직접 확인하고 시험 호출도 할 수 있다.

- 스웨거 화면: http://localhost:8000/docs
- 원본 문서(타입 생성용): http://localhost:8000/openapi.json

---

## 1-1. 예시 작업 (영상 없이 결과 받아보기)

영상을 올리고 분석이 끝날 때까지 기다리지 않아도 결과 화면을 만들어볼 수 있도록, 미리 준비된 작업을 넣어뒀다. **배포된 서버에는 이미 들어가 있어 그냥 호출하면 된다.** 직접 띄울 때는 SAMPLE_DATA=1 을 붙여 실행한다.

고정된 id로 바로 조회된다. 결과 조회와 진행률 구독 둘 다 된다. 이미 끝난 작업이라 구독하면 지난 진행률 없이 complete만 즉시 온다.

| id                        | 조회 경로                               | 내용                                 |
| ------------------------- | --------------------------------------- | ------------------------------------ |
| sample-valid              | /analyses/sample-valid/result           | 골인 성공. 78점, 궤적 25점           |
| sample-undetermined       | /analyses/sample-undetermined/result    | 골인 판정 보류. 속도만 나온 가장 흔한 경우 |
| sample-portrait           | /analyses/sample-portrait/result        | 골대 밖 통과로 0점. 세로 영상(1080x1920) |
| sample-no-ball            | /analyses/sample-no-ball/result         | 실패. BALL_NOT_DETECTED, 궤적 없음   |
| sample-low-confidence     | /analyses/sample-low-confidence/result  | 실패. LOW_CONFIDENCE, 궤적 일부 포함 |
| sample-track-short        | /analyses/sample-track-short/result     | 실패. TRACK_TOO_SHORT                |
| sample-calibration-ok     | /calibrations/sample-calibration-ok     | 보정 성공                            |
| sample-calibration-failed | /calibrations/sample-calibration-failed | 보정 실패. CHESSBOARD_NOT_FOUND      |

진행률 구독은 아래처럼 호출한다.

/analyses/sample-valid/events

**예시 작업에는 실제 영상 파일이 없다.** 원본 영상 조회와 결과 이미지 조회는 404가 난다. 그 두 가지는 영상을 직접 올려야 확인할 수 있다.

환경변수를 주지 않으면 예시는 들어가지 않는다. 개발 편의용이므로 연동이 끝나면 제거할 예정이다.

---

## 1-2. 진행률이 올라가는 작업 만들기

위의 예시 작업은 이미 끝나 있어 구독하면 complete만 즉시 온다. 진행률이 0에서 100까지 올라가는 화면을 확인하려면 아래를 쓴다.

POST /analyses/demo

영상 없이 분석 작업이 하나 생기고, 그 순간부터 진행률이 올라간다. **응답이 업로드와 같은 형태이므로 업로드 호출만 이 주소로 바꾸면 이후 흐름은 그대로 동작한다.**

{ "id": "24c3e913-5460-4862-8248-8b75bcc67f4e" }

받은 id로 평소처럼 구독하면 된다.

/analyses/{id}/events

**진행률은 아래 순서로 올라간다.** 분석 단계와 같은 구간이다.

| 구간    | 단계               |
| ------- | ------------------ |
| 0~15    | 정지 공 탐색       |
| 15~90   | 프레임별 탐지·추적 |
| 90~100  | 궤적 계산          |

**끝났을 때 받을 결과를 고를 수 있다.** 성공뿐 아니라 실패 화면도 진행률과 함께 확인하라고 둔 것이다.

| outcome        | 결과                                              |
| -------------- | ------------------------------------------------- |
| valid          | 기본값. 정상 결과가 complete로 온다               |
| no-ball        | BALL_NOT_DETECTED. complete로 오며 궤적이 비어 있다 |
| low-confidence | LOW_CONFIDENCE. complete로 오며 궤적이 일부 담긴다  |
| track-short    | TRACK_TOO_SHORT. complete로 온다                   |
| error          | 분석을 시작조차 못 한 경우. complete가 아니라 failed로 온다 |

**걸리는 시간도 정할 수 있다.** seconds로 지정하고 기본값은 20초다. 3초에서 120초 사이로 받는다.

POST /analyses/demo?outcome=no-ball&seconds=10

**이 작업에는 원본 영상이 없다.** 영상 조회와 결과 이미지 조회는 404가 난다.

**분석 모델이 준비될 때까지만 두는 임시 엔드포인트다.** 실제 분석이 동작하면 제거한다.

---

## 2. 분석 흐름

영상 업로드와 진행률 구독이 분리되어 있다. 업로드로 id를 받고, 그 id로 구독한다. 연결이 끊겨도 id만 있으면 다시 붙을 수 있다.

1. POST /analyses 로 영상을 올리고 id를 받는다
2. GET /analyses/{id}/events 로 진행률을 구독한다
3. complete 이벤트로 결과를 받는다
4. 필요하면 GET /analyses/{id}/video 로 원본 영상을, GET /results/{파일명} 으로 결과 이미지를 가져온다
5. 그만두려면 DELETE /analyses/{id} 로 취소한다. 올린 영상과 결과가 삭제된다

구독을 안 하거나 중간에 끊어도 **분석은 서버에서 끝까지 진행된다.** 나중에 다시 구독하면 지난 진행률 없이 결과만 즉시 받는다.

### 2.1 POST /analyses

multipart/form-data로 보낸다. 영상 외에 두 값을 함께 보낼 수 있다.

| 필드            | 필수 | 설명                                                          |
| --------------- | ---- | ------------------------------------------------------------- |
| file            | 예   | 분석할 영상                                                   |
| calibration_id  | 아니오 | 쓸 보정의 id. 보정 결과로 받은 값을 그대로 넣는다            |
| capture_options | 아니오 | 촬영 조건을 담은 JSON 문자열. 아래 4-2 참고                  |

**calibration_id를 보내면 그 보정값으로 분석한다.** 보내지 않으면 수평 화각 60도를 가정하므로 속도가 기기에 따라 틀어질 수 있다. 보정 영상과 분석 영상의 화면 비율이 다르면 보정이 적용되지 않고 분석은 그대로 진행된다.

성공하면 202와 함께 아래를 돌려준다.

{ "id": "3f2a9c10-5d7e-4b61-9a2f-7c1e8d4b0a55" }

업로드 조건에 맞지 않으면 202 대신 오류를 돌려준다. 아래 5장 참고.

### 2.2 GET /analyses/{id}/events

서버 전송 이벤트로 진행률과 결과를 받는다. 각 줄은 data: 뒤에 JSON이 오는 형식이다.

| type      | 언제                        | 내용                                      |
| --------- | --------------------------- | ----------------------------------------- |
| progress  | 진행률이 바뀔 때            | { "type": "progress", "value": 45 }       |
| keepalive | 진행률 변화가 없는 동안     | { "type": "keepalive" }                   |
| complete  | 분석이 끝났을 때            | { "type": "complete", "data": 결과 객체 } |
| failed    | 분석 자체를 수행 못 한 경우 | { "type": "failed", "message": "..." }    |
| cancelled | 취소된 작업을 구독한 경우   | { "type": "cancelled" }                  |

**complete와 failed의 구분 기준**이 중요하다. 분석 파이프라인이 끝까지 실행되면 공을 못 찾았든 신뢰도가 낮든 **complete로 온다.** 결과 객체의 status가 ANALYSIS_FAILED가 되고 failure_reason에 원인이 담긴다. failed는 모델 로드 실패처럼 분석을 시작조차 못 한 경우에만 온다.

keepalive는 진행률이 안 바뀌는 동안 약 0.2초 간격으로 계속 나간다. 이름 있는 데이터 이벤트라 브라우저가 그대로 전달한다.

complete나 failed를 받으면 서버가 스트림을 닫는다. 받은 쪽에서도 연결을 닫아야 한다. 안 닫으면 브라우저가 끊긴 줄 알고 자동으로 다시 붙고, 이미 끝난 작업이라 complete를 또 받는 일이 반복된다.

존재하지 않는 id로 요청하면 스트림 대신 404가 온다.

### 2.3 GET /analyses/{id}/result

스트림을 열지 않고 결과만 가져온다. 새로고침 후 결과 화면을 복원할 때 쓴다.

| 상태 코드 | 내용                                                  |
| --------- | ----------------------------------------------------- |
| 200       | 결과 객체                                             |
| 202       | 아직 분석 중. { "status": "RUNNING", "progress": 45 } |
| 404       | 없는 id                                               |
| 500       | 분석 중 서버 예외                                     |

### 2.4 GET /analyses/{id}/video

분석에 사용한 원본 영상을 돌려준다. 궤적을 영상 위에 그릴 때 쓴다. 부분 요청을 지원하므로 브라우저에서 탐색이 된다.

보관 기간 7일이 지나 파일이 정리되면 id가 살아 있어도 VIDEO_NOT_FOUND가 온다.

### 2.5 DELETE /analyses/{id}

분석을 취소하고 올린 영상과 결과를 지운다.

**진행 중인 분석이 즉시 멈추지는 않는다.** 영상을 한 프레임씩 도는 처리를 중간에 끊으면 파일이 반쯤 쓰일 수 있어, 분석은 끝까지 두고 **결과만 버린다.** 취소한 시점부터 진행률과 결과를 더는 받을 수 없다.

| 상태 코드 | 내용                                                   |
| --------- | ------------------------------------------------------ |
| 200       | { "status": "CANCELLED", "message": "..." }            |
| 200       | { "status": "ALREADY_FINISHED", "message": "..." }      |
| 404       | 없는 id                                                |

진행 중이던 작업이면 CANCELLED, 이미 끝나 있었으면 ALREADY_FINISHED가 온다. 어느 쪽이든 영상과 결과 이미지는 삭제된다.

**구독 중이던 연결에는 cancelled 이벤트가 가고 스트림이 닫힌다.** 2.2의 이벤트 표를 참고한다.

취소한 뒤 결과나 영상을 조회하면 404와 함께 ANALYSIS_CANCELLED가 온다. 없는 id(JOB_NOT_FOUND)와 구분된다.

### 2.6 GET /results/{파일명}

결과 오버레이 이미지를 돌려준다. 결과 객체의 trajectory_image 값을 그대로 경로에 넣는다.

---

## 3. 분석 결과 객체

complete 이벤트의 data와 결과 조회의 200 응답이 같은 형태다.

| 필드                | 타입   | 설명                                 |
| ------------------- | ------ | ------------------------------------ |
| status              | string | VALID 또는 ANALYSIS_FAILED           |
| score               | int    | 슈팅 점수 0~100. 채점 못 해도 0      |
| score_status        | string | EVALUATED 또는 NOT_EVALUATED         |
| speed_kmh           | float  | 추정 슈팅 속도                       |
| goal                | bool   | 골인 추정. 판정 불가도 false로 온다  |
| goal_status         | string | GOAL, OUTSIDE, UNDETERMINED          |
| trajectory          | array  | 공 궤적. { x, y, frame } 객체의 배열 |
| fps                 | float  | 영상의 초당 프레임 수                |
| frame_size          | object | 좌표 기준 해상도. { width, height }  |
| confidence          | float  | 분석 신뢰도 0~1                      |
| processing_time_sec | float  | 분석 소요 시간                       |
| trajectory_image    | string | 결과 이미지 파일명                   |
| comment             | string | 속도 구간별 코멘트                   |
| flight_start_frame  | int    | 속도를 잰 비행 구간의 시작 프레임. 없으면 null |
| flight_end_frame    | int    | 속도를 잰 비행 구간의 끝 프레임. 없으면 null   |
| flight_end_reason   | string | 구간이 끝난 이유                               |
| goal_area           | object | 골대 사각형 { x1, y1, x2, y2 }. 못 찾으면 null |
| goal_verdict        | object | 화면에 표시할 골인 판정과 그 근거. 판정 자체가 없으면 null |
| goal_entry_image    | string | 판정 근거 확인용 이미지 파일명. 화면 표시용이 아니다 |
| observation_image   | string | 관측 확인용 이미지 파일명. 화면 표시용이 아니다 |
| failure_reason      | string | status가 ANALYSIS_FAILED일 때만 포함 |

**goal_verdict는 goal_status와 다를 수 있다.** goal_status는 골대 실측 정보로
계산한 **계측 결과**만 담는다. goal_verdict는 계측이 서지 않을 때 **골망 움직임이나
사용자 확인**으로 내린 판정까지 포함하므로, goal_status가 UNDETERMINED인데
goal_verdict가 GOAL일 수 있다. **화면에 보여줄 판정은 goal_verdict다.**

| goal_verdict 항목 | 뜻 |
| --- | --- |
| status | GOAL, OUTSIDE, UNDETERMINED |
| basis  | 판정 근거. 아래 표 참고. 판정을 못 하면 null |
| evidence_frames | 판정 근거가 된 프레임 번호. 없으면 빈 배열 |

| basis | 뜻 | 신뢰도 |
| --- | --- | --- |
| MEASURED_PLANE_ESTIMATE | 골대 실측 면으로 계산한 통과 추정 | 가장 높다 |
| VIDEO_NET_AND_BALL_EVIDENCE | 골망이 흔들리고 이후에도 공이 골대 안에서 관측됨 | 영상 근거이며 계측이 아니다 |
| USER_REVIEW | 사용자가 골인으로 확인한 영상 | 시연용 |

**근거를 함께 표시한다.** VIDEO_NET_AND_BALL_EVIDENCE는 실측 계측이 아니므로
MEASURED_PLANE_ESTIMATE와 같은 문구로 보여주면 확정 판정처럼 읽힌다.

실제 응답 예시다.

{
  "status": "VALID",
  "score": 78,
  "speed_kmh": 93.7,
  "goal": false,
  "trajectory": [
    { "x": 150.0, "y": 540.0, "frame": 0 },
    { "x": 240.0, "y": 440.0, "frame": 3 },
    { "x": 350.0, "y": 355.0, "frame": 6 }
  ],
  "fps": 29.97,
  "frame_size": { "width": 1920, "height": 1080 },
  "confidence": 0.82,
  "processing_time_sec": 34.2,
  "trajectory_image": "20261102_141557_shot_result.jpg",
  "comment": "아마추어를 뛰어넘은 멋진 슈팅!"
}

**좌표 규칙**

- trajectory의 x와 y는 **원본 영상 해상도 기준 픽셀 좌표**다. 왜곡 보정을 적용한 경우에도 보정 전 원본 기준으로 변환해서 보낸다.
- frame은 **0부터 시작하는 프레임 번호**다. fps와 함께 쓰면 재생 시간을 계산할 수 있다.
- frame_size는 좌표가 기준으로 삼은 해상도다. 백엔드는 영상을 축소하지 않으므로 원본 해상도와 같지만, 화면 표시 배율 계산의 기준으로 쓰라고 함께 보낸다.

**실패한 경우**에도 같은 형태로 온다. score와 speed_kmh는 0이고, trajectory는 추적이 시작되기 전에 실패했으면 빈 배열, 그 이후 단계에서 실패했으면 그때까지 추적된 좌표가 담긴다. fps와 frame_size는 실패해도 채워진다.

---

## 4. 카메라 보정 흐름

분석과 달리 **스트리밍을 쓰지 않고 주기적으로 조회**한다. 보정은 처리 단계가 나뉘지 않고 시간도 짧아 진행률에 담을 정보가 없기 때문이다.

1. POST /calibrations 로 체스보드 영상을 올리고 id를 받는다
2. GET /calibrations/{id} 를 1초 간격으로 호출한다
3. 202가 오면 진행 중, 200이 오면 끝난 것이다
4. 성공했으면 그 id를 분석 요청의 calibration_id로 보낸다

체스보드는 **내부 코너 9x6, 한 칸 25mm**를 전제한다. 안내 화면의 인쇄 파일도 같은 값이어야 한다.

보정 영상은 분석과 조건이 같지만 **최소 길이만 5초**다. 여러 위치와 각도의 프레임이 필요하기 때문이다.

업로드할 때 **profile_label 필드로 보정에 이름을 붙일 수 있다.** 사용자가 기기를 여러 개 쓸 때 목록에서 구분하기 위한 것이고, 보내지 않으면 "카메라 설정"이 된다.

### 조회 응답

진행 중이면 202와 함께 아래가 온다.

{ "status": "CALIBRATING", "progress": 40 }

성공하면 200과 함께 아래가 온다.

{
  "status": "VALID",
  "frame_size": { "width": 1920, "height": 1080 },
  "used_frames": 23,
  "reprojection_error": 0.418,
  "focal_length": { "fx": 1452.31, "fy": 1449.87 },
  "principal_point": { "cx": 963.52, "cy": 539.11 }
}

보정에 실패해도 **200으로 온다.** status가 FAILED가 된다.

{ "status": "FAILED", "failure_reason": "CHESSBOARD_NOT_FOUND", "used_frames": 0 }

재투영 오차의 품질 구분(양호, 보통, 재촬영 권장)은 화면에서 정한 기준이다. 백엔드는 값만 보낸다. 다만 **오차가 2px를 넘으면 보정값을 믿을 수 없다고 보고 실패로 처리한다.** 그 경우 CALIBRATION_FAILED가 온다.

### 4-1. GET /camera-profiles

저장된 보정 목록이다. 성공한 보정만 담긴다. 사용자가 보정을 여러 번 했을 때 어느 것으로 분석할지 고르게 할 때 쓴다.

{
  "profiles": [
    {
      "id": "ed060bf6-f871-46d5-8a5a-817b24090175",
      "label": "아이폰 기본 카메라",
      "resolution": [1920, 1080],
      "rms_error": 0.4182
    }
  ]
}

id를 분석 요청의 calibration_id로 그대로 넣으면 된다. **resolution을 보고 분석할 영상과 화면 비율이 같은 보정을 고른다.** 비율이 다르면 보정이 적용되지 않는다.

### 4-2. 촬영 조건 (capture_options)

분석 요청에 JSON 문자열로 보내는 선택 항목이다. 보내지 않아도 분석은 동작한다.

| 항목                 | 값                                   | 설명                                         |
| -------------------- | ------------------------------------ | -------------------------------------------- |
| same_camera_settings | true / false                         | 보정할 때와 같은 카메라 설정으로 찍었는지     |
| uncropped            | true / false                         | 영상을 자르지 않았는지                        |
| timing_mode          | unknown / normal / slow_motion       | 슬로모션 여부                                 |
| capture_fps          | 숫자                                 | 슬로모션일 때 실제 촬영 fps                   |
| slowdown_factor      | 1 이상의 숫자                        | 슬로모션 배속                                 |
| analysis_mode        | calibrated / automatic               | 보정 없이 기본 화각으로 추정할지              |
| fixed_goal_setup_id  | 등록한 설정의 id                     | 한 골대·한 구도로 계속 찍을 때 쓰는 저장된 설정 |

**fixed_goal_setup_id는 골대 실측과 카메라 보정을 한 번만 등록해 두고 다시 쓰는 방식이다.** 삼각대를 고정하고 11m 지점에서 찍는 경우에 쓴다. 분석이 영상의 해상도와 구도, 공의 출발 위치가 등록된 설정과 맞는지 확인한 뒤 골인 판정에 사용한다. 설정 등록은 아직 서버 요청이 아니라 저장소의 도구로 한다.

**fixed_goal_setup_id를 보낼 때는 calibration_id를 함께 보내지 않아도 된다.** 등록한 설정에 카메라 보정이 이미 들어 있다. 둘을 함께 보내면 **고정 설정을 쓰고 calibration_id는 적용하지 않는다.**

**슬로모션 영상은 재생 시간과 실제 시간이 달라 속도가 틀어진다.** 슬로모션으로 찍었다면 timing_mode를 slow_motion으로 주고 배속이나 촬영 fps를 함께 보내야 한다.

capture_fps와 slowdown_factor는 timing_mode가 slow_motion일 때만 받는다. 값이 올바르지 않으면 422와 함께 INVALID_CAPTURE_OPTIONS가 온다.

---

## 5. 오류 코드

### 업로드 단계 (분석과 보정 공통)

요청이 거절되면 아래 형태로 온다.

{ "error_code": "UNSUPPORTED_MEDIA_TYPE", "message": "지원하지 않는 형식의 파일입니다" }

| 상태 코드 | error_code             | 조건                       |
| --------- | ---------------------- | -------------------------- |
| 400       | MISSING_FILE           | file 필드가 없음           |
| 413       | FILE_TOO_LARGE         | 200MB 초과                 |
| 413       | VIDEO_TOO_LONG         | 30초 초과                  |
| 413       | VIDEO_TOO_SHORT        | 1초 미만 (보정은 5초 미만) |
| 415       | UNSUPPORTED_MEDIA_TYPE | mp4, mov가 아님            |
| 415       | RESOLUTION_TOO_LOW     | 짧은 변 480px 미만         |
| 415       | UNREADABLE_VIDEO       | 영상 정보를 읽을 수 없음   |
| 422       | INVALID_CAPTURE_OPTIONS | capture_options 값이 올바르지 않음 |
| 503       | ANALYSIS_UNAVAILABLE   | 분석 라이브러리가 없는 환경 |

### 조회 단계

| 상태 코드 | error_code            | 조건                           |
| --------- | --------------------- | ------------------------------ |
| 404       | JOB_NOT_FOUND         | 없는 분석 id                   |
| 404       | ANALYSIS_CANCELLED    | 취소된 분석의 결과나 영상 조회 |
| 404       | VIDEO_NOT_FOUND       | 영상이 보관 기간 경과로 삭제됨 |
| 404       | IMAGE_NOT_FOUND       | 없는 결과 이미지               |
| 404       | CALIBRATION_NOT_FOUND | 없는 보정 id                   |
| 500       | ANALYSIS_ERROR        | 분석 중 서버 예외              |

**오류 응답은 전부 error_code와 message 두 필드로 통일되어 있다.**

### 분석 실패 원인 (failure_reason)

결과 객체 안에 담겨 온다. 업로드 오류와는 다른 층위다.

| 코드              | 의미                       |
| ----------------- | -------------------------- |
| BALL_NOT_DETECTED | 정지 상태의 공을 찾지 못함 |
| TRACK_TOO_SHORT   | 추적된 궤적이 너무 짧음    |
| FIT_FAILED        | 궤적 계산 실패             |
| LOW_CONFIDENCE    | 신뢰도가 기준에 미달       |

	

뒤의 세 가지는 사용자 관점에서 모두 "공을 제대로 추적하지 못했다"에 해당하므로 같은 화면을 써도 된다. 백엔드가 나눠 두는 것은 데이터 파트가 실패 사례를 분류할 때 어느 단계에서 실패했는지 구분하기 위해서다.

GOAL_NOT_DETECTED 코드도 정의되어 있으나 골인 판정 로직이 없어 아직 반환되지 않는다.

### 보정 실패 원인

| 코드                 | 의미                                   |
| -------------------- | -------------------------------------- |
| CHESSBOARD_NOT_FOUND | 어느 프레임에서도 체스보드를 찾지 못함 |
| NOT_ENOUGH_FRAMES    | 찾긴 했으나 계산에 필요한 5장에 미달   |
| VIDEO_OPEN_FAILED    | 영상을 열 수 없음                      |
| CALIBRATION_FAILED   | 보정 계산 실패                         |
| SAVE_FAILED          | 보정값 저장 실패                       |

앞의 두 가지는 안내가 달라야 한다. 전자는 체스보드가 화면에 제대로 들어오지 않은 것이고, 후자는 더 길게 여러 각도로 촬영해야 한다는 뜻이다.

---

## 6. 업로드 제한값

| 항목        | 분석               | 보정               |
| ----------- | ------------------ | ------------------ |
| 확장자      | mp4, mov           | mp4, mov           |
| 최대 용량   | 200MB              | 200MB              |
| 길이        | 1초 이상 30초 이하 | 5초 이상 30초 이하 |
| 최소 해상도 | 짧은 변 480px 이상 | 짧은 변 480px 이상 |

프론트엔드가 먼저 정한 값을 그대로 채택했다. 한쪽에서만 바꾸면 화면에서는 통과한 영상이 서버에서 거절되므로, 변경이 필요하면 양쪽이 같이 바꿔야 한다.

---

## 7. 지금 안 되는 것

연동하기 전에 알고 계셔야 할 제약이다.

**분석 중에 서버가 내려가면 작업이 사라진다.** 작업 정보를 서버 메모리에 두기 때문이다. 분석은 30초 안팎이라 보통 문제가 없지만, 만들어 둔 작업을 한참 뒤에 조회하면 404가 날 수 있다.

**goal_status는 대부분 보류로 나온다.** 판정 로직 자체는 9주차에 들어갔다. 다만 영상마다 실제 골대 면의 치수와 위치를 입력해야 골라인 통과를 추정할 수 있는데, 지금은 그 정보가 없어 AI 파트가 확인한 영상 20개 모두 보류로 나왔다.

**goal_verdict는 그래도 판정이 날 수 있다.** 계측이 서지 않을 때 **골망 움직임과 공의 후속 관측**으로 판정하는 경로가 생겼다. 다만 영상 근거이며 계측이 아니므로 basis를 함께 보여 구분해야 한다. 근거를 찾지 못하면 goal_verdict의 status도 UNDETERMINED다.

**goal의 false와 score의 0은 각각 두 가지를 뜻하므로, 구분할 수 있도록 상태 값을 함께 보낸다.**

| goal_status  | 뜻                              |
| ------------ | ------------------------------- |
| GOAL         | 골대 안쪽으로 통과한 것으로 추정 |
| OUTSIDE      | 골대 바깥쪽으로 통과한 것으로 추정 |
| UNDETERMINED | 판정할 수 없음                   |

| score_status  | 뜻                            |
| ------------- | ----------------------------- |
| EVALUATED     | 채점됨. 0점이면 실제로 0점     |
| NOT_EVALUATED | 채점하지 못함. score의 0은 의미 없음 |

**지금은 대부분 UNDETERMINED와 NOT_EVALUATED로 온다.** 골대 면 정보가 들어가면 판정과 채점이 나온다.

**궤적을 어디까지 그릴지는 flight_end_frame으로 정한다.** 궤적은 공을 찬 프레임부터 추적이 끝날 때까지(보통 영상 끝)를 모두 담고 있어, 그대로 그리면 골망에 닿은 뒤 흔들리거나 바닥을 구른 점까지 그려진다.

**화면에서 골대와 겹치는 시점을 기준으로 삼으면 너무 이르다.** 골대는 멀리 있고 공은 그 앞을 날아가는 중이어서, 평면에 찍힌 그림에서는 실제로 골대에 닿기 한참 전부터 겹쳐 보인다. 그래서 그 시점을 알려 주던 goal_entry_frame과 goal_line_frame은 응답에서 제거했다. 판정 근거가 된 프레임은 goal_verdict의 evidence_frames가 근거 종류와 함께 알려 준다.

goal_area는 궤적과 같은 원본 영상 좌표계이므로 영상 위에 그대로 겹쳐 그릴 수 있다.

**비행 구간은 공이 날아간 전체 범위가 아니다.** 속도를 재기 위해 차고 난 직후 **최대 0.45초**까지만 자른 구간이다. 그래서 공이 오래 날아가는 영상에서는 구간이 끝난 뒤에도 공이 계속 날아간다.

구간이 끝난 이유를 함께 보내므로 그 값을 보고 판단한다.

| flight_end_reason   | 뜻                                        |
| ------------------- | ----------------------------------------- |
| EARLY_WINDOW_LIMIT  | 0.45초 한도에 걸림. **공은 더 날아갔을 수 있다** |
| OBSERVATION_GAP     | 공을 놓쳐 구간이 끊김                      |
| TRACKING_ENDED      | 추적이 끝나 구간도 끝남                    |

TRACKING_ENDED면 그 프레임까지가 실제로 추적한 전부이므로 그대로 써도 된다. EARLY_WINDOW_LIMIT이면 뒤가 더 있을 수 있으므로 화면에서 따로 판단해야 한다.

**서버를 재시작하면 진행 중이거나 끝난 작업을 조회할 수 없다.** 작업 정보를 서버 메모리에 두기 때문이다. 영상 파일은 7일 남지만 id로 찾을 수 없게 된다. **배포된 서버는 15분 동안 요청이 없으면 잠들면서 같은 일이 일어나므로, 작업을 만들고 한참 뒤에 조회하면 404가 날 수 있다.** 저장된 보정도 함께 사라진다.

**사용자 구분이 없다.** id를 알면 누구나 조회할 수 있다. 로그인이나 권한 확인이 없다.

---

## 8. 문의가 있던 항목에 대한 답

프론트엔드 API 명세 v1에서 확인이 필요하다고 표시한 항목에 대한 현재 상태다.

**오류 응답 형식** — 모든 오류가 error_code와 message 두 필드로 통일되어 있다. 5장 참고.

**교차 출처 설정** — 모든 출처를 허용하도록 되어 있어 별도 설정 없이 호출된다. 배포 시점에는 좁혀야 한다.

**연결 유지 신호 형식** — 이름 있는 데이터 이벤트로 보내므로 브라우저가 그대로 전달한다. 약 0.2초 간격이라 60초 시간 초과에 걸릴 일은 없다.

**진행률 단계 값** — 어떤 값을 기대하는지 확인이 필요하다. 현재는 0에서 100 사이의 정수만 보내고 단계 이름은 보내지 않는다. 분석 내부적으로는 정지 공 탐색이 0~15, 프레임별 탐지와 추적이 15~90, 궤적 계산과 시각화가 90~100 구간이다. 단계 이름이 필요하면 추가할 수 있다.
