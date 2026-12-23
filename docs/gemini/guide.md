# Gemini 사진 분석

초기 MVP는 [전용 Compose 설정](../../compose.hydrogen.yaml)에서 `gemini-4-hydrogen`을 LOW로 호출한다. 가구와 가전을 찾아 치수를 추정하고 기존 `POST /analyze-furniture`와 콜백 형식을 유지한다. 전송 대상별로 사진 이용이 허용된 환경에서만 실호출을 켠다.

모드 지정 없이 서버를 실행하면 기존 `boxer` 경로를 사용한다. 전용 Compose는 기존 배포 워크플로를 변경하지 않는다. 실험용 식탁·냉장고 치수 보정과 공통 여유율, 의류 포장량 추정은 이 경로에 적용되지 않는다.

## 사진에서 차량 추천까지

1. 앱이 선택된 사진을 업로드하고 견적 ID를 발급받는다. AI 서버는 견적당 원본과 사본을 구분하고 사진마다 같은 질문을 적용한다. 사본은 응답을 재사용한다. 확대 분석은 하지 않는다.
2. [B 질문](../../gemini/pipeline.py)은 사진의 배치와 세부 유형을 우선한다. 판단하기 어려운 변만 일반 규격으로 보완하고, 추정 근거가 없는 변은 `null`로 둔다. 치수 자체에 여유율을 추가하지 않는다. 관측한 실물 수만큼 개별 좌표를 받는다.
3. [검증기](../../gemini/schema.py)가 품목, 좌표, 치수를 확인한다. 같은 견적의 사진을 연결해 물건 ID와 사진별 관측을 보존한다. 한 실물의 치수나 수량은 한 번만 사용한다. 같은 품목이 다른 위치에 여러 개 있으면 각각 계산한다.
4. 백엔드는 결과를 저장하고 완료 이벤트를 보낸다. 앱은 견적 ID, 사진 수와 ID, 완료 상태를 다시 조회해 확인한다. 선택적 SSE `progress` 이벤트와 상태 조회의 `progress` 필드는 `{"completed":3,"total":10}` 형식이다. 이 이벤트가 없는 기존 서버에서는 건수를 추측하지 않고 분석 중으로 표시한다.
5. 이사찜 앱은 선택한 박스의 내경으로 포장하고 외경과 별도 운반 치수로 차량을 배치한다. 박스 변경은 기존 관측을 다시 사용한다. 크기를 확인하지 못한 물건이나 미배치가 있으면 저장을 보류한다. 잔짐 분량의 입력이 없는 경우 박스 필요량은 미산정이다.

### 사진별 장애 전환

전용 Compose에서 시도 순서는 Hydrogen → Flash-Lite → 선택한 별도 비전 모델이다. 성공 응답을 받은 사진에는 추가 호출이 없다. 각 단계는 한 번만 시도하며, 실패한 사진만 다음 단계로 넘긴다. 같은 사진을 다시 전송할 때도 처리 비용이 생길 수 있다.

| 결과 | 처리 |
|---|---|
| 모델 경로 없음(404), 408, 429, 500, 502, 503, 504, 연결 단절·시간 초과, 일시적 DNS 장애, 잘린 답변, 스키마 위반 | 남은 시간이 있으면 다음 설정된 모델을 시도 |
| 사진 오류, 인증·권한 오류, TLS 검증 실패, 리디렉션, 안전 차단 등 제공자가 답변을 거부한 경우 | 중단하고 해당 사진 분석을 실패 처리 |
| 유효한 빈 배열, 유효한 물체와 일부 미측정 치수 | 그대로 수용하고 중단 |
| 이름·위치·치수가 같고 신뢰도만 다른 물체 | 높은 신뢰도로 한 개만 남김 |
| 모든 후보 실패 | 빈 방으로 대체하지 않고 견적 전체에 오류 콜백 |

사진 한 장의 첫 모델 시도 직전부터 90초 동안만 새 시도를 시작한다. 남은 시간을 남은 후보 수로 나눠 각 소켓 타임아웃으로 쓴다. 각 소켓 작업에 적용하므로 전체 처리 시간이 정확히 90초로 제한되지는 않는다. 사진 수와 동시 처리 수에 따라 견적 전체가 5분을 넘길 수 있다.

세 번째 모델은 서버 운영자가 지정한 별도 HTTPS 호스트의 `POST /v1/chat/completions`을 호출한다. 이미지 데이터 URL과 B 질문, JSON 스키마를 보내며 완료된 단일 메시지의 텍스트만 기존 검증기에 넣는다. 이 계약을 지원하는 모델과 별도 Bearer 키가 필요하다. 운영 모델이나 벤더를 확정하지 않았다. 제공자별 실제 호환성과 요금은 배포 전에 확인한다. 다른 제공자의 호출을 허용할 수 없는 환경에서는 비활성 상태를 유지한다.

## 1. 키 없이 로컬에서 확인하기

저장소 루트에서 Python 3.11용 별도 가상환경을 사용한다. 기존 개발 환경에서는 설치 단계 없이 `.venv/bin/python`으로 응답 재생도 가능하다.

```sh
python3.11 -m venv .venv-gemini
.venv-gemini/bin/python -m pip install -r requirements-gemini.txt
.venv-gemini/bin/python -m scripts.gemini.check_gemini --replay tests/gemini/fixtures/gemini-room.json
```

`--replay`는 파일의 `size`(원본 폭, 높이)와 `response`(generateContent 응답)로 콜백 JSON을 만든다. 네트워크와 키가 필요 없다. 예시는 [Apple ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes) 공개 거실 사진 A10의 Flash-Lite 응답에서 결과 텍스트와 완료 상태만 남겼다. 물체 11개는 한 번의 모델 출력이며 정답 수량이 아니다.

여러 장의 앱 응답은 아래처럼 재생한다. `photos/01.png`와 `rooms/01.json`부터 순서대로 짝지어 읽는다. 각 JSON은 한 장의 `{"objects":[...]}` 응답이다. 앱에서 완료 후 복사한 JSON을 완료 응답으로 감싸므로 API의 실제 완료 상태는 확인할 수 없다. `--repeat-first`는 첫 사진을 맨 뒤에 복사해 사진별 관측과 실물 ID를 검증한다. 출력은 로컬 콜백 파일이다.

```sh
.venv/bin/python -m scripts.gemini.replay_gemini_rooms --input rooms --images photos --output callback.json --repeat-first
```

## 2. 허가된 사진 한 장으로 확인하기

[AI Studio에서 키가 속한 프로젝트의 등급](https://aistudio.google.com/api-keys)과 [해당 모델 요금](https://aistudio.google.com/docs/pricing)을 먼저 확인한다. 앱 설정은 Google 계정의 과금 여부를 확인하거나 무료 등급을 강제할 수 없다. 다른 모델이 설정되어 있으면 실험 명령에도 위의 장애 전환 규칙이 적용된다.

서버 환경에 `GEMINI_API_KEY`를 주입한다. 키를 인자나 소스 코드로 전달하지 않는다. 아래 명령은 명시한 사진 한 장을 전송하고 콜백 JSON을 표준 출력에 표시한다. 백엔드에 요청을 보내거나 응답을 파일로 저장하지 않는다.

```sh
PIPELINE_MODE=gemini GEMINI_ALLOW_REQUESTS=true GEMINI_MODEL=gemini-4-hydrogen \
  .venv-gemini/bin/python -m scripts.gemini.check_gemini --live /path/to/approved-photo.jpg
```

## 3. 서버 환경

| 설정 | 동작 |
|---|---|
| `PIPELINE_MODE=gemini` | 로컬 GPU 모델 없이 실행 |
| `GEMINI_API_KEY` | Google 요청의 `x-goog-api-key`에만 사용 |
| `GEMINI_ALLOW_REQUESTS=true` | 실호출 명시적 허용. 기본은 꺼짐 |
| `GEMINI_MODEL` | Gemini 모드 기본값과 MVP 고정값은 `gemini-4-hydrogen`이다. 개별 실험에서만 직접 실행 시 모델을 지정할 수 있다 |
| `GEMINI_FALLBACK_MODEL` | 전용 Compose 기본값은 `gemini-3.1-flash-lite`다. 빈 문자열로 끌 수 있다. 직접 실행 시 기본값은 꺼짐이다 |
| `VISION_FALLBACK_ALLOW_REQUESTS` | 별도 제공자 전송 허용 여부. 기본값은 false다. 두 번째 모델이 설정돼야 한다 |
| `VISION_FALLBACK_HOST`, `VISION_FALLBACK_MODEL` | 별도 제공자 호스트 이름과 모델 ID다. 호스트에는 프로토콜·포트·경로를 넣지 않는다 |
| `VISION_FALLBACK_API_KEY` | 별도 제공자 전용 키다. Google 키나 내부 토큰과 같으면 거부한다 |
| `GEMINI_CONCURRENCY` | 프로세스마다 1~8개, 기본 2개 동시 처리 |
| `AUTH_TOKEN` | 백엔드와 공유하는 별도 32~256자 토큰. 요청과 콜백의 `X-Internal-Token`에 사용 |
| `GEMINI_IMAGE_HOSTS` | 신뢰하는 사진 서버 호스트 이름을 쉼표로 구분한다. HTTPS 기본 포트만 허용하며 로컬 경로와 리디렉션은 거부한다 |
| `CALLBACK_URL_TEMPLATE` | Gemini 모드에서 필수. AI 서버가 접근 가능한 백엔드의 `https://<백엔드 호스트>/api/v1/estimates/{estimateId}/callback` 형식이다. HTTP는 루프백만 허용한다 |

### MVP 실행

전용 Compose는 호스트의 `127.0.0.1:8000`에만 포트를 연다. 서버의 보안 설정에서 위 환경변수를 주입한다. 저장소에 키를 두지 않는다. `GEMINI_ALLOW_REQUESTS`가 기본값인 `false`이면 서버 시작을 거부한다. 설정 검사는 컨테이너를 실행하지 않으며, 실제 빌드는 의존성을 다운로드한다.

```sh
docker compose --env-file /dev/null -f compose.hydrogen.yaml config --quiet
```

실호출을 허용한 환경에서만 다음 명령으로 시작한다.

```sh
docker compose --env-file /dev/null -f compose.hydrogen.yaml up -d --build
```

백엔드의 `AI_USE_SERVER=true`와 `AI_BASE_URL`을 함께 지정한다. 같은 호스트에서 직접 실행하는 백엔드는 `http://127.0.0.1:8000`을 사용할 수 있다. 백엔드가 별도 컨테이너나 다른 서버에 있으면 신뢰할 수 있는 HTTPS 프록시를 통해 접근한다. 컨테이너 내부의 루프백 주소는 자기 자신을 가리킨다. 콜백도 이 점을 고려해 설정한다. 백엔드의 `GEMINI_MODEL`은 대화 요약용이다.

릴리스 전에는 실제 사진 URL의 읽기 권한, 양쪽의 내부 토큰 일치, 백엔드의 결과 저장까지 확인한다. `/health`의 `device=gemini`는 로컬 초기화만 확인한다. Google 모델 접근 권한과 잔여 할당량은 확인하지 않는다.

### 직접 실행과 개별 실험

```sh
.venv-gemini/bin/python -m uvicorn api:app --host 127.0.0.1 --port 8000
docker build --target gemini -t boxer-gemini .
docker run --rm -p 127.0.0.1:8000:8000 \
  -e GEMINI_API_KEY -e GEMINI_ALLOW_REQUESTS -e GEMINI_MODEL -e AUTH_TOKEN \
  -e GEMINI_IMAGE_HOSTS -e CALLBACK_URL_TEMPLATE boxer-gemini
```

서버 시작과 상태 조회에는 Gemini를 호출하지 않는다. Gemini 전용 이미지는 PyTorch와 모델 체크포인트가 필요 없다. Docker 빌드 대상을 생략하면 종전처럼 Boxer 이미지가 만들어진다.

## 4. 처리 및 실패 기준

- 전용 이미지는 JPEG, PNG, WebP, GIF, AVIF, HEIC·HEIF를 지원한다. 서버는 최대 20MiB, 2,500만 픽셀까지 받는다. 여러 프레임이 있으면 첫 장을 쓴다. HEIC·HEIF에는 전용 설치에 포함된 `pillow-heif`가 필요하다. 방향을 바로잡고 긴 변을 최대 1,536픽셀로 조절한 JPEG만 전송한다. 원본 URL, EXIF, 견적 ID를 보내지 않는다.
- 같은 견적의 중복 프레임은 한 번 분석한다. 서로 다른 위치의 동일 품목은 개별 객체로 보존한다. 기존 사진 간 연결 로직이 실물 ID를 지정한다.
- Gemini의 0~1,000 좌표를 보정된 원본 픽셀 좌표로 환산하고 cm를 mm로 변환한다. `MEASURED`는 기존 콜백에서 세 변이 있다는 뜻이다. 사진 기반 값은 추정치다. 한 축이라도 없거나 품목별 허용 범위를 크게 벗어나면 `UNMEASURED`로 보낸다.
- 고정된 [지원 품목](../../common/lvisplus_classes.csv)만 처리한다. 의류 전용 분량 모델은 이 모드에서 실행되지 않는다. TV는 두 번 세지 않도록 `television_set` 하나만 쓴다. 저장된 응답의 `tv`도 같은 이름으로 읽는다.
- 사진에서 건물에 고정된 설비와 이동식 가구·가전을 구별하도록 요청한다. 선반과 히터는 설치 형태를 보고 판단한다. 모델이 세면대 등 고정 설비를 반환해도 관측은 유지하며, 견적 서버에서 해당 품목의 초기 수량을 0으로 둔다. 실제로 옮길 때는 앱에서 수량을 늘릴 수 있다.
- `429`는 사용량 제한을, `503`은 일시적인 서비스 상태를 확인한다. [Google 문제 해결 가이드](https://aistudio.google.com/docs/troubleshooting)를 참고한다.

### 사용량과 비용

이전 실험은 10장을 하나의 질문에 넣었다. 서버는 중복 프레임을 제외한 사진마다 첫 요청을 한 번 보낸다. 장애가 나거나 응답을 쓸 수 없으면 사용 가능한 모델 수에 따라 사진당 최대 세 번까지 요청한다. 질문과 응답 스키마가 반복되고, 사진별로 위치 좌표도 출력한다. 10장 일괄 실험의 비용과 응답 시간을 이 서버의 견적당 수치로 쓸 수 없다.

서버 INFO 로그와 단일 사진 실호출의 표준 오류에서 `gemini_usage`를 확인한다. 응답에 포함된 입력, 생성, 추론, 캐시, 총 토큰을 기록한다. `None`은 미제공을 뜻한다. 캐시 토큰은 입력에 포함될 수 있고, 합계 토큰을 항목별 수치에 다시 더하지 않는다. 호출 오류나 응답 잘림 때문에 로그만으로 청구액을 확정할 수 없다. 콜백 본문에는 사용량을 넣지 않는다.

증빙용 테스트는 외부 모델 요청을 가로채 저장 응답을 주입한다. 원본 10장과 사본 1장에 대해 모델 요청 10회, 이미지 결과 11개, 로컬 HTTP 콜백 1회를 검사한다. 모델 정확도와 실제 백엔드 저장은 별도 검증 대상이다.

```sh
PIPELINE_MODE=gemini .venv/bin/python -m pytest tests/gemini tests/api/test_callback.py
```

## 5. 공개 사진 연동 확인 기록

2026년 12월 21일 무료 등급 프로젝트에서 공개 사진 A10 한 장을 사용했다. `gemini-3.1-flash-lite` 단일 분석은 7.82초에 물건 11개를 반환했다. 같은 사진을 두 장으로 제출한 별도 요청은 로컬 FastAPI 호출부터 로컬 HTTP 콜백까지 3.24초가 걸렸다. 두 번째 실행에서는 각 사진에 물건 9개가 표시됐고 실물 ID는 총 9개였다.

사진 다운로드 단계에는 로컬 사본을 주입했다. Google 추론은 실제 API로 실행했다. 운영 사진 저장소와 운영 백엔드는 호출하지 않았다. 응답 개수 차이 때문에 이 결과로 정확도나 처리 시간 목표 달성을 판단할 수 없다.

Hydrogen은 시간 초과와 수요 증가에 따른 HTTP 503으로 결과를 얻지 못했고, 3.8 Flash는 시간 초과였다. 이 결과는 해당 시점의 호출 기록이다.
