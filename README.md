# Isajjim-AI

이사찜의 가구 분석 서버다. 방 사진을 받아 가구·가전의 종류, 위치, 치수를 추정하고 백엔드에 콜백으로 돌려준다.

FastAPI 서버 하나가 세 가지 실행 모드를 제공한다. 요청과 콜백 형식은 모드와 관계없이 같다.

| `PIPELINE_MODE` | 분석 방법 | 실행 환경 | 용도 |
|---|---|---|---|
| `gemini` | Gemini API에 사진을 보내 품목과 치수를 추정 | CPU, 메모리 2GB | **초기 MVP** |
| `boxer` (코드 기본값) | OWLv2 → Depth Pro → BoxerNet을 직접 실행 | GPU 서버 | 자체 모델 추론 |
| `fake` | 사진은 실제로 내려받고 고정된 결과를 반환 | CPU | 서비스 간 E2E 테스트 |

`gemini` 모드는 고객 사진을 Google로 전송한다. 사진 이용이 허용된 환경에서만 켠다. 치수는 모두 사진에서 얻은 추정치다.

## 구조

```mermaid
flowchart LR
    BE[Isajjim-Backend] -->|POST /analyze-furniture| API[FastAPI]
    API -->|즉시 응답: processing| BE
    API --> DL[사진 다운로드<br/>사본 확인]
    ST[(사진 저장소)] --> DL
    DL --> POOL{파이프라인 풀}
    POOL -->|gemini| G[Gemini API<br/>응답 검증]
    POOL -->|boxer| B[OWLv2 → Depth Pro<br/>→ BoxerNet]
    G --> LINK[사진 간 같은 물건 연결]
    B --> LINK
    LINK -->|결과 콜백| BE
```

1. 요청을 받으면 바로 `processing`으로 응답하고 백그라운드에서 분석한다.
2. 사진을 내려받는다. 연결이 끊기거나 저장소가 일시적인 오류를 내면 그 사진만 최대 2번 다시 받는다. 같은 견적에 같은 사진이 또 있으면 앞선 분석 결과를 재사용한다.
3. 풀에서 빈 파이프라인을 배정받아 사진을 한 장씩 분석한다. 파이프라인이 N개면 최대 N장을 동시에 분석하고, 내려받은 사진은 최대 2N장까지 메모리에 둔다.
4. 여러 사진에 나온 같은 물건을 하나의 `object_id`로 묶는다.
5. 견적마다 콜백을 한 번 보낸다. 전송에 실패하면 기본 1회 재시도한다.

작업은 메모리에만 있다. 분석 중에 서버가 재시작되면 그 견적의 콜백은 전송되지 않는다.

### Gemini 모드

사진의 긴 변을 1,536픽셀 이하로 줄인 JPEG만 전송한다. 원본 URL, EXIF, 견적 ID는 보내지 않는다. 응답은 [스키마 검증](gemini/schema.py)을 통과해야 결과로 쓴다.

[전용 Compose](compose.hydrogen.yaml)는 `gemini-4-hydrogen`을 먼저 호출한다. 시간 초과, 429, 5xx 같은 장애가 나거나 응답이 잘리거나 형식에 맞지 않으면 그 사진만 `gemini-3.1-flash-lite`로 다시 시도한다. 다른 제공자의 세 번째 모델도 설정할 수 있으며 기본은 꺼져 있다. 자세한 조건은 [Gemini 안내](docs/gemini/guide.md)에 있다.

### Boxer 모드

| 단계 | 모델 | 결과 |
|---|---|---|
| 탐지 | OWLv2 | 품목, 2D 박스 |
| 깊이 | Depth Pro | 미터 단위 깊이, 초점 거리 |
| 3D 변환 | BoxerNet | 가로·깊이·높이 |

세 모델이 모두 준비된 장치에만 작업을 배정한다. 품목별 허용 범위를 벗어난 치수는 [보정](common/dimension_bounds.py)한다.

## 빠르게 확인하기

Python 3.11을 사용한다. 아래 명령은 API 키와 네트워크 호출 없이 저장된 Gemini 응답을 콜백 JSON으로 바꾼다.

```sh
git clone https://github.com/FitTruck/Isajjim-AI.git
cd Isajjim-AI
python3.11 -m venv .venv-gemini
.venv-gemini/bin/python -m pip install -r requirements-gemini.txt
.venv-gemini/bin/python -m scripts.gemini.check_gemini --replay tests/gemini/fixtures/gemini-room.json
```

## Gemini 서버 실행

환경 파일을 저장소 밖에 만들고 소유자만 읽을 수 있게 한다. 예: `/etc/isajjim/ai.env`

```dotenv
GEMINI_API_KEY=<Google API 키>
AUTH_TOKEN=<백엔드와 같은 32~256자 토큰>
GEMINI_ALLOW_REQUESTS=true
GEMINI_IMAGE_HOSTS=<사진 서버 호스트>
CALLBACK_URL_TEMPLATE=https://<백엔드 호스트>/api/v1/estimates/{estimateId}/callback
GEMINI_CONCURRENCY=1
```

```sh
sudo docker compose --env-file /etc/isajjim/ai.env -f compose.hydrogen.yaml up -d --build
curl http://127.0.0.1:8000/health
```

`{"status":"healthy","device":"gemini"}`가 나오면 서버가 준비된 것이다. API 키의 유효성과 Gemini 접속은 확인하지 않는다.

- 필수 설정이 없거나 형식이 틀리면 서버가 시작되지 않는다.
- 포트는 서버 내부의 `127.0.0.1:8000`에만 열린다. 백엔드가 다른 서버에 있으면 앞에 HTTPS 프록시를 둔다.
- 백엔드에는 `AI_USE_SERVER=true`, `AI_BASE_URL`, 같은 `AUTH_TOKEN`을 설정한다.
- Compose에는 재시작 정책과 메모리 제한이 없다. 상시 운영할 때는 추가한다.

### 메모리

**2GB 서버에서는 `GEMINI_CONCURRENCY=1`로 실행한다.** 약 2,500만 화소 사진으로 측정한 프로세스 최대 메모리다. Gemini 응답은 저장된 값으로 대체했다.

| 환경 | 동시 처리 | 사진 | 최대 메모리 |
|---|---:|---:|---:|
| EC2 `t4g.small` (ARM64) | 1 | 6장 | 0.91GB |
| Mac | 1 | 10장 | 1.03GB |
| Mac | 2 (기본값) | 10장 | 1.87GB |

## Boxer 서버 실행

모델 가중치만 약 2.9GB를 차지하고 추론할 때 더 늘어난다. 2GB 서버에서는 실행할 수 없다.

```sh
pip install -r requirements.txt
git clone https://github.com/facebookresearch/boxer.git third_party/boxer
(cd third_party/boxer && bash scripts/download_ckpts.sh)

export BOXER_CHECKPOINT="$(ls "$PWD"/third_party/boxer/ckpts/boxernet_*.ckpt | head -n 1)"
export AUTH_TOKEN=<백엔드와 같은 토큰>
export CALLBACK_URL_TEMPLATE='https://<백엔드 호스트>/api/v1/estimates/{estimateId}/callback'
uvicorn api:app --host 127.0.0.1 --port 8000 --workers 1
```

OWLv2와 Depth Pro는 처음 실행할 때 Hugging Face에서 내려받는다. 장치는 모든 CUDA GPU, MPS, CPU 순으로 자동 선택한다. 워커는 1개로 두고 GPU 수만큼 병렬 처리한다.

Boxer 모드는 들어오는 요청의 토큰을 검사하지 않는다. 외부에 직접 공개하지 않는다.

## API

### `POST /analyze-furniture`

`gemini` 모드에서는 `X-Internal-Token` 헤더에 `AUTH_TOKEN`을 넣어야 한다. 사진은 한 번에 1~20장이며 ID는 서로 다른 양수여야 한다.

```json
{
  "estimate_id": 123,
  "image_urls": [
    {"id": 101, "url": "https://photos.example.com/1.jpg"},
    {"id": 102, "url": "https://photos.example.com/2.jpg"}
  ]
}
```

접수되면 바로 응답한다.

```json
{"success": true, "estimate_id": 123, "status": "processing"}
```

| 상태 코드 | 의미 |
|---|---|
| 401 | 토큰이 없거나 다름 (`gemini`) |
| 422 | 요청 형식 오류, 또는 허용하지 않은 사진 주소 (`gemini`) |

### 결과 콜백

`CALLBACK_URL_TEMPLATE`에 견적 ID를 넣은 주소로 보낸다. `X-Internal-Token` 헤더에 `AUTH_TOKEN`이 실린다.

```json
{
  "results": [
    {
      "image_id": 101,
      "objects": [
        {
          "label": "sofa",
          "object_id": "101:0",
          "match_method": "ORIGINAL",
          "confidence": 0.88,
          "bbox_xyxy": [140.5, 180.0, 940.5, 540.0],
          "center_x": 540.5,
          "center_y": 360.0,
          "measurement_status": "MEASURED",
          "width": 1850.0,
          "depth": 920.0,
          "height": 870.0
        }
      ]
    },
    {
      "image_id": 102,
      "objects": [
        {
          "label": "sofa",
          "object_id": "101:0",
          "match_method": "OVERLAP",
          "confidence": 0.83,
          "bbox_xyxy": [64.0, 107.0, 824.0, 487.0],
          "center_x": 444.0,
          "center_y": 297.0,
          "measurement_status": "UNMEASURED"
        }
      ]
    }
  ]
}
```

- 치수는 **mm**, 좌표는 원본 사진의 **픽셀**이다.
- `object_id`가 같으면 실물 하나다. 위 예시는 두 사진에 찍힌 소파 한 개다. 수량과 치수를 두 번 더하지 않는다.
- `match_method`는 최초 관측 `ORIGINAL`, 같은 사진의 사본 `DUPLICATE`, 다른 각도에서 찍힌 같은 물건 `OVERLAP`이다.
- `UNMEASURED`에는 치수 필드가 없다. 0으로 취급하지 않는다.
- `ESTIMATED`는 의류 실험 기능을 켠 Boxer 모드에서만 나온다. 치수 대신 포장 박스 수를 담은 `clothing`이 들어 있다.
- 물건이 없는 정상 사진은 `objects`가 빈 배열이다.

분석에 실패하면 결과 대신 `error`만 보낸다. 사진 한 장이라도 실패하면 부분 결과를 보내지 않는다.

| `error` | 상황 |
|---|---|
| `AI pipeline is not ready` | 준비된 파이프라인이 없음 |
| `Some images failed to process` | 일부 사진 실패 |
| `All images failed to process` | 모든 사진 실패 |
| `Furniture analysis failed` | 서버 내부 오류 |

[사진 연결 기준](docs/photo-items.md)에 물건을 묶는 조건과 한계가 있다.

### 상태 확인

- `GET /health`: 서버 생존 여부와 장치 종류. 준비된 파이프라인이 없으면 `device`가 `unavailable`이다.
- `GET /gpu-status`: 파이프라인별 상태. `pipelines_initialized`가 1 이상이면 분석할 수 있다. Gemini 모드에서도 같은 경로를 쓴다.

## 환경변수

### 공통

| 변수 | 기본값 | 설명 |
|---|---|---|
| `PIPELINE_MODE` | `boxer` | `gemini`, `boxer`, `fake` |
| `AUTH_TOKEN` | 없음 | 백엔드와 공유하는 토큰. `gemini`에서는 32~256자가 필수 |
| `CALLBACK_URL_TEMPLATE` | `gemini`는 없음(필수), 나머지는 운영 백엔드 주소 | `{estimateId}`를 포함한 콜백 주소 |
| `CALLBACK_TIMEOUT_SECONDS` | `30` | 콜백 제한 시간(초) |
| `CALLBACK_RETRY_COUNT` | `1` | 콜백 재시도 횟수 |
| `LOG_LEVEL` | `INFO` | 로그 수준 |

### Gemini

| 변수 | 기본값 | 설명 |
|---|---|---|
| `GEMINI_API_KEY` | 없음(필수) | Google API 키. `AUTH_TOKEN`과 달라야 함 |
| `GEMINI_ALLOW_REQUESTS` | `false` | `true`여야 서버가 시작됨 |
| `GEMINI_IMAGE_HOSTS` | 없음(필수) | 허용할 사진 서버 호스트. 쉼표로 구분, HTTPS만 허용 |
| `GEMINI_MODEL` | `gemini-4-hydrogen` | 첫 번째 모델. 전용 Compose에서는 고정 |
| `GEMINI_FALLBACK_MODEL` | 꺼짐. 전용 Compose는 `gemini-3.1-flash-lite` | 장애가 나거나 응답을 쓸 수 없을 때 사용할 모델 |
| `GEMINI_CONCURRENCY` | `2` | 동시 분석 수(1~8) |

세 번째 모델용 `VISION_FALLBACK_*`은 [Gemini 안내](docs/gemini/guide.md#3-서버-환경)를 참고한다.

### Boxer

| 변수 | 기본값 | 설명 |
|---|---|---|
| `BOXER_CHECKPOINT` | 없음(필수) | BoxerNet 체크포인트 경로. Docker는 `ckpts/`에서 자동으로 찾음 |
| `BOXER_REPO_PATH` | `./third_party/boxer` | 내려받은 Boxer 저장소 경로 |
| `DEVICES` | 자동 | 예: `cuda:0,cuda:1` |
| `OWLV2_MODEL` | `google/owlv2-base-patch16-ensemble` | 탐지 모델 |
| `OWLV2_CONFIDENCE` | `0.25` | 탐지 신뢰도 기준 |
| `DEPTH_PRO_MODEL` | `apple/DepthPro-hf` | 깊이 모델 |
| `BOXER_AUTOCAST` | `auto` | 추론 정밀도: `bf16`, `fp16`, `fp32` |
| `SANITIZE_DIMENSIONS` | `true` | 품목별 치수 보정 |
| `CLOTHING_MODEL_PATH` | 꺼짐 | [실험용 의류 분량 모델](docs/boxer/clothing.md) 경로 |

## 디렉터리

`boxer/`와 `gemini/`는 서로 가져다 쓰지 않는다. `common/`은 둘 중 어느 쪽에도 의존하지 않는다.

```text
Isajjim-AI/
├── api/                       # FastAPI 앱, 실행 모드 선택, 분석 흐름, 콜백
├── boxer/                     # 로컬 모델: OWLv2, Depth Pro, BoxerNet, 의류 분량(실험용)
├── gemini/                    # Gemini 호출과 응답 검증
├── common/                    # 두 모드가 함께 쓰는 코드
│   ├── base.py                # 공통 인터페이스와 결과 형식
│   ├── config.py              # 실행 모드, 장치, 허용할 사진 서버
│   ├── gpu_pool_manager.py    # 파이프라인 풀
│   ├── image_fetch.py         # 사진 다운로드와 디코딩
│   ├── frame_copies.py        # 같은 사진 찾기
│   ├── observations.py        # 사진 간 같은 물건 연결
│   ├── distinct_cargo.py      # 한 사진 안의 중복 제거
│   ├── dimension_bounds.py    # 품목별 치수 범위
│   ├── fake_pipeline.py       # E2E용 고정 결과
│   └── lvisplus_classes.csv   # 지원 품목
├── third_party/boxer/         # Meta 원본과 가중치(직접 내려받음, git 제외)
├── scripts/{boxer,gemini}/    # 정확도 평가와 응답 재생
├── tests/{boxer,gemini,common,api}/
├── docs/
│   ├── photo-items.md         # 공통
│   ├── gemini/
│   └── boxer/
├── compose.hydrogen.yaml      # Gemini 서버 실행 설정
└── Dockerfile                 # gemini, boxer 두 빌드 대상
```

## 테스트

```sh
pip install -r requirements.txt
pytest
```

모델 가중치와 API 키가 필요 없다. 실제 Boxer 추론은 가중치를 받은 환경에서 `python tests/boxer/e2e_pipeline.py <사진>`으로 확인한다.

`main` 대상 PR에서는 백엔드·프론트엔드와 함께 띄우는 [통합 E2E](https://github.com/FitTruck/isajjim-e2e)가 `fake` 모드로 실행된다. 문서만 바꾼 PR은 제외한다.

## 배포

Dockerfile에는 두 빌드 대상이 있다. 대상을 지정하지 않으면 `boxer`가 만들어진다.

| 대상 | 내용 | 배포 방법 |
|---|---|---|
| `gemini` | PyTorch와 가중치가 없는 이미지 | 전용 Compose로 직접 실행 |
| `boxer` | CUDA용 PyTorch 포함. 가중치는 실행할 때 마운트 | `main`에 푸시하면 [워크플로](.github/workflows/build-image.yml)가 GCP GPU VM에 배포 |

`main` 자동 배포는 Gemini 서버를 갱신하지 않는다.

## 문서

| 구분 | 문서 | 내용 |
|---|---|---|
| 공통 | [여러 사진에서 같은 물건 찾기](docs/photo-items.md) | 사본과 물건 연결 기준, 한계 |
| Gemini | [Gemini 사진 분석](docs/gemini/guide.md) | 장애 전환, 설정, 실패 기준, 사용량 확인 |
| Boxer | [기술 설계](docs/boxer/tdd.md) | 파이프라인, GPU 풀, API 구현 |
| Boxer | [최적화 기록](docs/boxer/opt.md) | 적용한 최적화와 기각한 가설 |
| Boxer | [정확도 로드맵](docs/boxer/accuracy-roadmap-2026-06.md) | 2026년 6월 개선 제안 |
| Boxer | [검출기 비교와 3D 기하](docs/boxer/owlv2-vs-sam3-and-geometry.md) | OWLv2와 SAM3 비교 실험 |
| Boxer | [의류 포장량 추정](docs/boxer/clothing.md) | 실험 기능 설정과 검증 |
| Boxer | [의류 포장량과 여분 검증](docs/boxer/packing-upper.md) | 합성 데이터 실험 |
