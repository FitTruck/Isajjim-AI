# Boxer 모드 기술 설계 문서 (TDD)

> 본 문서는 `Isajjim-AI` 저장소의 Boxer 모드 실제 코드 (`boxer/`, `common/`, `api/`, `tests/`)를 기반으로
> 작성된 기술 설계 문서다. 모든 파일/심볼 참조는 `path:line` 형식으로 표기되어
> 코드와 직접 대응시킬 수 있다.

---

## 1. 개요

Boxer 모드는 가구 이미지에서 **3D 회전 경계 박스(OBB)** 와 **절대 치수·부피**를
산출한다. Gemini 모드는 [별도 문서](../gemini/guide.md)에서 다룬다.

- **차별점**: SAM-3D + Gaussian Splat 기반의 이전 AI 서버와 달리,
  Meta `BoxerNet`이 직접 metric 단위의 3D OBB를 출력한다.
  → PLY 파일 생성·GCS 업로드·`ply_url` 응답 필드 모두 제거됨.
- **입력**: Firebase Storage URL (다중 이미지).
- **출력**은 물건 ID, 위치, 신뢰도, 측정 상태와 유효한 치수 또는 의류 포장량을 담은 [사진별 관측](../photo-items.md) 목록이다.
- **호출 모델**: 비동기 callback(`/analyze-furniture`) 하나. 백엔드가 쓰는 유일한 분석 엔드포인트다.

---

## 2. 시스템 아키텍처

```
POST /analyze-furniture → FastAPI BackgroundTasks → 즉시 processing 응답
                                  │
                         analyze_images (견적별)
                                  │
                  사진마다 다운로드 및 RGB 디코딩
                                  │
                  대기열에서 준비된 장치 1개 배정
                                  │
           FurniturePipeline 또는 FakePipeline 실행 → 장치 반환
                                  │
                 입력 순서로 결과 수집 → 백엔드 콜백
```

| 레이어 | 디렉토리 | 책임 |
|--------|----------|------|
| HTTP 및 작업 관리 | `api/` | 요청 검증, 다운로드와 추론 조율, 콜백 |
| 자원 관리 | `common/gpu_pool_manager.py` | 장치별 파이프라인, 가용 장치 대기열, 동시 처리 제한 |
| 추론 | `boxer/` | 가구 검출, 깊이와 치수 추정 |
| 공통 | `common/` | 이미지 변환, 결과 형식, 치수 범위, 사진 간 연결 |

---

## 3. 추론 파이프라인

### 3.1 파이프라인 오케스트레이션 (`boxer/pipeline.py`)

핵심 데이터 클래스:

```python
# common/base.py
@dataclass
class DetectedObject:
    image_id: Optional[int]
    label: str           # OWLv2 LVIS class name (lowercase, spaces)
    confidence: float
    bbox_xyxy: List[float]
    center_xy: Tuple[float, float]
    width_mm: float = 0.0
    depth_mm: float = 0.0
    height_mm: float = 0.0
    volume_m3: float = 0.0
    object_id: Optional[str] = None
    match_method: str = "ORIGINAL"
    clothing: Optional[dict] = None
    clothing_crop_score: float = 0.0  # 침구와 겹친 옷의 내부 확인 점수
```

`FurniturePipeline.__init__()`는 디바이스 문자열을 받아 `Owlv2Detector`,
`DepthEstimator`, `BoxerLifter`를 모두 동일 디바이스에 로드한다.

두 모드는 `ImagePipeline`에서 결과 자료형과 JSON 변환, 스레드 실행을 공유한다.

- 서버는 `api/services/analysis.py`에서 사진을 미리 받고, 장치 배정 후 `process_pil_async`를 호출한다.
- `process_single_image(url, image_id)`는 단일 URL을 직접 처리하는 독립 실행용 진입점이다.
- `process_pil(image, …)`은 이미 디코딩된 이미지 한 장을 동기 처리한다. 연구 스크립트에서도 직접 호출할 수 있다.

흐름:

1. `Owlv2Detector.detect()` → 큐레이션된 LVIS+ 클래스로 chunked OWLv2 추론,
   chunk 간 class-agnostic NMS 병합.
   의류 기능을 켜면 [침구와 겹친 옷더미](clothing.md#침구와-겹친-옷더미)의 확대 영상에서 탐지와 포장량 계산이 특징을 공유한다. 확인 점수는 콜백에 포함하지 않는다.
2. `DepthEstimator.estimate()` → metric depth + (Depth Pro인 경우) `focal_length_px`.
3. `BoxerLifter.lift()` → `BoxerObb` 리스트 (각 OBB는 `input_index`로 원본
   detection을 가리킴).
4. `obb_by_idx = {obb.input_index: obb for obb in obbs}` → detection index 기반
   1:1 매칭. 동명 라벨이 여러 개여도 안정적.

### 3.2 Stage 1 — `ImageFetcher` (`common/image_fetch.py`)

- 한 견적 안에서 `aiohttp.ClientSession`을 공유한다. URL별 제한 시간은 30초이며 쿠키는 공유하지 않는다.
- 연결 끊김, 시간 초과, HTTP 408·429·500·502·503·504는 그 사진만 1초, 2초 뒤 다시 받는다(최대 3회). 404 같은 다른 응답, 인증서 오류, 깨진 파일은 다시 받지 않는다.
- 이미지 디코딩 및 로컬 파일 읽기는 작업 스레드에서 실행한다.
- 로컬 경로 지원: `file://` prefix 또는 `/`로 시작하는 절대 경로.
- 실패 시 `None` 반환 (호출자가 `PipelineResult.error`로 변환).

### 3.3 Stage 2 — `Owlv2Detector` (`boxer/owlv2_detection.py`)

OWLv2 (`google/owlv2-base-patch16-ensemble`) 기반 텍스트-프롬프트 open-vocabulary 탐지기.
boxer 원본의 OWLv2 사용 노선을 따르되, 가구/실내 물품에 특화된 LVIS+ 서브셋을
프롬프트로 사용한다.

**클래스 어휘** (`common/lvisplus_classes.csv`):
- LVIS+에서 큐레이션된 93개 클래스 (sofa, chair, refrigerator, vase, …).
- CSV는 OWLv2가 직접 프롬프트로 쓰는 어휘이자, 동시에 응답 필터 역할 (CSV에 없는
  카테고리는 검출되지 않음 → `filter_excluded` 같은 별도 단계 불필요).

**프롬프트 생성**:
```python
self.display_labels = [c.replace("_", " ") for c in self.classes]
self.prompts = [f"a photo of a {lbl}" for lbl in self.display_labels]
```

**추론** (`detect()`):
1. 프롬프트 93개를 `OWLV2_CHUNK_SIZE`(기본 256) 단위로 chunk.
2. 각 chunk에 대해 `Owlv2Processor` 전처리 + 모델 forward + `post_process_grounded_object_detection`.
3. 모든 chunk 결과를 합친 뒤 class-agnostic NMS (`IoU=0.5`)로 중복 제거.
4. `confidence` 임계값 `OWLV2_CONFIDENCE` (기본 0.25).

반환 dict 키 (`owlv2_detection.py`의 `empty_detections` / `merge_chunks_nms`):
- `boxes` (N,4) xyxy float32
- `scores` (N,) float32
- `labels` (list[str]) 공백 정규화된 LVIS 라벨

### 3.4 Stage 3 — `DepthEstimator` (`boxer/depth_estimation.py`)

Apple Depth Pro(`apple/DepthPro-hf`)만 사용한다. metric depth와 **focal length**를
함께 예측하므로 BoxerNet에 실제 intrinsics를 넘길 수 있다.

`DepthResult`:

```python
# depth_estimation.py
@dataclass
class DepthResult:
    depth: np.ndarray             # (H, W) float32, meters
    focal_length_px: Optional[float] = None
```

**로드 실패 시 폴백 없음**: 예전엔 Depth Anything V2(up-to-scale depth를 max=10m로
늘린 가짜 metric)로 조용히 대체해 틀린 치수가 정상 응답처럼 나갔다. 지금은 로드
예외가 그대로 올라가 해당 디바이스 파이프라인 초기화가 실패하고, `/gpu-status`의
`pipelines_initialized`로 드러난다.

> 카메라 좌표계 unprojection 로직은 BoxerLifter 내부의 `_depth_to_sdp`에서 직접
> 수행하며, DepthEstimator는 depth + focal length만 제공한다.

### 3.5 Stage 4 — `BoxerLifter` (`boxer/lifter.py`)

Meta `facebookresearch/boxer`의 `BoxerNet`을 wrapping.

**런타임 의존성**:
- `BOXER_REPO_PATH` (env) → `sys.path.insert(0, ...)`로 동적 import (`:92-99`).
- `BOXER_CHECKPOINT` (env) → `BoxerNet.load_from_checkpoint`.
- 연구용 `BoxerLifter`는 파일이 없으면 `self.net=None`으로 둔다. 서버의 `create_pipeline`은 이 상태를 초기화 실패로 처리한다.

**디바이스 처리** (`_normalize_boxer_device`, `:68-75`): BoxerNet은 `cuda`/`mps`/`cpu`만
받으므로 `cuda:N`은 `cuda`로 변환 후 로드. 이후 `.to(self.device)`로 특정 GPU로 재배치.

**핵심 lift 로직** (`lift()`, `:113-181`):

1. **정사각 리사이즈**: BoxerNet은 `hw × hw` 정사각 입력만 받음 (default 960). 이미지·depth·bbox·intrinsics 모두 같은 비율로 스케일 (`sx, sy`).
2. **Intrinsics 스케일**: `focal_length_px`가 있으면 축별로 독립 스케일 (`fx *= sx, fy *= sy`). 없으면 `target * 0.75` (≈75° FOV pinhole) 가정.
3. **데이텀 구축**:
   - `img0`: `(1, 3, H, W)` float [0,1].
   - `cam0`: `CameraTW.from_surreal(type_str="Pinhole", params=[fx,fy,cx,cy])`.
   - `T_world_rig0`: **중력 정렬 pose** — 수평 카메라 기본값(`_R_WORLD_FROM_CAM`)
     또는 GeoCalib 추정 중력. identity pose가 아니다 (§12.1 참조).
   - `sdp_w`: `(N, 3)` 3D points — pose와 **동일한** `R_world_cam`으로 회전시켜
     같은 gravity-aligned world 프레임에 둔다.
   - `bb2d`: `(1, M, 4)` boxer 순서 `(x1, x2, y1, y2)` — `_to_boxer_order`로 변환.
4. **추론**: GPU별 autocast 정밀도 — Ampere+/L4 bf16, Turing/T4 fp16, MPS/CPU fp32
   (`boxer/precision.py`).
5. **결과 파싱** (`_to_results`):
   - `obb_w.bb3_diagonal` (M,3) `(footprint_a, footprint_b, vertical)` →
     `(width_m, depth_m, height_m)`. **3번째 성분이 중력 기준 수직축(height)**이며,
     앞 두 성분은 90° yaw 대칭으로 교환되는 수평 footprint 쌍이다
     (`tests/boxer/test_boxer_axis.py`가 이 순서를 고정).
   - `obb_w.bb3_volumes` (M,) → `volume_m3`.
   - `obb_w.bb3_center_world` (M,3) → `center_world`.
   - `obb_w.prob < conf_threshold(0.2)` 항목은 드롭.
   - 각 `BoxerObb`에 `input_index`(원본 2D detection의 위치)를 같이 담아 반환 →
     상위 레이어에서 1:1 매칭 가능.

> ⚠️ Monocular depth 기반 BoxerNet은 멀티뷰 대비 보수적이므로 `conf_threshold`를
> 기본 0.2로 낮춰 잡았다.

### 3.6 라벨 매핑

별도 매퍼/사전 없음. OWLv2가 출력하는 LVIS 클래스명을 그대로 응답 `label`로
사용한다. CSV(`lvisplus_classes.csv`)에 등록된 어휘만 OWLv2가 검출하므로 응답
어휘는 결정론적이고, 백엔드/프론트가 LVIS 라벨 문자열을 직접 인식한다.

---

## 4. GPU 풀 매니저 (`common/gpu_pool_manager.py`)

### 4.1 초기화와 배정

- 시작 시 중복 장치 이름을 제거하고 장치별로 `create_pipeline(device)`를 호출한다.
- `_slots`는 모든 설정 장치와 각각의 파이프라인, 현재 작업 ID를 보관한다.
- `ready_devices`는 초기화된 장치 전체다. 실행 중인 장치도 포함한다.
- `_idle`은 사용할 수 있는 장치 이름만 담는 `asyncio.Queue`다. 초기화 실패 장치는 상태 조회에만 남는다.
- `image_slots`는 전체 요청에서 다운로드 대기 이후부터 추론 완료까지 처리 중인 사진 수를 제한하는 세마포어다. 준비된 장치마다 두 장까지 허용한다.

### 4.2 획득과 반납

`acquire(task_id)`는 대기열에서 장치를 꺼내 작업 ID를 기록한다. 초기화된 장치가 없으면 즉시 실패하고,
모든 장치가 바쁘면 기본 300초까지 기다린다. `release(device)`는 작업 ID를 지우고 대기열 끝에
장치를 한 번만 돌려놓는다. `pipeline_context`는 예외가 나도 장치를 반납한다.

`process_pil_async`는 작업 스레드에 추론을 맡긴다. 요청을 취소해도 실행 중인 스레드는 멈추지 않으므로
스레드 종료까지 장치와 이미지를 유지한다.

### 4.3 상태 조회

`/health`의 `device`는 첫 정상 장치의 종류다. 정상 장치가 없으면 `unavailable`이다.
`/gpu-status`에서 `pipelines_initialized`는 준비된 장치 수, `available_devices`는 그중 유휴 장치 수다.

`/gpu-status` 엔드포인트가 반환하는 dict:

```json
{
  "total_devices": 2,
  "available_devices": 1,
  "pipelines_initialized": 2,
  "devices": {
    "cuda:0": {"available": false, "task_id": "est123_img101", "memory_used_mb": 4321, "has_pipeline": true},
    "cuda:1": {"available": true,  "task_id": null,             "memory_used_mb": 1234, "has_pipeline": true}
  }
}
```

CUDA 메모리는 `torch.cuda.memory_allocated(idx)`로 디바이스별 조회.

---

## 5. API 레이어

### 5.1 앱 부트스트랩 (`api/app.py`)

- `sys.path`에 repo 루트 삽입 → `uvicorn api:app` 형태 실행 지원.
- `lifespan`에서 GPU 풀 + 파이프라인 사전 로드.
- 라우터 등록: `health_router`, `furniture_router`.

`api/config.py`에서 torch import **전에** OMP/BLAS/MKL 스레드 수를 4로 강제 → CPU 폴백 시 oversubscription 방지.

### 5.2 요청 모델 (`api/models.py`)

```python
# models.py:13-20
class AnalyzeFurnitureRequest(BaseModel):
    estimate_id: int
    image_urls: List[ImageUrlItem] = Field(..., min_length=1, max_length=20)
```

- `min_length=1` / `max_length=20` 검증 → 빈 리스트 또는 21개 이상은 Pydantic 422 응답.
- 사진 ID는 양수이며 요청 안에서 중복될 수 없다. 다른 ID로 제출한 같은 사진은 처리할 수 있다.

### 5.3 라우트 (`api/routes/furniture.py`)

| Endpoint | 모드 | 처리 |
|----------|------|------|
| `POST /analyze-furniture` | 비동기 + callback | `BackgroundTasks`에 등록 → 즉시 `{"status":"processing"}` 응답 |
| `GET /health` | sync | `{"status":"healthy","device":...}` |
| `GET /gpu-status` | sync | `pool.get_status()` |

**비동기 분석 + 콜백** (`_analyze_and_callback`):

`asyncio.gather`로 이미지별 결과를 입력 순서대로 수집하고 견적당 한 번 콜백한다.

| 조건 | 콜백 내용 |
|---|---|
| 준비된 장치가 없음 | `{"error": "AI pipeline is not ready"}` |
| 모든 사진의 다운로드 또는 추론 실패 | `{"error": "All images failed to process"}` |
| 일부 사진 처리 실패 | `{"error":"Some images failed to process"}` |
| 탐지 성공 후 치수 측정 실패 | 해당 관측을 `UNMEASURED`로 표시하고 치수 필드를 생략 |
| 정상 분석했으나 검출된 가구 없음 | 해당 사진은 성공으로 집계하고 `objects: []`로 전송 |

### 5.4 콜백 (`api/services/callback.py`)

```python
# callback.py:18-52
async def send_callback(estimate_id, result_data=None, error=None) -> bool:
    url = CALLBACK_URL_TEMPLATE.replace("{estimateId}", str(estimate_id))
    payload = {"error": error} if error else (result_data or {"error": "Unknown error"})
    headers = {"X-Internal-Token": X_INTERNAL_TOKEN}
    for attempt in range(CALLBACK_RETRY_COUNT + 1):
        async with aiohttp.ClientSession(timeout=...) as session:
            async with session.post(url, json=payload, headers=headers) as response:
                if 200 <= response.status < 300:
                    return True
                # log + retry
    return False
```

- URL 템플릿: `https://api.isajjim.kro.kr/api/v1/estimates/{estimateId}/callback` (default).
- 인증: `X-Internal-Token` 헤더 (env `AUTH_TOKEN`). 백엔드의 `auth.internal-token`과 일치해야 함.
- 재시도: `CALLBACK_RETRY_COUNT + 1`회 (default 2회 = 1회 재시도).
- 실패는 로그만 남기고 `False` 반환 (요청자에게 별도 알림 없음 — async 모드 한계).

---

## 6. 데이터 흐름 (시퀀스)

### 6.1 `POST /analyze-furniture` (비동기 멀티 이미지)

```
Client → FastAPI → BackgroundTasks 등록 → processing 응답
BackgroundTasks → 처리 한도 확보 → 사진 다운로드 및 RGB 변환
                → 장치 획득 → 추론 → 장치 반납 → 처리 한도 반환
                → 모든 사진의 결과 수집 → 백엔드 콜백
```

### 6.2 파이프라인 내부 (단일 이미지)

```
URL ─▶ ImageFetcher.fetch_async ─▶ PIL.Image (RGB)
                                       │
                                       ▼
                          Owlv2Detector.detect
                              (LVIS+ CSV 프롬프트, chunked OWLv2 + NMS)
                                       │
                                       ▼
                          DepthEstimator.estimate
                              → DepthResult(depth, focal_length_px?)
                                       │
                                       ▼
                          BoxerLifter.lift(
                              image, bboxes, labels,
                              depth, focal_length_px)
                              → List[BoxerObb]   (각 OBB에 input_index 부여)
                                       │
                                       ▼
                          obb_by_idx[i] 매칭 → DetectedObject(
                              label, confidence,
                              bbox_xyxy, center_xy,
                              width_mm, depth_mm, height_mm, volume_m3)
                                       │
                                       ▼
                          to_json_response → JSON
```

---

## 7. 설정 (`boxer/config.py`, `common/config.py`, `api/config.py`)

### 7.1 환경변수 매트릭스

| Var | Default | 위치 | 설명 |
|-----|---------|------|------|
| `OWLV2_MODEL` | `google/owlv2-base-patch16-ensemble` | `boxer/config.py` | OWLv2 HF repo id |
| `OWLV2_CONFIDENCE` | `0.25` | `boxer/config.py` | 탐지 임계값 |
| `OWLV2_CHUNK_SIZE` | `256` | `boxer/config.py` | 텍스트 프롬프트 chunk 크기 |
| `OWLV2_CLASSES_CSV` | (없음 → `common/lvisplus_classes.csv`) | `boxer/config.py` | LVIS+ 클래스 CSV 경로 override |
| `DEPTH_PRO_MODEL` | `apple/DepthPro-hf` | `boxer/config.py` | HF repo id |
| `BOXER_REPO_PATH` | `<repo>/third_party/boxer` | `boxer/config.py` | `facebookresearch/boxer` 클론 경로 (기본 위치에 클론 시 생략 가능) |
| `BOXER_CHECKPOINT` | (없음) | `boxer/config.py` | BoxerNet 체크포인트(`.ckpt`) 절대 경로 — **필수**. 파일명에 구성 해시가 붙어 버전마다 다름 (예: `boxernet_hw960in4x6d768-3e37cfc4.ckpt`) |
| `PIPELINE_MODE` | `boxer` | `common/config.py` | `boxer`(실제 모델) 또는 `fake`(E2E용: 이미지 다운로드·콜백은 실제, 추론만 고정 결과). 그 외 값이면 기동 실패 |
| `DEVICES` | (없음 → 자동 검출) | `common/config.py` | 예: `cuda:0,cuda:1` |
| `OMP/OPENBLAS/MKL_NUM_THREADS` | `4` | `api/config.py:6-8` | torch import 전 강제 |
| `PYTORCH_ENABLE_MPS_FALLBACK` | `1` | `api/config.py:9` | macOS MPS 미지원 op CPU 폴백 |
| `CALLBACK_URL_TEMPLATE` | `https://api.isajjim.kro.kr/.../{estimateId}/callback` | `api/config.py:28` | 백엔드 콜백 URL |
| `CALLBACK_TIMEOUT_SECONDS` | `30` | `api/config.py:32` | 콜백 HTTP timeout |
| `CALLBACK_RETRY_COUNT` | `1` | `api/config.py:33` | 콜백 재시도 횟수 |
| `AUTH_TOKEN` | `""` | `api/config.py:37` | 백엔드 `X-Internal-Token` 헤더 |
| `LOG_LEVEL` | `INFO` | `api/app.py:22` | 로깅 레벨 |

### 7.2 디바이스 검출 로직 (`Config.get_available_devices`)

우선순위 (높음 → 낮음):
1. `DEVICES` env (`"cuda:0,cuda:1"`)
2. `torch.cuda.is_available()` → 모든 CUDA 장치
3. `torch.backends.mps.is_available()` → `["mps"]`
4. fallback → `["cpu"]`

---

## 8. 테스트 전략

`pytest.ini`:

```ini
[pytest]
testpaths = tests
asyncio_mode = auto
addopts = -v --tb=short
markers =
    slow: marks tests as slow
    gpu: requires CUDA GPU
```

| 테스트 파일 | 대상 | 모델 가중치 요구 |
|-------------|------|------------------|
| `test_gpu_pool.py` | 초기화 실패 격리, 대기열 배정, 중복 반납 방지, 상태 조회 | ❌ |
| `test_image_fetcher.py` | 로컬 파일 로드, 404 graceful failure | ❌ |
| `test_api.py` | 상태 조회, Pydantic 422, 로컬 HTTP 다운로드 및 콜백 | ❌ |
| `test_analyze_route.py` | 전체 및 부분 실패, 선행 다운로드, 결과 순서, 동시성 제한, 취소 | ❌ |
| `e2e_pipeline.py` (스크립트) | OWLv2 + Depth Pro + BoxerNet 풀 스택 스모크 | ✅ |

**모델 가중치가 필요한 경로** (실제 OWLv2 / DepthPro / BoxerNet 추론)는 단위 테스트
범위 밖이며, boxer 체크포인트가 있는 환경에서 `tests/boxer/e2e_pipeline.py`로 수동 검증한다.

특이 사항:
- `test_gpu_pool.py`는 대기열의 반납 시점을 확인한다 — `release()` 후
  대기 중인 `acquire()`가 0.3s 안에 깨어나야 통과. 구 `asyncio.sleep` 폴링 구현은
  0.5s 이상 걸려 실패한다.
- `test_image_fetcher.py`는 로컬 경로 처리를 `_load_local` 직접 호출로 스모크 테스트하고,
  HTTP 404를 graceful `None` 반환으로 검증한다.

---

## 9. 응답 스펙

### 9.1 `/analyze-furniture` 콜백 페이로드 (`ImagePipeline.to_json_response`)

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
          "bbox_xyxy": [140.5, 180, 940.5, 540],
          "measurement_status": "MEASURED",
          "width": 1850.0,
          "depth": 920.0,
          "height": 870.0,
          "center_x": 540.5,
          "center_y": 360.0
        }
      ]
    }
  ]
}
```

- 모든 치수: **mm** (소수점 1자리).
- 부피는 내부에서 **m³** 단위로 계산한다. 콜백에서는 제외한다.
- 중심 좌표: 이미지 픽셀 (소수점 1자리).
- `ply_url` 필드 **없음** — Isajjim-AI TDD와의 핵심 차이.

---

## 10. 운영 고려사항

### 10.1 워커 수

- **GPU 환경**: `uvicorn --workers 1`. 풀이 GPU 전체를 점유하므로 워커를 늘리면
  같은 GPU를 경쟁한다. README §실행 참고.
- **CPU 환경**: 워커 N 가능하지만 추론 throughput은 낮음.

### 10.2 동시성 한계

- 견적당 이미지는 1~20장이다.
- 초기화된 장치가 N개면 동시 추론은 최대 N장, 다운로드와 추론을 포함한 처리 중 사진은 최대 2N장이다.
- 사진이 준비된 뒤 장치 배정을 기다리는 시간은 기본 300초다.

### 10.3 GPU 메모리

`/gpu-status`의 `memory_used_mb`로 모니터링. 비정상 누적 시 풀이 자동 회수하지 않으므로
별도 모니터링/재시작 정책이 필요.

### 10.4 콜백 실패 시 동작

`send_callback`이 모든 재시도 실패 → ERROR 로그만 남고 클라이언트는 결과를 받지 못함.
백엔드가 timeout 기반으로 재요청하는 패턴을 가정한다.

### 10.5 BoxerNet 미설치 환경

Docker는 기본적으로 시작 시 저장소와 체크포인트를 검사한다. 서버 시작 후에도 각 장치의
BoxerNet 로드를 확인한다. 가중치 없이 실행하는 E2E는 `PIPELINE_MODE=fake`,
`DEVICES=cpu`, `REQUIRE_BOXER_CHECKPOINT=false`를 함께 사용한다.

### 10.6 Docker 구성

운영 이미지는 `requirements-core.txt`와 `opencv-python-headless`를 사용한다.
애플리케이션 코드와 클래스 CSV, 실행 스크립트, 라이선스만 복사한다.
로컬 개발 및 연구 환경은 기존처럼 `requirements.txt`로 설치한다.

---

## 11. 향후 개선 후보 (관찰된 코드 기반)

> 코드에서 직접 드러나는 단순화/개선 여지. 우선순위 없음, 의사결정 자료로만.

- **콜백 실패 영속화**: 현재는 로그만 남는다. 재시도 가능한 큐(Redis/DB)에 적재 시
  복구 가능성 ↑.
- **단일 시점 monocular의 OBB depth 한계**: BoxerNet은 멀티뷰/LiDAR 학습 분포라 단일
  사진 입력에서 SOFA depth가 underestimate되는 경향. 후처리에서 카테고리별 표준
  비율로 보정하거나, 멀티뷰 입력 경로(`view_fusion`) 추가 검토.

---

## 12. 단일 이미지 3D 기하 최적화 + 검출기 비교 (2026-05)

> callback 치수가 비현실적(예: 소파 `3.8m × 0.26m`)으로 나오던 문제를 추적한 결과,
> 오차의 주범은 **검출기가 아니라 단일 이미지 3D lift의 카메라 자세(pose)** 였다.
> 상세 실험 노트: [검출기 비교와 3D 기하](owlv2-vs-sam3-and-geometry.md).

### 12.1 (핵심) 중력 정렬 pose — `boxer/lifter.py`

BoxerNet은 넘겨받은 world←cam pose에서 중력을 유도한다
(`boxernet.py`의 `gravity_align_T_world_cam(T_wc, z_grav=True)`, world gravity = `-Z`).
기존에는 **identity pose**를 넘겨 모델이 "카메라가 중력축을 따라 천장/바닥을 본다"고
오해 → 박스 방향이 붕괴했다. 공식 Omni3D/SUN-RGBD 단일 이미지 기본값(수평 정면 카메라 +
중력 아래)으로 교체했다.

```python
# 카메라 Y-down → world Z-down (중력 -Z). 레벨 카메라의 기본 자세.
_R_WORLD_FROM_CAM = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float32
)

# lift(): pose와 depth 포인트(sdp)를 같은 gravity-aligned world 프레임에 둔다.
if gravity_down_cam is not None:
    R_world_cam = self._R_world_cam_from_gravity(gravity_down_cam)  # GeoCalib 경로
else:
    R_world_cam = self._R_WORLD_FROM_CAM                            # 수평 기본값
pose = self._pose_from_R(R_world_cam)
sdp = self._depth_to_sdp(depth_r, cam_fx=fx, cam_fy=fy, cx=cx, cy=cy,
                         R_world_cam=R_world_cam)
```

**실측 효과** (`img.png` 소파): `3812×262×1010mm`(깊이 26cm, 불가능) →
`2628×703×1094mm`(현실적), 의자 높이 `1609 → 579mm`.

### 12.2 focal 오추정 폴백 — `boxer/lifter.py`

Depth Pro가 가끔 비정상 focal(초광각/초협각)을 반환 → metric 스케일이 붕괴한다.
`focal/width`가 `[0.5, 2.5]` 밖이면 기본 FOV로 폴백한다.

```python
if focal_length_px:
    ratio = float(focal_length_px) / W0
    if not (0.5 <= ratio <= 2.5):
        logger.warning("focal_px=%.0f implausible (focal/width=%.2f); using default FOV", ...)
        focal_length_px = None   # → fx = fy = target * 0.75 기본 핀홀
```

### 12.3 GeoCalib per-image gravity + focal (opt-in) — `boxer/gravity_estimation.py`

기울어진 사진은 12.1의 수평 기본값이 깨진다. GeoCalib(Veicht 2024)로 단일 이미지에서
카메라 중력/focal을 추정해 `gravity_down_cam`으로 넘긴다. 기본 off, `--geocalib`로 on
(서버 기본 경로엔 의존성/지연 추가 없음).

```python
res = self.model.calibrate(img_t)                       # GeoCalib
up = res["gravity"].vec3d...                             # 레벨에서 ≈ [0, -1, 0]
gravity_down = -up                                       # 카메라 기준 '아래'
focal_px = float(res["camera"].f...)
```

`_R_world_cam_from_gravity(g)`는 `up = -g`, `forward = camZ의 수평투영`,
`right = forward × up`로 회전을 구성 — 레벨(`g = +Y`)에서 정확히 `_R_WORLD_FROM_CAM`으로
환원됨을 수식으로 검증했다. 검증 결과 테스트 2장 모두 GeoCalib가 "거의 수평"으로 판정 →
기본값이 옳았음을 확인.

### 12.4 OWLv2 vs SAM3 A/B (실험 종결) — 검출기 선택

> **2026-06-11**: A/B가 OWLv2로 결론남에 따라 SAM3 백엔드(`sam3_detection.py`,
> `DETECTOR_BACKEND`/`SAM3_*` 설정, `compare_detectors.py`)는 저장소에서 제거했다.
> `FurniturePipeline`은 `Owlv2Detector`로 고정. 코드 복원은 git 히스토리.

**A/B 결론** (동일 depth + BoxerNet): 같은 객체의 **3D 치수는 OWLv2 ≈ SAM3로 사실상 동일**
(tight mask가 치수를 개선하지 않음). SAM3는 오탐이 적고 고신뢰(0.96~0.98)지만 **30~100배
느리고** recall이 낮다. → **프로덕션은 OWLv2 유지 + 후처리(threshold/NMS)**.
즉 치수 정확도의 병목은 검출기가 아니라 **기하/depth**다(12.1이 핵심 레버).

### 12.5 클래스별 치수 sanity 보정 — `common/dimension_bounds.py`

12.1~12.3으로도 어려운 장면(대형·사선 침대 등)에선 BoxerNet이 물리적으로 불가능한
치수(예: 침대 높이 2.4m)를 내놓는다. 검출 taxonomy가 고정이므로 **클래스별 물리 범위로
보정**한다: 범위 안이면 유지, 살짝 벗어나면 가장 가까운 경계로 clamp, 심하게 벗어나면
(`< 0.5·min` 또는 `> 2·max`) 클래스 표준값(범위 중앙)으로 대체. 수평축(width/depth)은
서로 바뀔 수 있어 큰 값=`long`, 작은 값=`short`로 정렬해 footprint로 검사하고, 수직축
(height)은 중력 기준이라 그대로 검사한다. 보정은 모두 `[sanitize]` 로그로 남겨 빈도를
모니터링한다(보정률이 높으면 depth/geometry를 더 손봐야 한다는 신호).

```python
# OWLv2 어휘별 치수 범위 적용 (비큐보이드 클래스는 통과). 한국 규격 반영:
# 매트리스 길이~2000mm, 장롱 자(303mm) 단위, KS 책상/식탁 높이 ~700-750mm.
"bed": {"long": (1950, 2150), "short": (1000, 1900), "height": (200, 700)},
"wardrobe": {"long": (600, 3700), "short": (550, 700), "height": (1700, 2300)},

w_mm, d_mm, h_mm, corrections = sanitize_dims(label, w_mm, d_mm, h_mm)  # process_pil 후처리
```

검증(실측): bed `2062×1372×2375` → `2062×1372×450mm`, desk height `1381 → 760mm`.
`SANITIZE_DIMENSIONS` env(기본 on)로 끌 수 있다. 한계: prior 보정이라 부피 견적엔
실용적이나 개별 "측정" 정확도가 오른 건 아니며, 보정률이 모델 약점을 가릴 수 있다.

> 후속(2026-06): footprint 역전 버그 수정 + prob 가중 연속 융합 모드
> (`SANITIZE_MODE=fused`, opt-in) + 세탁기/건조기/TV bounds 실측 교정.
> 상세는 [최적화 기록](opt.md) A-5/A-6.

---

## 부록 A. 파일 인덱스

| 파일 | 핵심 심볼 | 역할 |
|------|-----------|------|
| `api/app.py` | `app`, `lifespan` | FastAPI 인스턴스, 풀 부트스트랩 |
| `api/config.py` | `CALLBACK_*`, `X_INTERNAL_TOKEN` | 환경/콜백 설정 |
| `api/models.py` | `AnalyzeFurnitureRequest` | Pydantic 요청 |
| `api/routes/furniture.py` | `analyze_furniture`, `_analyze_and_callback` | 비즈니스 라우트 |
| `api/routes/health.py` | `health_check`, `gpu_status` | 운영용 |
| `api/services/analysis.py` | `analyze_images` | 이미지별 다운로드, 배정, 추론 |
| `api/services/callback.py` | `send_callback` | 백엔드 콜백 |
| `api/pipelines.py` | `create_pipeline` | 실행 모드별 파이프라인 생성 |
| `boxer/config.py` | `BoxerConfig` | 로컬 모델 설정 |
| `common/config.py` | `Config`, `get_available_devices` | 실행 모드와 장치 설정 |
| `common/gpu_pool_manager.py` | `GPUPoolManager`, `pipeline_context` | 멀티 디바이스 풀 |
| `common/base.py` | `ImagePipeline`, `DetectedObject`, `PipelineResult` | 실행과 응답 형식 |
| `boxer/pipeline.py` | `FurniturePipeline` | 실제 모델 추론 |
| `common/image_fetch.py` | `ImageFetcher` | URL→PIL |
| `boxer/owlv2_detection.py` | `Owlv2Detector`, `_load_lvis_classes` | OWLv2 텍스트-프롬프트 2D 탐지 |
| `boxer/depth_estimation.py` | `DepthEstimator`, `DepthResult` | Depth Pro metric depth + focal |
| `boxer/lifter.py` | `BoxerLifter`, `BoxerObb` (`input_index` 포함) | 3D OBB lifting |
| `common/lvisplus_classes.csv` | (데이터) | OWLv2 프롬프트 어휘 (93개) |
| `tests/conftest.py` | (sys.path 설정) | repo root import 가능하게 |
| `tests/{boxer,common,api}/test_*.py` | — | 단위 테스트 (모델 가중치 불요) |
| `tests/boxer/e2e_pipeline.py` | — | OWLv2 + Depth Pro + BoxerNet 전체 스모크 |

## 부록 B. 외부 의존 모델

- **OWLv2** — `google/owlv2-base-patch16-ensemble` (transformers `Owlv2ForObjectDetection`).
- **Apple Depth Pro** — `apple/DepthPro-hf` (transformers `DepthProForDepthEstimation`).
- **Meta BoxerNet** — `facebookresearch/boxer` 별도 클론 + `boxernet_*.ckpt`.
