# boxer-Isajjim

가구 분석을 위한 FastAPI 기반 AI 서버.
**OWLv2 (LVIS+ 큐레이션 어휘) → Depth Pro → Meta Boxer (3D OBB lifting)** 파이프라인으로
2D 이미지에서 가구를 탐지하고 절대 치수/부피를 산출한다.

> Isajjim-AI의 API 명세를 따르되, **PLY 파일을 생성/저장하지 않으므로**
> GCS 업로드와 `ply_url` 응답 필드는 모두 제거되었다.

---

## 핵심 차이점: SAM-3D vs Boxer

| 항목 | Isajjim-AI (SAM-3D) | boxer-Isajjim (Boxer) |
|------|---------------------|----------------------|
| 3D 생성 | Gaussian Splat PLY | 3D OBB 직접 (no PLY) |
| 절대 부피 | DB 표준 치수와 비교 후 변환 | **모델이 metric 단위로 직접 출력** |
| GCS 업로드 | PLY → `ply_url` | **없음** |
| 응답 `ply_url` | 있음 | **제거됨** |
| 응답 `type` (서브타입) | DB 비교로 매칭 | **없음** (비교 로직 제거) |

---

## 디렉토리 구조

```
boxer-Isajjim/
├── ai/
│   ├── config.py
│   ├── gpu/                        # 초기화된 장치만 배정하는 대기열
│   │   └── gpu_pool_manager.py
│   └── pipeline/
│       ├── base.py                 # 공통 실행 방식, 결과 자료형, JSON 변환
│       ├── image_fetch.py          # 이미지 URL → PIL
│       ├── owlv2_detection.py      # OWLv2 텍스트-프롬프트 탐지
│       ├── depth_estimation.py     # Depth Pro (metric depth + focal)
│       ├── boxer_lifter.py         # BoxerNet 3D OBB lifting
│       ├── furniture_pipeline.py   # 오케스트레이터
│       └── lvisplus_classes.csv    # OWLv2 프롬프트 어휘 (93개 가구/물품)
├── api/
│   ├── app.py                      # FastAPI app + startup
│   ├── config.py                   # 콜백 설정, torch 실행 환경
│   ├── models.py                   # Pydantic 요청/응답
│   ├── routes/{health,furniture}.py
│   └── services/
│       ├── analysis.py             # 다운로드, 장치 배정, 결과 수집
│       └── callback.py             # 백엔드 callback POST
├── tests/                          # pytest 단위 + e2e_pipeline.py 스모크
├── requirements-core.txt           # 공통 실행 의존성
├── requirements.txt                # 로컬 개발 및 테스트
└── pytest.ini
```

---

## 설치

> 아래 명령은 Python 3.11 환경에서 저장소 루트(`boxer-Isajjim/`)를 기준으로 실행한다.

```bash
# 1) Python 의존성
pip install -r requirements.txt

# 2) Boxer 레포 클론 + 체크포인트 다운로드
#    repo 루트에서 클론하면 ./boxer 에 받아진다. 이 위치가 BOXER_REPO_PATH의
#    기본값이므로, 여기에 클론하면 BOXER_REPO_PATH를 따로 export할 필요가 없다.
git clone https://github.com/facebookresearch/boxer.git
cd boxer && bash scripts/download_ckpts.sh && cd ..

# 3) 다운로드된 체크포인트 파일명 확인
#    파일명에 모델 구성 해시가 붙어 버전마다 다르므로, 직접 확인해야 한다.
ls boxer/ckpts/*.ckpt
#    예시 출력: boxer/ckpts/boxernet_hw960in4x6d768-3e37cfc4.ckpt

# 4) 환경변수 — 위 ls로 확인한 "실제" 경로를 그대로 지정 (필수, 기본값 없음)
export BOXER_CHECKPOINT="$PWD/boxer/ckpts/boxernet_hw960in4x6d768-3e37cfc4.ckpt"

#    (선택) boxer를 repo 루트가 아닌 다른 곳에 클론했을 때만 지정한다.
#    기본값은 ./boxer 이므로 위 2)대로 클론했다면 생략.
# export BOXER_REPO_PATH=/abs/path/to/boxer
```

> 서버는 세 모델이 모두 준비된 장치에만 작업을 배정한다.
> Docker에서는 기본적으로 시작 시 체크포인트를 검사한다.
> 모델 없이 통합 테스트를 실행할 때는 `PIPELINE_MODE=fake DEVICES=cpu`를 설정하고
> Docker에서는 `REQUIRE_BOXER_CHECKPOINT=false`도 지정한다.

추가 환경변수:

| Var | 기본값 | 설명 |
|-----|--------|------|
| `OWLV2_MODEL` | `google/owlv2-base-patch16-ensemble` | OWLv2 HF repo id |
| `OWLV2_CONFIDENCE` | `0.25` | 탐지 confidence threshold |
| `OWLV2_CHUNK_SIZE` | `256` | 텍스트 프롬프트 chunk 크기 |
| `OWLV2_CLASSES_CSV` | (없음 → `ai/pipeline/lvisplus_classes.csv`) | 어휘 CSV 경로 override |
| `DEPTH_PRO_MODEL` | `apple/DepthPro-hf` | Depth Pro HF 가중치 |
| `BOXER_CHECKPOINT` | **(필수, 기본값 없음)** | BoxerNet 체크포인트 절대 경로. Docker 시작 스크립트는 `ckpts/`에서 자동 탐색 |
| `BOXER_REPO_PATH` | `./boxer` (repo 루트 기준) | 클론한 facebookresearch/boxer 경로. 기본 위치에 클론했다면 생략 가능 |
| `DEVICES` | (auto: 모든 CUDA GPU → MPS → CPU) | 예: `cuda:0,cuda:1` |
| `CALLBACK_URL_TEMPLATE` | `https://api.isajjim.kro.kr/api/v1/estimates/{estimateId}/callback` | 비동기 결과 callback URL |
| `PIPELINE_MODE` | `boxer` | `fake`면 모델 없이 고정 결과를 반환(통합 E2E 전용, [isajjim-e2e](https://github.com/FitTruck/isajjim-e2e)) |
| `AUTH_TOKEN` | (필수) | 백엔드 `X-Internal-Token` 헤더에 실리는 공유 시크릿. Isajjim-Backend의 `auth.internal-token`과 동일해야 함 |

---

## 실행

```bash
# 개발 (auto-reload)
uvicorn api:app --host 0.0.0.0 --port 8000 --reload --log-level debug

# 프로덕션
uvicorn api:app --host 0.0.0.0 --port 8000 --workers 1 --log-level info
```

멀티 GPU 환경에서는 워커 1개를 권장한다. 정상 장치가 N개면 최대 N장이 동시에 추론되고,
다운로드부터 추론 완료까지 처리 중인 사진은 전체 요청을 합쳐 최대 2N장이다.

Docker는 `requirements-core.txt`와 서버용 OpenCV를 설치한다. 개발용 패키지,
연구용 이미지, 평가 스크립트와 캐시는 빌드에서 제외한다.

---

## API

### `POST /analyze-furniture` (비동기 callback)

요청:
```json
{
  "estimate_id": 123,
  "image_urls": [
    {"id": 101, "url": "https://firebase.../1.jpg"},
    {"id": 102, "url": "https://firebase.../2.jpg"}
  ]
}
```

즉시 응답:
```json
{"success": true, "estimate_id": 123, "status": "processing"}
```

분석이 끝나면 `CALLBACK_URL_TEMPLATE`로 POST:
```json
{
  "results": [
    {
      "image_id": 101,
      "objects": [
        {
          "label": "sofa",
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

치수는 **mm**, 중심 좌표는 **픽셀**이다. 사진 순서와 ID를 유지해 견적당 한 번 콜백한다.

- 장치가 준비되지 않으면 `{"error": "AI pipeline is not ready"}`를 보낸다.
- 모든 사진에서 다운로드 또는 분석에 실패하면 `{"error": "All images failed to process"}`를 보낸다.
- 일부만 실패하면 해당 사진은 `objects: []`로 보낸다. 분석은 성공했지만 검출한 가구가 없는 사진도 빈 목록으로 표시한다.

### `GET /health`, `GET /gpu-status`

`/health`는 서버의 생존 여부와 첫 번째 정상 장치 종류(`cuda`, `mps`, `cpu`, 없으면 `unavailable`)를 반환한다.
분석 가능 여부는 `/gpu-status`의 `pipelines_initialized > 0`으로 확인한다. `available_devices`는 지금 바로 배정할 수 있는 장치 수다.

---

## 테스트

```bash
pytest -v                          # 전체 단위 테스트
pytest --cov=ai --cov=api          # 커버리지
python tests/e2e_pipeline.py ai/imgs/img.png   # OWLv2 + Depth Pro + BoxerNet 풀 스택 스모크
```

모델 weight 없이 통과하는 테스트: `tests/test_*.py` 전부 (`e2e_pipeline.py`만 가중치 필요).
실제 추론 검증은 boxer 체크포인트 + Depth Pro 가중치가 있는 환경에서 `e2e_pipeline.py`로 수행.

---

## 데이터 흐름 요약

```
URL → PIL Image → 장치 배정
   │
   ▼
OWLv2 (LVIS+ CSV 프롬프트, chunked + NMS)  ───→  bbox (xyxy), label, score
   │
   ▼
Depth Pro  ───→  (H, W) metric depth  + focal_length_px
   │
   ▼
BoxerNet ( img + predicted intrinsics + gravity-aligned pose + sparse 3D pts + bb2d )
   │
   ▼
ObbTW  ───→  bb3_diagonal (m), bb3_volumes (m³), bb3_center_world
                  + input_index (원본 detection 매칭용)
   │
   ▼
JSON ( label, width_mm, depth_mm, height_mm, center_x, center_y )
   │
   ▼
Backend callback POST
```
