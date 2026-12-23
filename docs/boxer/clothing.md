# 의류 포장량 추정

Boxer 모드에서만 쓰는 실험 기능이다. 사진 간 같은 물건을 묶는 기준은 [공통 문서](../photo-items.md)에 있다.

## 설정과 동작

기본값은 꺼짐이다. 실험 서버에서 기존 `danpra5.npz`를 읽기 전용으로 제공하고 `CLOTHING_MODEL_PATH`를 해당 파일 경로로 설정한다. Docker에서는 예를 들어 `-v "$DAN5/danpra5.npz:/models/danpra5.npz:ro" -e CLOTHING_MODEL_PATH=/models/danpra5.npz`를 사용한다. 모델 파일은 저장소와 이미지에 포함하지 않는다. 새 콜백을 받는 서버와 앱을 먼저 적용한다.

- [탐지](../../boxer/owlv2_detection.py)에서 기존 OWLv2의 첫 장면 추론을 공유하고 가구와 의류의 점수 및 중복 제거를 분리한다. 의류 영역에는 Depth Pro와 Boxer를 적용하지 않는다.
- [추정](../../boxer/clothing_amount.py)은 걸린 옷의 인접 구간과 중첩된 조각을 묶고, 분리된 영역마다 같은 OWLv2에서 특징을 추출한다. `google/owlv2-base-patch16-ensemble`과 단프라 내경 가정 54 × 39 × 34cm를 사용한 기존 회귀 모델이 필요하다. 추가 학습은 없다.
- `clothing`에 `model`, `dan5`, `post5`를 보낸다. 단위는 먼저 채운 박스 수에 마지막 박스의 높이 비율을 더한 연속량이다. 소수 여섯 자리로 기록한다. 0, 음수와 유효하지 않은 값은 미측정으로 남긴다. 앱은 선택한 규격의 추정량만 모아 마지막에 한 번 올림한다.

### 침구와 겹친 옷더미

의류 기능을 켠 경우에만 적용한다. 침구와 옷의 IoU가 0.55 이상이고 의류 점수가 침구 점수의 80% 미만이면, 원래 포장량을 구하던 영역에서 옷더미를 다시 확인한다. [의류 추정기](../../boxer/clothing_amount.py)가 한 번 계산한 확대 영상 특징으로 위치와 분량을 모두 구한다. 원본 장면 분석이나 사진 제출을 반복하지 않는다.

확대 영역의 55% 이상을 덮고 점수가 0.35 이상이면서 침구 점수의 절반 이상인 옷더미 후보가 필요하다. 분량까지 유효할 때만 같은 위치의 침구를 의류로 대체한다. 지역 점수는 서버 내부에서만 쓴다. 원본 좌표, 장면 점수, 물건 ID와 응답 형식은 유지한다. 약한 증거, 분량 오류 또는 확대 추론 실패 시에는 원래의 침구 판정을 유지한다.

`ClothingEstimator(..., recover=False)`로 기존 결과를 비교할 수 있다. [연구용 분리 규칙](../../boxer/clothing_recovery.py)의 상하 두 줄 분리는 `split_tiers=True`일 때만 쓴다. 기본 탐지 문턱은 0.25다. 의류 후보가 없는 사진의 낮은 점수 영역을 한 곳만 확인하는 `probe_missing=True`도 별도 실험용이다. 두 실험은 기본 견적에서 꺼져 있다.

[영역 비교 도구](../../scripts/boxer/eval_clothing_recovery.py)는 의류가 있는 사진의 대표 영역 하나와 최종 의류 후보 중 가장 잘 겹친 영역을 비교한다. IoU 0.5 이상이면 적중이다. 의류가 없는 사진은 한 곳이라도 의류가 있으면 오탐이다. 분류 결과가 달라질 수 있는 경우에만 포장량 모델을 실행한다. 사진당 옷더미 전체 재현율이나 박스 부족률을 계산하지 않는다.

저장소 루트에서 검증 자료 경로를 `P`, 로컬 연구 자료가 있는 상위 폴더를 `WORK`로 지정한다. `WORK`에는 원본 사진이 있는 `fifth`, `fourth`, `third` 및 모델 가중치가 있는 `cloth60` 폴더가 있다. 저장 좌표로 집계만 재현할 때는 모델이나 사진이 필요 없다.

```sh
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=../Isajjim-Photos
OUT="$(mktemp -d)"
python scripts/boxer/eval_clothing_recovery.py --replay "$P/clothing-recovery/initial/regions.jsonl" --out "$OUT/replay"
python scripts/boxer/eval_clothing_recovery.py --device mps --head "$WORK/cloth60/dan5/danpra5.npz" \
  --dataset "$P/v1/labels.csv" "$P/v1" --dataset "$P/triage-v1/manifest.csv" "$P/triage-v1" --out "$OUT/initial"
python scripts/boxer/eval_clothing_recovery.py --device mps --head "$WORK/cloth60/dan5/danpra5.npz" \
  --dataset "$P/clothing-recovery/confirm.csv" "$WORK" --out "$OUT/confirm"
```

기존 두 자료를 함께 지정한 명령에 `--small`을 붙이면 개발용 의류 사진과 행거 사진을 제외하고 기존 비교용 옷더미와 옷이 없는 사진을 축소한다. 별도 실험인 `--probe-missing`은 낮은 점수의 후보를 시험한다. 실행마다 다른 출력 경로를 쓴다.

## 검증과 한계

기존 합성 의류 연구 폴더를 `DAN5`, 같은 작업공간의 `Isajjim-Photos/one-shot/packing-study`를 `STUDY`로 지정한다. 연구 폴더에는 신뢰할 수 있는 시뮬레이터 코드와 가중치, 의류 목록, 포장 정답, 저장 특징이 필요하다. 아래 명령은 시뮬레이터의 격자 설정을 별도 프로세스 안에서만 바꾼다.

```sh
python -m pytest -q tests/common/test_observations.py tests/common/test_distinct_cargo.py tests/boxer/test_clothing_amount.py tests/api/test_analyze_route.py
PYTHONPATH="$PWD:$DAN5" python scripts/boxer/eval_clothing_packing.py --data-dir "$DAN5" --study-dir "$STUDY"
```

[재현 스크립트](../../scripts/boxer/eval_clothing_packing.py)는 472묶음을 두 내경에 다시 접어 담는다. 훈련용 295묶음의 단프라 포장량을 x, 우체국 가정 내경 47 × 37 × 33cm의 포장량을 y로 놓고 원점을 지나는 최소제곱 기울기 `sum(x*y) / sum(x*x) = 1.122042694764459`를 구했다. 이 값은 이 두 규격과 합성 의류에만 쓴다. 시험 특징 354개의 기존 추정량과 실행 코드의 최대 차이는 약 0.00000015박스였다.

시험용 118묶음을 겹치지 않는 59쌍으로 나눠 세 가지 자세 조합을 쌍당 9회 비교했다. 531건이 독립된 이사 531건을 뜻하지 않는다. 정답은 각 쌍을 같은 순서로 함께 담은 결과다.

| 전체 531건 · 기존 실험과 같은 0 포함 기준 | 일치 | 평균 절대 오차 | 부족 | 초과 |
|---|---:|---:|---:|---:|
| 단프라 5호 | 326 | 0.401 | 102 | 103 |
| 우체국 5호 · 단프라 예측 그대로 | 297 | 0.508 | 187 | 47 |
| 우체국 5호 · 부피비 | 277 | 0.514 | 64 | 190 |
| 우체국 5호 · 재포장 보정 | 315 | 0.435 | 112 | 104 |

앱에서는 한쪽이 0으로 나온 12건을 미측정으로 처리한다. 나머지 519건에서 단프라는 318건 일치, 99건 부족, 평균 오차 0.403개였다. 우체국은 306건 일치, 110건 부족, 평균 오차 0.439개였다. 4박스 이상에서는 각각 77/162건과 79/189건이 부족했다.

실제 이사에서의 탐지 누락, 무게, 숨겨진 짐과 여분 수량은 검증하지 않았다. 실사진 한 장의 여러 더미를 잘라 추정할 때는 학습 사진과 구도가 달라진다. 위 수치로 실이사 정확도나 5분 내 완료율을 판단할 수 없다.
