# 의류 포장량과 여분 검증

사진 모델과 포장 규칙을 고정하고 같은 옷을 두 박스 내경에 다시 담는다. 이 시험에서는 의류 묶음 두 개가 집 한 곳이다. 각 묶음의 포갠 옷, 흩어진 옷, 걸린 옷을 조합해 9구도로 평가한다. 9구도는 같은 짐의 반복 관측이다.

미리 잘라 낸 합성 의류 영상에서 분량을 구한다. 물건 탐지, 실제 포장, 가구와의 혼합 적재, 실제 집의 부족률은 별도로 확인해야 한다. 실제 주문으로 전송하는 경로는 없다.

## 준비

* 이 저장소의 Python 3.11 환경과 `requirements.txt`를 사용한다. 추론은 로컬에 저장된 `google/owlv2-base-patch16-ensemble`과 의류 추정 계수를 사용한다. 재학습은 없다. 실험 버전은 Transformers 4.52.4, tokenizers 0.21.4, SciPy 1.17.1이다.
* 외부 연구 폴더 `cloth60`에는 `render_all.py`, 원본 비교 이미지 `images/`, `dan5/{patterns.py,recipes.py,wardrobes.jsonl,catalog.csv,predictions.csv,features/,danpra5.npz}`가 필요하다. 기존 짝과 구도는 같은 작업공간 `Isajjim-Photos/one-shot/packing-study/{pairs,views}.csv`에서 읽는다.
* 아래 명령은 저장소 루트에서 연구 폴더를 `ORIGINAL`에 지정한 뒤 실행한다. 결과는 새 작업 폴더에 쓴다. 합성 규격을 바꾸는 실험은 각각 독립 프로세스에서 실행한다.

```sh
export ORIGINAL=/absolute/path/to/cloth60
export WORK="$(mktemp -d)"
export PYTHONPATH="$PWD:$ORIGINAL/dan5:$ORIGINAL"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="$PWD/.venv/bin/python"
"$PY" scripts/boxer/eval_clothing_packing.py --data-dir "$ORIGINAL/dan5" \
  --study-dir ../Isajjim-Photos/one-shot/packing-study \
  --upper-csv "$WORK/first.csv" > "$WORK/first-metrics.json"
```

[기존 실험 재현](../../scripts/boxer/eval_clothing_packing.py)은 원래 시험 자료의 59쌍을 파일 순서대로 앞 29쌍과 뒤 30쌍으로 분리한다. 앞쪽만 여분을 고르는 데 쓴다. 우체국 5호의 분량 환산 계수는 기존 학습 295묶음으로 구한 값과 일치해야 한다. 합성 정답은 단프라 54 × 39 × 34cm, 우체국 47 × 37 × 33cm에 두 묶음을 함께 접어 넣은 개수다. 두 내경은 실험 가정이다.

## 새 집에서 검증

[추가 시험](../../scripts/boxer/eval_clothing_holdout.py)은 이전 0–471번에 포함되지 않은 590–825번을 사용한다. 각 2–60벌을 4회씩 생성해 236묶음이다. NumPy `default_rng(20261221)`로 섞어 118쌍을 만든다. 렌더러는 별도 환경에서 사용한다.

```sh
"$PY" scripts/boxer/eval_clothing_holdout.py generate --work "$WORK"
uv venv --python 3.11 "$WORK/.render"
uv pip install --python "$WORK/.render/bin/python" bpy==4.5.18 numpy==1.26.4 scipy==1.17.1
(cd "$WORK" && "$WORK/.render/bin/python" "$ORIGINAL/render_all.py")
"$PY" scripts/boxer/eval_clothing_holdout.py predict --work "$WORK" \
  --data-dir "$ORIGINAL/dan5" --device mps
"$PY" scripts/boxer/eval_clothing_holdout.py export --work "$WORK" \
  --source "$WORK/first.csv" --dest "$WORK/forward.csv"
```

CPU를 사용하려면 `--device cpu`로 바꾼다. 예측 전 4장의 원본으로 전처리와 특징 추출을 대조하고 오차가 0.0001박스를 넘으면 중단한다. 중단 후 같은 모델·환경·자료에서 `predict`를 다시 실행하면 이미 저장한 ID를 건너뛴다. 환경이나 자료가 바뀌면 새 작업 폴더를 사용한다.

결과 CSV에는 앞 29쌍의 보정 기록과 새 118쌍의 시험 기록만 담긴다. 분량 예측을 얻지 못한 구도는 두 예측 열을 비워 둔다. 앱과 동일하게 묶음별 분량을 백만분의 1 단위로 합친 뒤 한 번만 올린다. `amounts.jsonl`은 708개 이미지별 예측이다. CSV에 2개 규격 × 147집 × 9구도, 총 2,646줄의 본문이 있어야 한다.

```sh
(cd ../Isajjim-Frontend && npm run study:packing -- "$WORK/view" "$WORK/first.csv" "$WORK/forward.csv")
"$PY" -m pytest -q tests/boxer/test_packing_study.py
```

`$WORK/view/index.html`을 브라우저에서 연다. 집별 부족 판정과 미측정 집 수를 함께 본다. 보정에 없는 구도나 소재에 대한 일반화는 별도 실측이 필요하다.

## 독립 확인

앞선 자료를 보며 선택한 여분 방식을 확인할 때는 묶음 826–1061번, 무작위 순서 시드 20261222를 쓴다. 같은 보정 자료를 재사용한다. 추가 시험의 정답을 보정 행으로 옮기지 않는다. 별도 작업 폴더에 같은 렌더러와 모델을 사용한다.

```sh
mkdir "$WORK/confirm"
"$PY" scripts/boxer/eval_clothing_holdout.py generate --cohort confirm --work "$WORK/confirm"
(cd "$WORK/confirm" && "$WORK/.render/bin/python" "$ORIGINAL/render_all.py")
"$PY" scripts/boxer/eval_clothing_holdout.py predict --cohort confirm --work "$WORK/confirm" \
  --data-dir "$ORIGINAL/dan5" --device mps
"$PY" scripts/boxer/eval_clothing_holdout.py export --cohort confirm --work "$WORK/confirm" \
  --source "$WORK/first.csv" --dest "$WORK/confirm.csv"
(cd ../Isajjim-Frontend && npm run study:packing -- "$WORK/view" \
  "$WORK/first.csv" "$WORK/forward.csv" "$WORK/confirm.csv")
```

최종 확인의 10% 목표에는 구간별 조정도 표시한다. 고정 여분·분량 가산·비례 방식은 기존 보정 26집으로 정했다. 구간별 조정은 앞선 168집의 완전한 기록을 보고 정한 실험안이다. 최종 확인 118집은 이 선택에 사용하지 않았다.
