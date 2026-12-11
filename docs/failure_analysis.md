# 실패·부정 결과와 원인 분석 (failure analysis)

과제 안내에 따르면 성능뿐 아니라 "실패 원인을 어떻게 분석했는지"도 평가된다(사용자 확인, 2026-12-11). 그래서 효과가 없었거나 나빠진 시도를 여기에 모은다.
- 숫자 원본은 `experiments.md`, 결정과 그 이유는 `docs/decision_log.md`(D 번호)에 있다. 이 파일은 실패만 모아 "왜"를 정리한다.
- 원인은 **확인**(따로 실험·측정으로 검증함)과 **추정**(가설, 아직 검증 안 함)을 구분한다.
- 각 항목 끝의 영어 한 줄은 보고서에 옮겨 쓰기 위한 초안이다.
- 새 실패는 아래에 번호(F#)를 이어 붙인다. 원인이 나중에 확인되면 그 항목을 고치고 날짜를 적는다.
- val은 2,000 query라 R@10 표준오차가 약 0.010이다. 같은 설정을 두 GPU에서 돌리면 1.0%p 차이가 났다(F20). **1%p 안쪽 차이는 실패도 성공도 아니다.**

## 요약표

| # | 시도 | 결과 | 원인 상태 | 보고서 위치 |
|---|---|---|---|---|
| F1 | BERT를 학습 없이 검색에 사용 | R@10 0.02 | 확인 | 3 Results (dense baseline) |
| F2 | pointwise·pairwise loss | listwise보다 −3~−17%p | 일부 확인 | 2 Training (loss 선택) |
| F3 | BM25 어려운 오답(bi-encoder) | val에서 in-batch보다 낮음, Kaggle 동률 | 추정 | 2 Training |
| F4 | self-training 1라운드 | val −1.5%p, Kaggle +0.9%p | 미해결 | 2 Training / 3 ablation |
| F5 | category 신호 | 정답 category를 줘도 최종 +0.3%p | 확인 | 3 ablation, 4 case study |
| F6 | train 리뷰를 상품 글에 붙임 (BM25) | val 0.48 → 0.27, Kaggle +0.007 | 확인 | 3 ablation |
| F7 | 학습형 결합기(LTR), 전체 특징 | Kaggle 0.73 → 0.52 붕괴 | 확인 | 3 ablation (핵심 실패 사례) |
| F8 | 리뷰를 나눠 val을 흉내 낸 실험 | 효과를 약 9배 부풀림 | 추정 | 3 ablation |
| F9 | 두 BM25 점수를 따로 내서 합치기 | 붙이기보다 낮음 | 확인 | 3 ablation |
| F10 | GPT-4o mini 가짜 리뷰 | 이득 없음 | 추정(근거 있음) | 1 Method (LLM 사용) |
| F11 | 속성(숫자·색·소재) 일치 가산점 | +0.1~0.3%p, 잡음 | 확인 | 4 case study |
| F12 | BM25에서 리뷰별 검색 후 합치기, 낮은 별점 리뷰 빼기 | 이어붙이기보다 낮음 | 일부 확인 | 2 Training (리뷰 5개 사용법) |
| F13 | 인기 상품 억제(dual softmax) | +0.85%p, 잡음 | — | 언급만 |
| F14 | CE에 리뷰를 이어붙여 512에서 자름 | 긴 query에서 CE 혼자 −10%p | 확인 → 해결 | 1 Method, 4 case study (핵심) |
| F15 | DeBERTa 학습 loss nan | 학습 불가 | 확인 → 해결 | 부록/언급 |
| F16 | AWS에서 DeBERTa tokenizer 실패 | 실행 7초 만에 종료 | 확인 → 해결 | 부록/언급 |
| F17 | 학습 뒤 채점이 4~12배 느려짐 | 6만 쌍 채점 2시간+ | 확인 → 해결 | 부록/언급 |
| F18 | CE 어려운 오답 (상위 10등에서 4개) | CE 혼자 −1.9%p | 일부 확인 | 2 Training |
| F19 | CE 리뷰 순서 섞기·빼기 (1 epoch) | −0.3%p | 추정 | 2 Training |
| F20 | CE 잡음 제거 | ±0.15%p | 추정 | 언급만 |
| F21 | CE test-time augmentation | CE 혼자 +1.1%p, 최종 0 | 추정 | 3 ablation |
| F22 | CE 후보를 깊게(30 → 100) | CE 혼자 0.653 → 0.640 | 추정 | 3 ablation |
| F23 | DeBERTa-v3-base CE | CE 혼자 −2.5%p, 최종 −0.55%p | 추정 | 3 ablation |

---

## Retriever (BM25, bi-encoder)

### F1. 학습 없는 BERT 검색 — 원인 확인
- 시도: `bert-base-uncased` 임베딩으로 바로 검색(리뷰 5개 평균 또는 이어붙이기).
- 결과: val R@10 0.0225 / 0.0200, Kaggle 0.019 / 0.023. 무작위(0.0002)보다는 낫지만 BM25(0.48)의 1/20.
- 원인(확인): BERT는 MLM·NSP로만 사전학습돼서 "질문과 맞는 글을 가깝게" 배운 적이 없다. listwise fine-tuning 1 epoch만으로 0.46이 된다.
- 보고서: "Off-the-shelf BERT embeddings are nearly useless for retrieval (R@10 0.02); one epoch of contrastive fine-tuning lifts it to 0.46, so the retrieval ability comes from our training, not from pre-training."
- 출처: `experiments.md` Results, Fine-tuning notes.

### F2. pointwise·pairwise loss — 일부 확인
- 결과(val R@10): listwise 0.519 > pairwise 0.490 >> pointwise 0.346. Kaggle 순서도 같다.
- 원인:
  - pairwise(확인): 학습 loss가 1 epoch부터 약 0.001이었다. cosine 점수에서 margin 0.1이 너무 쉬워 대부분의 쌍이 gradient를 주지 않았다.
  - pointwise(추정): BCE가 각 점수를 0/1 절대값으로 밀어서, 같은 query 안에서 정답을 위로 올리는 순위 목표와 어긋난다.
- 보고서: "Listwise softmax loss beats pairwise (margin too easy: loss ≈ 0.001 from epoch 1) and pointwise BCE (absolute targets instead of a ranking objective)."

### F3. bi-encoder BM25 어려운 오답 — 원인 추정
- 결과: val은 in-batch 오답만 쓴 쪽이 높고(0.5555 vs 0.5190), Kaggle은 동률(0.554 vs 0.551).
- 관찰: 어려운 오답 쪽은 학습 loss가 계속 내려가는데(1.13 → 0.32) val은 3 epoch에서 정점이었다. BM25가 train 정답을 top-31에 넣은 비율은 67%뿐이다.
- 원인(추정): 어려운 오답 중에 정답과 사실상 같은 상품(변형 상품)이 섞여 "가짜 오답"이 됐을 수 있다. 검증 안 함.
- 보고서: 하이브리드·CE는 어려운 오답 쪽 모델로 만들었으므로, 선택 이유와 함께 "val/Kaggle disagree, effect unclear"로 쓴다.

### F12. BM25에서 리뷰 5개를 쓰는 다른 방법 — 일부 확인
- 결과(val R@10): 이어붙이기 0.4845. 리뷰별 검색 후 점수 합 0.467, z-score 합 0.446, RRF 0.425. 별점 2 이하 리뷰 빼기 0.457, 3 이하 0.441.
- 원인: 여러 리뷰에 반복된 단어가 이어붙이기에서는 증거로 쌓인다(BM25 단어 빈도). 낮은 별점 리뷰도 상품 이름·부품을 말한다("the strap broke").
- 이후: bi-encoder에서는 합치는 방식을 학습시키면 다를 수 있어 `review_lse`·`chunks` 방식을 시험한다(D10).
- 보고서: "For BM25, concatenating the five reviews works best: repeated words across reviews add evidence, and even negative reviews name the product."

## 보조 신호 (category, 속성, train 리뷰, LTR)

### F5. category 신호 — 원인 확인
- 시도: 리뷰와 상품의 category를 분류기로 예측하고, 같은 category 후보에 가산점.
- 결과: 예측 category는 0 효과. 정답 category를 줘도(oracle) 하이브리드 +1.3%p, 최종 +0.3%p.
- 원인(확인): 최종 top-10의 틀린 상품 중 66.7%가 이미 정답과 같은 leaf category다. 1등이 틀렸을 때 72.1%가 같은 leaf, 95.6%가 같은 최상위 category다. 텍스트 매칭이 category는 이미 맞히고 있고, 오류는 **같은 category 안의 대체 상품 혼동**이다.
- 의미: 이 분석이 이후 방향(같은 category 안을 구별하는 CE 개선)을 정했다.
- 보고서: "Even an oracle category adds only +0.3 points: 72% of wrong rank-1 items already share the gold leaf category, so the remaining errors are confusions between substitutes, which a category signal cannot separate."
- 출처: `experiments.md` Category signal, `src/category_signal.py`.

### F11. 속성 일치 가산점 — 원인 확인
- 결과: 최종 top-100에 숫자+단위, 색, 소재 일치 가산점을 줘도 +0.1~0.3%p(반으로 나눈 val, 잡음 수준).
- 원인(확인): 리뷰의 35%가 숫자+단위를 말하지만 정답 상품과 일치하는 것은 그중 35%다. 리뷰 속 숫자는 "6개 중 2개", "3개월 뒤"처럼 상품 규격이 아닌 경우가 많다. 색은 40%, 소재는 64%만 일치한다.
- 보고서(case study 재료): "Reviews mention sizes and colours, but often not the product's own ('2 of the six', 'after 3 months'): only 35% of mentioned number-unit pairs match the gold item."

### F6. train 리뷰를 상품 글에 붙인 BM25 — 원인 확인
- 결과: val R@10 0.4845 → 0.2730(크게 하락), Kaggle 0.516 → 0.554(상승). 최종 점수에 따로 더하면 Kaggle +0.007(0.72575 → 0.73270), 가중치를 올리면 하락(1/2/4: 0.733/0.728/0.703).
- 원인(확인):
  - val 정답은 train 상품이 아니므로, 리뷰가 붙어 점수가 오른 train 상품들이 val 정답을 밀어낸다.
  - test 정답에는 train 상품이 섞여 있어(TA 2026-11-15) Kaggle은 오른다.
  - 같은 상품이라도 구매자가 다르면 같은 단어를 잘 안 쓴다. 리뷰↔리뷰 BM25로 확실한 짝이 나오는 test query는 우연 수준보다 약 8%만 많다.
- 이후: 붙이지 않고 dense 리뷰↔리뷰 점수로 따로 쓰는 안을 후보로 둠(D13).
- 보고서: "Appending train reviews to train items helps when the answer is a train item but pushes every other answer down (val 0.48 → 0.27); used only as a separate, lightly weighted score (+0.007 on Kaggle)."

### F7. LTR 결합기 붕괴 — 원인 확인 (핵심 실패 사례)
- 시도: gradient-boosted tree로 여러 점수를 학습해서 결합. train 리뷰 효과를 val에서 재려고 리뷰를 나눠 흉내 낸 데이터로 학습.
- 결과: val(흉내) 0.827로 매우 높았지만 Kaggle **0.524 / 0.545**로 붕괴(기존 0.733).
- 원인(확인): val에서 "리뷰 기억이 있다"는 특징은 거의 "train 분할 상품이다"와 같고, 그런 상품은 기억 매칭이 강하지 않으면 val 정답이 아니다. 모델이 "train 상품은 밀어내라"를 배웠다. 그래서 test에서 1등이 train 상품인 비율이 6~9%로 떨어졌다(다른 방법은 45~50%). test 정답에는 train 상품이 많다.
- 교훈: 학습 데이터와 test의 분포가 다른 특징(분포 이동)을 학습형 결합기에 넣으면, val 점수가 높아도 test에서 무너진다.
- 보고서: "A learned combiner reached 0.83 on simulated validation but 0.52 on Kaggle: on val the 'has reviews' feature almost means 'not the answer', so the model learned to bury train items, which are frequent answers in test (rank-1 train-item share fell from ~0.47 to 0.07). A clear case of a feature whose meaning shifts between validation and test."

### F8. 리뷰를 나눈 흉내 실험의 과대평가 — 원인 추정
- 결과: 흉내 val에서 리뷰 붙이기 +0.064, 실제 Kaggle +0.007. 약 9배 차이.
- 원인(추정): 흉내 실험의 "기억 리뷰"는 query와 같은 5개 리뷰 묶음에서 나왔다. 같이 뽑힌 리뷰끼리는 다른 시기에 따로 모인 리뷰보다 더 닮았을 것이다. 검증 안 함.
- 교훈: 이 흉내 실험은 train 리뷰 신뢰도 조정에 쓸 수 없고, Kaggle만이 기준이다.

### F9. 두 BM25 점수를 따로 내서 합치기 — 원인 확인
- 결과: 메타데이터 점수 + 리뷰 기억 점수를 손으로 정한 가중치로 합치면 최고 0.408/0.420. 붙이기는 0.427.
- 원인(확인): 두 점수의 척도가 달라 고정 가중치로 맞추기 어렵고, 기억이 있는 상품은 기회를 하나 더 얻어 없는 상품을 밀어낸다(기억 없는 정답 0.04~0.34까지 하락).

### F13. 인기 상품 억제(dual softmax) — 잡음 수준
- 결과: val +0.85%p(0.7085), 잡음 범위라 진행 안 함.

## LLM 사용

### F10. GPT-4o mini 가짜 리뷰 — 원인 추정(근거 있음)
- 시도: metadata만으로 모든 상품에 구매자 말투 리뷰 생성. 리뷰 텍스트는 보내지 않음.
- 결과: val 200 query × 후보 2,876개에서 이득 없음(v2: R@10 0.670 → 0.660). v1의 작은 이득은 v2에서 사라짐.
- 원인(추정, 근거 있음): 가짜 리뷰는 metadata를 말투만 바꾼 것이라 새 정보가 없다. 지어낸 사용 상황은 어느 상품에나 붙어 구별력이 없다. 생성 패턴도 고정적이었다(강한 부정 리뷰의 96%가 3번째 자리). 대조군(같은 방식으로 상품 글 BM25를 더함)도 이득이 없었다.
- 보고서: Tutorial 3 슬라이드 9쪽("LLM은 만능이 아님")과 연결. "Synthetic reviews written from metadata only restate the metadata and add no information; no gain at 102 API calls."

## Reranker (cross-encoder)

### F14. CE 입력 잘림 — 원인 확인 → 해결 (핵심 사례)
- 증상: CE 혼자(0.639)가 하이브리드(0.662)보다 낮았다. 제대로 된 CE라면 더 높아야 한다.
- 분석: query 길이별로 나누자 700 token 넘는 query에서만 CE − 하이브리드가 **−10.0%p**였다(≤250: −0.6, 250~450: +0.3). 이어붙인 입력이 512에서 잘려 리뷰 54%, 상품 75%만 들어갔다.
- 해결: 리뷰를 통째로 320 token 묶음에 담고 묶음별 점수를 logsumexp로 합침(BERT-MaxP 계열). 리뷰 91% 보존. 같은 조건에서 CE 혼자 0.6085 → 0.6505, 700 token 넘는 query에서 **+13.4%p**.
- 보고서: "Failure analysis by query length located the reranker's weakness: on queries over 700 tokens the CE was 10 points below the first stage because only 54% of review tokens fit in 512. Packing whole reviews into ≤320-token chunks and pooling chunk scores with logsumexp fixed it (+13.4 points on those queries)." → 4 Case study의 실패→해결 사례로 좋다.

### F15. DeBERTa loss nan — 원인 확인 → 해결
- 원인(확인): transformers 5.24.1은 checkpoint에 저장된 자료형 그대로 불러온다. `deberta-v3-base`는 fp16으로 저장돼 있어 AdamW가 fp16 가중치를 직접 갱신하다 nan. 불러온 직후 `float16` 확인, fp32로 바꾸자 정상.
- 해결: `CrossEncoder.__init__`에서 `self.float()`.

### F16. AWS DeBERTa tokenizer 실패 — 원인 확인 → 해결
- 원인(확인): SageMaker의 protobuf 6.33.6이 sentencepiece 모델 파일(7.36.1로 생성)보다 오래돼 변환이 실패하고 tiktoken 경로로 넘어가 오류. 해결: `protobuf>=7.36.1` + 작업 전 tokenizer 점검.

### F17. 채점 속도 저하 — 원인 확인 → 해결
- 원인(확인): 학습 뒤 optimizer 상태·gradient·캐시가 GPU에 남아 8 GB를 채움. 해결: 채점 전 optimizer 삭제 + 캐시 반납. 채점 1회 약 25분 → 693초, 메모리 0.41 GB.

### F18. CE 어려운 오답 — 일부 확인
- 시도: 오답 7개 중 4개를 하이브리드 1~10등에서 뽑음(기존은 1~30등 균등, 평균 2.2개만 1~10등).
- 결과: CE 혼자 0.6605 → 0.6415(−1.9%p, 잡음보다 큼), 최종 −0.55%p.
- 원인:
  - 가설 1 "정답과 사실상 같은 상품을 오답으로 밀어냄": 측정해 보니 1~10등 오답 중 제목 Jaccard ≥0.5는 2.9%(≥0.7은 0.5%)뿐이라, 이것만으로 −1.9%p를 설명하기 어렵다(**일부 반박**).
  - 가설 2 "짧은 학습(1 epoch)에서 어려운 문제만 많이 보면 쉬운 후보 구분을 덜 배움": 검증 안 함. 2 epoch + 중복 제외(`--neg_dedup 0.5`) + 3개로 완화해 재시험 예정(D12).
- 참고: train 후보는 검색 모델이 학습한 query라 val보다 쉽다(R@1 0.419 vs 0.309). 학습 때의 "어려운 오답"이 val의 어려운 오답과 성격이 다를 수 있다(추정).

### F19. CE 리뷰 순서 섞기·빼기 — 원인 추정
- 결과(1 epoch): CE 혼자 −0.9%p, 최종 −0.3%p. 잡음 범위.
- 원인(추정): 1 epoch에서는 각 query를 한 번만 보므로 "여러 순서로 보여 주기"가 되지 못하고, 빼기는 정보만 줄인다. 2 epoch로 재시험 예정.

### F20. CE 잡음 제거 — 원인 추정
- 결과: CE 혼자 0.662(기준 0.6605), 최종 0.694(기준 0.6945). 차이 없음.
- 원인(추정): 묶음 방식은 이미 리뷰 91%를 담아서 token을 아낄 이득이 작다. 잡음 token은 전체의 작은 비율이다(BM25에서도 0.4845 → 0.4855).
- 측정 잡음: 같은 설정(로컬 b vs AWS `pilot_b`)이 GPU·batch만 달라 1.0%p 차이. 이 규모 실험의 판단 한계.

### F21. CE test-time augmentation — 원인 추정
- 결과: 리뷰 순서 4개 평균으로 CE 혼자 +1.1%p(0.6605 → 0.6715), 하이브리드와 합친 최종은 +0.05%p. 순서만 바꿔도 CE 1등이 29~32% query에서 바뀐다.
- 원인(추정): TTA가 고치는 CE의 순서 민감 오류를 하이브리드 점수(가중치 2)가 이미 대부분 바로잡고 있다. 두 개선이 같은 오류를 겨냥해 겹친다. 검증 안 함.
- 결정: 채점 시간 4배라 쓰지 않음.

### F22. 후보를 깊게 할수록 CE 혼자 하락 — 원인 추정
- 결과(self-training 최종 CE): 후보 30/50/100에서 CE 혼자 0.653 / 0.6465 / 0.6395, 최종은 0.695 / 0.698 / 0.700.
- 원인(추정): 깊이 들어갈수록 CE가 학습 때 못 본 종류의 오답이 늘어난다(학습 오답은 top-30에서만 뽑음). 하이브리드 가중치가 이를 눌러 최종은 소폭 오른다.

### F23. DeBERTa-v3-base CE — 원인 추정 (2026-12-11, AWS 2차 실행)
- 시도: CE의 뼈대 모델을 `bert-base-uncased`에서 `microsoft/deberta-v3-base`로 교체. 나머지는 `pilot_b`와 같음(train 4,000, 1 epoch, 리뷰 묶음, 학습률 2e-5).
- 결과(val R@10):

  | | CE 혼자 | CE+하이브리드 | CE 혼자, ≤450 / 450~700 / >700 token |
  |---|---|---|---|
  | bert (`pilot_b`) | 0.6605 | 0.6945 | 0.620 / 0.694 / 0.763 |
  | DeBERTa-base | 0.6355 | 0.6890 | 0.608 / 0.653 / 0.711 |

- 관찰(확인): 학습 loss가 1,000 step 중 앞 500 step 동안 찍기 수준(ln 8 = 2.08)에 머물렀다. 그 뒤 빠르게 내려가 끝에는 bert와 비슷했다(1.63 vs 1.66). bert는 100 step부터 내려갔다.
- 원인(추정):
  1. 실제로 배운 기간이 약 절반(500 step)이었다. 끝의 학습 loss가 비슷해도, 짧게 배운 모델이 val에서 덜 일반화된 것으로 보인다.
  2. 출발이 늦은 이유: 새로 붙인 점수층과 RTD(대체 token 판별)로 사전학습된 표현이 맞춰지는 데 시간이 걸렸을 수 있다. 학습률 2e-5와 warmup 100 step이 DeBERTa에 맞지 않았을 수도 있다. 둘 다 검증 안 함.
  3. 긴 query에서 차이가 가장 크다(>700: −5.2%p). 묶음 점수를 logsumexp로 합칠 때 DeBERTa의 묶음별 점수 척도가 덜 맞춰져 있을 수 있다. 묶음별 점수를 저장하지 않아 검증 안 함.
- 결정: bert-base 유지(사용자 확정, 2026-12-11). 3.5배 느리고, 고치려면 학습률·warmup 실험이 더 필요하다. large는 같은 이유로 시작 직후 중지했다.
- 보고서: "DeBERTa-v3-base did not beat BERT-base as the reranker in our 1-epoch pilot (CE alone 0.636 vs 0.661): its loss stayed at chance (ln 8) for half of the run before it started learning, and it was 3.5x slower. Within our GPU budget we kept BERT-base."

---

## 보고서 4장 case study 후보 (실제 query 예시는 나중에 뽑기)
- **성공**: 긴 query(>700 token)에서 이어붙이기 CE는 놓치고 묶음 CE가 맞힌 사례(F14). `outputs/ab/`의 a·b 점수로 뽑을 수 있다.
- **실패 1 (같은 category 안 혼동)**: 정답과 같은 leaf의 대체 상품이 1등인 사례(F5). 예: 같은 시트의 King / California King 같은 변형.
- **실패 2 (리뷰 속 속성이 상품 규격이 아님)**: "6개 중 2개" 같은 숫자 때문에 다른 규격 상품이 올라온 사례(F11).
- **실패 3 (train 상품 밀어내기/끌어올리기)**: train 리뷰 점수 때문에 다른 train 상품이 정답을 밀어낸 사례(F6). val로는 정답 확인이 어려워 Kaggle 쪽 설명으로만 쓸 수 있다.
- 필요한 것: 최종 방법의 val top-10 예측 저장 파일에서 위 유형별로 1~2개씩 뽑는 스크립트(나중에).
