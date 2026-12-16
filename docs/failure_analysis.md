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
| F13 | 인기 상품 억제(dual softmax) | val +0.85%p로 접었으나 **test 기준으로 다시 하니 Kaggle +2.3%p** | 확인 (재평가) | 3 ablation, 분석 사례 |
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
| F24 | bi-encoder 리뷰별 인코딩 후 평균(`mean`) | dense R@10 −7%p, 하이브리드 R@30 −1.9%p | 추정 | 2 Training (리뷰 5개 사용법) |
| F25 | bi-encoder 리뷰별 점수를 logsumexp로 합침(`review_lse`) | dense R@10 −11.8%p, 하이브리드 R@30 −3.8%p | 추정 | 2 Training (리뷰 5개 사용법) |
| F26 | bi-encoder 리뷰 묶음(`chunks`) | 전체는 concat과 비슷(하이브리드 R@30 −0.8%p), 긴 query +3.4 / 중간 −4.5 | 추정 | 2 Training, 3 ablation |
| F27 | bi-encoder 길이 한도 늘리기 (query 512, 상품 512) | 하이브리드 기준 변화 없음 (±0.4%p) | 추정 | 3 ablation |
| F28 | bi-encoder 리뷰 순서 섞기 + 빼기 (`concat_aug`) | 하이브리드 R@30 −0.25%p, 길이별 이득 없음 | 추정 | 2 Training (augmentation) |
| F29 | bi-encoder 큰 묶음(`chunks_c510`) | dense는 가장 좋음(R@100 +2.4), 하이브리드는 ±0.3%p | 추정 | 3 ablation |
| F30 | 후보 단계에 train 리뷰 매칭 추가 (실행 전 상한 분석으로 기각) | 최대 +0.4%p | 확인 (상한) | 3 ablation / 분석 방법 |
| F31 | bi-encoder BM25 오답 빼기(`_inb`), 순서 섞기(`_shuf`) | inb: dense 최고인데 하이브리드 R@30 −4.5%p / shuf: 변화 없음 | 확인 (구조) | 2 Training (hard negative의 역할) |
| F32 | 리뷰를 자르지 않는 bi-encoder(`ft_bert_c510`) 전체 학습 → CE까지 | dense +1.35%p, 최종 R@10 0.6965 vs 0.6970 (같음) | 추정 | 3 ablation (설계 선택 근거) |
| F33 | CE 리뷰 순서 섞기 (2 epoch, 빼기 없음) | 최종 +0.05%p, CE 혼자 0 | 추정 | 2 Training (augmentation) |
| F34 | 순서 섞기로 학습한 CE의 TTA | depth 30 +0.4~0.6%p, depth 100 +0.05~0.35%p | 추정 | 3 ablation |
| F35 | CE 앙상블 (teacher + 예전 이어붙이기 CE) | 파일럿 규모 +1.0~1.3%p → 실제 teacher에서는 0~+0.6%p | 일부 확인 | 3 ablation |
| F36 | late interaction(ColBERT식) 재정렬 | 혼자 0.54~0.57 (CE 0.67), CE+하이브리드에 더해 0~+0.4%p | 추정 | 3 ablation (모델 계열 비교) |
| F37 | 정답이 train 상품인 query를 먼저 골라내기 | 가장 좋은 통계도 분리 0.20 (완벽 약 0.36) | 일부 확인 | 1 Method (두 경우 규칙의 설계 이유) |
| F38 | 두 경우 규칙에서 train 쪽 온도 따로 두기 | Kaggle +0.02~0.08%p (오차 안) | 추정 | 3 ablation |
| F39 | bert-large CE (파일럿) | CE 혼자 +2.2%p, 하이브리드와 합치면 +0.9%p (구간이 0 포함), 비용 3~4배 | 일부 확인 | 3 ablation (모델 크기) |
| F40 | 기존 bi-encoder로 리뷰↔리뷰 매칭 (두 경우 규칙의 train 쪽 점수) | dense만 −0.74%p, BM25 + dense +0.26%p (오차 안) | 일부 확인 | 3 ablation |
| F41 | 리뷰↔리뷰 전용 bi-encoder (`rm_base`) | held-out R@1 0.39까지 학습되지만 실제 매칭 지표는 BM25와 같음 (+9.55 대 +9.6%p) | 일부 확인 | 3 ablation |
| F42 | 시간·helpful_vote를 더해 "기억 있는 query" 가려내기 | val 95% 기준 25~36% → 45~48%, 여전히 절반 | 확인 | 1 Method (확률로 섞는 이유) |
| F43 | catalog 시기 예측을 MLP, BERT, 평균으로 바꾸기 | 예측 R² 0.48 → 0.57, Kaggle은 0.865~0.870으로 그대로 | 일부 확인 | 3 ablation |
| F44 | 아직 안 쓴 정보 찾기 (ID·순서, 리뷰 순서, 시간 방향, catalog → 표·길이·별점 prior, train 정답 비율 올리기) | 새 신호 없음. val 0.8345~0.8375 (기준 0.8370), 비율 올리기는 −3.4~−8.5%p | 확인 | 3 ablation / 4 case study (남은 오류의 성격) |
| F45 | 1차 검색에 시기 정보 더하기, 후보 깊이 늘리기 (상한 분석) | R@100 +0.6~0.8%p, 최종은 Kaggle +0.1 / 깊이 200~300은 +0.3~0.6%p가 상한 | 확인 (상한) | 3 ablation / 분석 방법 |
| F46 | val + 인기 상품 억제 숫자 (평가 방법의 치우침) | 0.8370으로 보고한 값이 깨끗하게 재면 0.7865. val 쪽 억제 효과는 0 | 확인 | 3 Results (val 표 작성 기준), 분석 사례 |
| F47 | 하이브리드 점수를 더하는 방식 8가지 | 억제 전 val 0.7855~0.7940 (기준 0.7910) | 확인 | 3 ablation |
| F48 | roberta-base CE (앙상블 짝 후보) | 학습 loss가 2,000 step 내내 찍기 수준(2.08), CE 혼자 0.2865 | 일부 확인 | 3 ablation (모델 선택) |
| F49 | 수업의 aspect-enhanced 검색(구절 옮겨 주기) | CE + 하이브리드 +0.2~1.4, train 상품을 뺀 순위에서는 0.8100~0.8205 (기준 0.8170) | 일부 확인 | 3 ablation (category·aspect 정보) |
| F50 | 상품 그래프로 점수 고치기 (퍼뜨리기, 학습한 GNN, category 연결) | val +0.15~+1.55, Kaggle +0.11 / −0.13 / −0.12. 균형을 고정하면 val +0.25~0.35 | 확인 (원인 일부 추정) | 3 ablation / 분석 사례 (val의 한계) |
| F51 | aspect를 함께 맞히는 bi-encoder (multi-task) | 하이브리드 R@100 0.9160 → 0.9130 (비중 0.1), 0.9110 (비중 0.5); dense R@10 −1.1 / −3.7 | 확인 (원인 일부 추정) | 3 ablation (category·aspect 정보) |
| F52 | category로 이은 상품 그래프 위의 GNN (수업 15의 Pinterest 방식) | 후보 그래프 0.8170 → 0.8155, catalog 전체 그래프의 하이브리드 R@100 0.9380 → 최고 0.9425 (train 아닌 상품끼리는 0.9705 → 0.9690) | 확인 (원인 일부 추정) | 3 ablation (category·그래프 정보) |
| F53 | CE 위에 후보끼리 보는 attention 층을 얹어 함께 학습 (GNN + CE 한 모델) | CE + 하이브리드 0.7015 → 0.6985 (−0.30 [−1.25, +0.65]); CE 단독 0.6670 → 0.6670 | 확인 (원인 일부 추정) | 3 ablation (그래프 정보) |
| F54 | MS MARCO reranker(MiniLM-L12-v2, electra-base)에서 시작한 CE | CE + 하이브리드 0.7015 → 0.6955 / 0.7070; 기준과 앙상블 +0.50 / +0.85 (통과 기준 +1.0) | 확인 (원인 추정) | 3 ablation (모델 선택) |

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
- 추가 확인 (2026-12-12, `src/probes/two_case_probe.py`, teacher CE 깊이 100):
  - 최종 점수에 더하는 지금 규칙(+1.0)은 정답이 train 상품이 아닌 query의 R@10을 0.7260 → 0.6705로 낮춘다(val). test top-10의 평균 5.2자리가 train 상품이다.
  - 반대로 train 상품을 후보에서 빼면 0.7260 → 0.8010이다. train 상품은 리뷰 점수가 없어도 강한 오답으로 많이 올라온다.
  - Kaggle 이득이 +0.7%p뿐이었던 이유: 정답이 train 상품인 query의 이득과 나머지 query의 손해(−5.5%p)가 서로 지운다(Kaggle 점수에서 역산한 추정).
  - 대안으로 두 경우를 나눠 순위 매기는 규칙을 만들었다(D19, Kaggle 확인 전).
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

### F13. 인기 상품 억제(inverted softmax) — val로 잘못 기각했다가 재평가로 채택 (12-10 → 12-11)
- 12-10: val + test 후보를 묶어 val로 쟀더니 +0.85%p(0.7085), 잡음 범위라 접었다.
- 12-11 재평가: test에서 1등 상품이 다른 test query의 1등과 겹치는 비율이 **44.5%**였다(train 리뷰 점수를 더한 뒤. 더하기 전 25.3%, val 3.1%). train 정답 2만 개가 모두 다른 상품이므로 test도 그렇다면 겹치는 1등의 대부분은 틀린 것이다(가정).
- test query 전체를 묶어 inverted softmax를 적용: τ=2, λ=0.5에서 Kaggle **0.73270 → 0.75556(+2.3%p)**. λ를 더 키우면(1.0) 다시 0.741로 떨어진다.
- 왜 val로는 안 보였나(확인된 구조): val은 2,000개라 val끼리 같은 상품을 1등으로 고르는 일이 드물다(3.1%). 효과는 query가 많을수록(19,858개) 커지는 "test 집합 전체의 성질"이라 val로 잴 수 없다.
- 교훈: val이 test의 축소판이 아닌 성질(집합 크기에 따라 달라지는 효과)은 val로 기각하면 안 된다. 기각 전에 test 쪽 통계(1등 겹침 비율)를 먼저 봤어야 했다.
- 보고서: "Hubness reduction looked useless on validation (+0.85) and was first dropped, but 44.5% of test queries shared their top-1 item with another test query. Applying inverted softmax over the 19,858 test queries gave +2.3 points on Kaggle. The effect grows with the number of queries, so a 2,000-query validation set cannot show it." 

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

- **추가 (2026-12-11 AWS 3차)**: 상위 1~10등 오답을 3개로 줄이고 제목이 정답과 절반 이상 겹치는 후보를 오답에서 빼자(`hn3f2`, 2 epoch) CE 혼자 +1.05%p, 최종 +0.6%p(0.7025 vs 0.6965)로 방향이 바뀌었다. 잡음 경계라 확인은 아니지만, 변형 상품이 "가짜 오답"이 된다는 추정과 맞는다.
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

### F24. bi-encoder `mean` 방식 (리뷰별 벡터 평균) — 원인 추정 (2026-12-11, 노트북)
- 시도: 리뷰 5개를 하나씩 따로 인코딩(각 256 token)하고 벡터를 평균. 잘림이 거의 없다(리뷰의 93%가 256 안에 들어감).
- 결과(train 4,000, 3 epoch, val R@10/R@30/R@100):

  | | dense 혼자 | 하이브리드 (a=0.3) |
  |---|---|---|
  | `concat` (기준, 384 token에서 자름) | 0.4215 / 0.6055 / 0.790 | 0.6125 / 0.7845 / 0.913 |
  | `mean` | 0.3510 / 0.5380 / 0.7505 | 0.5920 / 0.7655 / 0.9105 |

- 관찰(확인): 잘림을 없앴는데도 dense R@10이 7%p 낮다. 하이브리드에서는 차이가 줄지만(R@30 −1.9%p) 여전히 낮다.
- 원인(추정):
  1. 이어붙이면 모델이 리뷰 사이를 함께 본다(attention). 한 리뷰의 "it"이 다른 리뷰의 상품 이름을 가리키는 식의 정보가 합쳐진다. 따로 인코딩하면 짧은 리뷰("Great product!")는 상품 정보가 거의 없는 벡터가 되고, 평균하면 좋은 리뷰의 신호가 묽어진다.
  2. BM25에서 이어붙이기가 리뷰별 합산보다 나았던 것(F12)과 같은 방향이다.
- 보고서: "Encoding reviews one by one and averaging (no truncation) was 7 points worse in dense R@10 than encoding the concatenated reviews cut at 384 tokens: cross-review attention matters more than the lost tail, and short generic reviews dilute the average."

### F25. bi-encoder `review_lse` 방식 (리뷰별 점수의 logsumexp) — 원인 추정 (2026-12-11, 노트북)
- 시도: 리뷰를 하나씩 인코딩(256 token)하고, 상품마다 리뷰별 cosine 점수 5개를 τ·(logsumexp(s/τ) − log n), τ=0.05로 합침. "상품 이름을 말한 리뷰 하나"가 query를 이끌게 하려는 의도.
- 결과(train 4,000, 3 epoch, val R@10/R@30/R@100):

  | | dense 혼자 | 하이브리드 (최적 a) |
  |---|---|---|
  | `concat` (기준) | 0.4215 / 0.6055 / 0.790 | 0.6125 / 0.7845 / 0.913 (a=0.3) |
  | `mean` | 0.3510 / 0.5380 / 0.7505 | 0.5920 / 0.7655 / 0.9105 (a=0.3) |
  | `review_lse` | 0.3035 / 0.4680 / 0.6915 | 0.5545 / 0.7465 / 0.8970 (a=0.3) |

- 관찰(확인): 세 방식 중 가장 낮다. 평균(`mean`)보다도 dense R@10이 4.8%p 낮다.
- 원인(추정):
  1. **여러 번 비교하는 효과**: 최댓값에 가까운 합치기는 "5개 리뷰 중 하나라도 강하게 맞는 상품"을 올린다. 상품이 5만 개라서, 짧고 일반적인 리뷰 하나("great for kids")와 우연히 잘 맞는 오답 상품이 많이 생긴다. 리뷰 5개로 검색을 5번 해서 합치는 것과 비슷해, 오답이 들어올 기회가 5배가 된다. 평균은 이런 우연한 일치를 다른 리뷰가 눌러 준다.
  2. 리뷰를 따로 인코딩하므로 리뷰 사이를 함께 보는 정보도 잃는다(F24와 같음).
  3. BM25에서도 리뷰별 검색 후 합치기가 이어붙이기보다 나빴고, 최댓값 성격이 강한 RRF가 가장 나빴다(F12). 같은 방향이다.
- CE의 리뷰 묶음 방식(F14)에서 logsumexp가 효과가 있었던 것과 다른 이유(추정): CE는 하이브리드가 이미 고른 후보 30개 안에서만 비교해서 우연한 일치가 들어올 여지가 작다. bi-encoder는 5만 개 전체에서 고른다.
- 보고서: "Pooling per-review scores with a soft max hurt most (dense R@10 0.30 vs 0.42 for concatenation): over 50k items, any one generic review finds spurious strong matches, so a max-like pooling admits more false positives. The same pooling works inside the cross-encoder, where it only compares 30 pre-selected candidates."

### F26. bi-encoder `chunks` 방식 — 전체 이득 없음, 길이별로 엇갈림 (2026-12-11, 노트북)
- 시도: CE에서 +4%p를 낸 리뷰 묶음 방식(리뷰를 통째로 ≤320 token 묶음에, 묶음 점수를 logsumexp로)을 bi-encoder에 적용.
- 결과: dense R@10 0.4085(concat 0.4215), 하이브리드 R@10/R@30/R@100 0.604/0.7765/0.913(concat 0.6125/0.7845/0.913). 전체로는 잡음 범위 안에서 약간 낮다.
- 길이별 dense R@10(확인): ≤384 token 0.422(concat 0.432), 384~700 **0.393(concat 0.438, −4.5)**, >700 **0.394(concat 0.360, +3.4)**.
- 원인(추정):
  - 긴 query(>700)에서는 concat이 리뷰의 절반 가까이를 잘라서, 다 읽는 chunks가 이긴다. CE와 같은 이유다(F14).
  - 중간 길이(384~700)에서는 concat이 384 token 한 덩어리로 대부분을 함께 본다. chunks는 이것을 320 token 이하 묶음 2개로 쪼개서, 묶음 사이를 함께 못 보고 묶음 점수 합치기의 잡음(F25)이 생긴다.
  - CE에서는 중간 길이에서도 chunks가 이겼다. CE의 concat은 리뷰와 상품을 512 안에 같이 넣어 리뷰 자리가 더 좁았고(리뷰 54%만 들어감), 후보 30개 안에서만 비교해 합치기 잡음이 작다(추정).
- 다음 시험(제안): 묶음을 크게 해서(510 token) 510 이하 query는 한 덩어리로 두기(`chunks_c510`), concat 한도를 512로 늘리기(`concat_q512`).
- 보고서: "Chunking helps the bi-encoder only on long queries (>700 tokens: +3.4 R@10) and hurts mid-length ones (−4.5), where concatenation still sees most of the text in one piece; overall it is a wash."

### F27. bi-encoder 길이 한도 늘리기 (`concat_q512`, `concat_p512`) — 이득 없음 (2026-12-11, 노트북)
- 시도: concat 방식은 그대로 두고 (a) query 한도 384 → 512(잘리는 query 47% → 31%), (b) 상품 한도 256 → 512(잘리는 상품 53.6% → 10.6%). 한 번에 하나씩.
- 결과(val, dense R@10 / 하이브리드 R@10 / R@30 / R@100):
  - 기준 `concat`: 0.4215 / 0.6125 / 0.7845 / 0.913
  - `concat_q512`: 0.4340 / 0.6130 / 0.7815 / 0.913
  - `concat_p512`: 0.4165 / 0.6155 / 0.7880 / 0.913 (학습·채점 30분, 기준 18분)
- 잡음 측정(확인): 384 token 이하 query는 q512와 기준의 모델 입력이 완전히 같은데도 dense R@10이 0.432 → 0.442로 1.0%p 달랐다. 다시 학습할 때마다 생기는 흔들림이 약 1%p라는 직접 증거다. q512의 384~700 구간 +1.9%p, >700 +1.1%p도 이 흔들림과 비슷한 크기다.
- 원인(추정):
  - query 512: dense는 조금 오르지만(모든 길이 구간에서 같은 방향), BM25와 섞으면 사라진다. 잘린 뒤쪽 리뷰의 단어를 BM25가 이미 보고 있어서 두 신호가 겹친다.
  - 상품 512: 상품 글의 앞부분(제목, 앞쪽 features)에 신호가 몰려 있다. BM25에서 상품 글을 앞 200단어로 잘라도 점수가 같았던 것(two_axis_probe)과 같은 결과다.
- 보고서: "Raising the bi-encoder length limits (query 384→512, item 256→512) changed the hybrid recall by less than 0.4 points. Queries that fit in 384 tokens, whose input is identical in both runs, moved by 1.0 point, which measures the retraining noise: the gains are within it. BM25 already covers the words in the truncated tail."

### F28. bi-encoder 리뷰 augmentation (`concat_aug`) — 이득 없음 (2026-12-11, 노트북)
- 시도: concat(384)에서 학습 때마다 리뷰 순서를 섞고, 30% 확률로 리뷰 하나를 뺀다. 매번 다른 리뷰가 잘려서 3 epoch 동안 모든 리뷰가 학습에 쓰이게 하려는 의도(D8).
- 결과: dense R@10 0.4170(기준 0.4215), 하이브리드 R@10/R@30/R@100 0.6080/0.7820/0.910(기준 0.6125/0.7845/0.913). 길이별 dense R@10: ≤384 0.434(0.432), 384~700 0.422(0.438), >700 0.357(0.360). 잘림이 있는 긴 query에서도 오르지 않았다.
- 원인(추정):
  1. 평가 때는 원래 순서 그대로 앞 384 token만 본다. 학습 때 뒤쪽 리뷰를 보여 줘도, 평가 입력에서 잘린 리뷰는 여전히 안 보인다. augmentation은 모델을 순서에 덜 민감하게 만들 뿐, 평가 때 잘리는 정보를 되살리지 못한다.
  2. 빼기(30%)는 학습 query의 정보를 줄인다. train 4,000개·3 epoch에서는 다양성 이득보다 정보 손실이 컸을 수 있다.
  3. CE에서도 같은 augmentation이 1 epoch에서 이득이 없었다(F19). 두 모델에서 같은 결과다.
- 보고서: "Shuffling the review order and dropping one review during training did not help the bi-encoder either (hybrid R@30 0.782 vs 0.785): at test time the same tail is still cut, so seeing it in training does not bring it back."

### F29. bi-encoder 큰 묶음 (`chunks_c510`) — dense는 개선, 하이브리드에서 사라짐 (2026-12-11, 노트북)
- 시도: 묶음 크기 320 → 510. 510 token 이하 query는 한 덩어리(= concat 512), 더 긴 query만 나눈다. F26에서 chunks가 긴 query에서만 이기고 중간 길이에서 졌던 것을 고치려는 의도.
- 결과: dense R@10/R@30/R@100 0.4255/0.6130/0.814(concat 0.4215/0.6055/0.790). 길이별 dense R@10: ≤384 0.430(0.432), 384~700 0.427(0.438), **>700 0.409(0.360, +4.9)**. 의도대로 중간 길이 손해 없이 긴 query 이득을 얻었다. 하이브리드 R@10/R@30/R@100은 0.6145/0.7850/0.916(concat 0.6125/0.7845/0.913)으로 차이가 없다.
- 원인(추정): dense가 새로 찾은 정답(긴 query의 뒤쪽 리뷰에 있던 단서)은 BM25가 이미 찾고 있던 것과 겹친다. BM25는 길이 제한 없이 모든 리뷰 단어를 본다. 그래서 하이브리드로 합치면 이득이 사라진다. 2차의 다른 길이 실험(F27)과 같은 결과다.
- 결론: 1·2차 7가지 변형 모두 하이브리드 기준으로 concat을 1%p 넘게 이기지 못했다. bi-encoder는 지금 모델을 유지한다.
- 보고서: "Larger chunks (≤510 tokens) gave the best dense retriever (R@100 0.814 vs 0.790, +4.9 R@10 on queries over 700 tokens) but no gain after fusion with BM25 (R@100 0.916 vs 0.913): what the dense model recovers from the truncated tail is what BM25, which reads every word, already finds. The weak spot of each component is covered by the other, so improving one alone does not move the hybrid."

### F30. 후보 단계에 train 리뷰 매칭 추가 — 상한 분석으로 기각 (2026-12-11, CPU)
- 아이디어: train 리뷰 점수가 지금은 하이브리드 top-100 안에서만 쓰이므로, 리뷰 매칭 top-k를 후보에 합집합으로 더하면 top-100 밖의 train 상품 정답을 살릴 수 있다.
- 실행 전 상한 측정(확인): 리뷰↔리뷰 BM25로 "뚜렷한 매칭"(1등과 2등 차이가 val 분포의 90% 분위수 초과)을 센다. val 정답은 train 상품이 아니므로 val의 매칭은 모두 가짜이고, 이것이 기준선이다.
  - test의 뚜렷한 매칭 17.4% 중 11.0%는 **이미 하이브리드 top-10 안**이다.
  - top-100 밖인 뚜렷한 매칭은 test 1.09%, val(가짜) 0.65%. 차이는 약 87 query(0.44%)다.
  - 이 87개가 전부 진짜 정답이고 모두 top-10에 들어가도 R@10은 최대 +0.4%p다. 기준을 엄격하게 하면(99% 분위수) 약 9 query다.
- 결론: 시도하지 않는다. 리뷰 매칭이 강한 query는 이미 지금 후보가 잡고 있다.
- 한계: BM25 매칭만 셌다. dense 리뷰↔리뷰 매칭은 다른 query를 찾을 수 있으나 측정하지 않았다.
- 보고서(분석 방법의 예): "Before building it, we bounded the gain of adding review-memory candidates: clear memory matches on test exceed the val null by only ~87 queries outside the hybrid top-100 (0.44%), and most clear matches are already in the top-10, so the change could add at most 0.4 points."

### F31. bi-encoder에서 BM25 오답을 빼면 dense는 좋아지고 하이브리드는 나빠진다 (2026-12-11, 노트북)
- 시도: `chunks_c510`에서 (a) BM25 어려운 오답 3개를 빼고 batch 안 오답만 쓰기(`_inb`), (b) 리뷰 순서 섞기(`_shuf`, 빼기 없음).
- 결과(dense R@10/R@30/R@100 | 하이브리드 R@10/R@30/R@100):
  - 기준 c510: 0.4255/0.6130/0.814 | 0.6145/0.7850/0.916
  - `_inb`: **0.4370/0.6370/0.835** | 0.5755/0.7400/0.896 (dense는 오늘 최고, 하이브리드는 R@30 −4.5%p)
  - `_shuf`: 0.4340/0.6015/0.807 | 0.6165/0.7850/0.9145 (변화 없음)
- 원인(구조로 확인): BM25 오답은 "BM25가 헷갈리는 상품"을 dense가 구별하도록 가르친다. 그래서 dense가 BM25와 다른 실수를 하게 되고, 섞었을 때 서로 보완된다. BM25 오답을 빼면 dense 자체는 더 좋아지지만 BM25가 이미 찾는 것을 같이 찾게 되어, 섞어도 얻는 게 적다. 11-29 전체 학습에서 in-batch 모델이 val dense는 더 좋았던 것(0.5555 vs 0.5190)과 같은 현상이다. 그때는 하이브리드로 비교하지 않아서 몰랐다.
- 교훈: 하이브리드의 한 부품은 혼자 점수가 아니라 다른 부품과의 보완성으로 골라야 한다.
- 보고서: "Dropping the BM25 hard negatives gave the best dense retriever (R@100 0.835 vs 0.814) but the worst hybrid (R@30 0.740 vs 0.785): hard negatives mined from BM25 teach the dense model to separate exactly the items BM25 confuses, which is what makes the two complementary."

### F32. 리뷰를 자르지 않는 bi-encoder는 최종 점수를 바꾸지 않는다 (2026-12-11, AWS) — 그래도 채택
- 시도: bi-encoder를 리뷰 묶음 ≤510(`chunks`, `--c_budget 510`)으로 train 전체 학습(`ft_bert_c510`, `run_bi_c510.sh`). 예전 모델은 리뷰 5개를 이어 붙여 384 token에서 잘랐다.
- 결과(val 2,000):
  - dense R@10: 0.5325 (예전 0.519, +1.35%p). 다만 epoch 2에서 정점 후 하락(0.5265, 0.5065)해 조기 종료.
  - 하이브리드 R@1/10/30/50/100: 0.300/0.664/0.819/0.8815/0.9355 vs 예전 0.309/0.6625/0.8115/0.8725/0.938.
  - 같은 CE(2 epoch, train 4,000, top-30) 뒤 최고 R@10: **0.6965 (새) vs 0.6970 (예전)**. CE 혼자 0.6555 vs 0.6600.
- 원인(추정, 따로 검증 안 함):
  1. CE가 이미 리뷰를 묶음으로 나눠 뒤쪽 리뷰까지 읽는다. bi-encoder가 뒤쪽 리뷰를 더 읽어도 최종 순위를 정하는 CE에는 새 정보가 없다.
  2. 후보 단계 이득이 작다(R@30 +0.75%p). CE가 그중 일부만 top-10으로 올린다.
  3. 하이브리드의 BM25(30%)는 원래 리뷰를 자르지 않는다. dense 이득이 BM25와 섞일 때 사라지는 패턴(F27~F29)이 최종 점수까지 이어졌다.
- 결정: 정확도가 같으므로 bi-encoder와 CE 모두 리뷰를 자르지 않는 일관된 설계로 채택(사용자 결정, D10). 성능 향상으로 쓰지 않는다.
- 보고서: "A bi-encoder that reads every review (chunks of up to 510 tokens) improved dense recall (R@10 0.533 vs 0.519) but left the final accuracy unchanged after reranking (0.6965 vs 0.6970 in a 2-epoch pilot): the cross-encoder already reads all reviews and BM25 never truncates them. We keep it because it makes the whole pipeline truncation-free at equal accuracy."

### F33. CE 리뷰 순서 섞기는 2 epoch에서도 효과가 없다 (2026-12-11, AWS)
- 시도: F19(1 epoch, 섞기 + 빼기)에서 "query를 한 번만 보면 섞기가 의미 없다"는 추정에 따라, 2 epoch·섞기만(빼기 없음)으로 다시 비교(`ep2_c510_shuf2` vs `ep2_c510_b2`, 같은 후보 `hybrid_c510`).
- 결과: CE 혼자 R@10 0.6555 vs 0.6555, CE+하이브리드 0.6970 vs 0.6965. CE 혼자 R@1만 0.328 vs 0.310(+1.8%p, 채점 지표 아님).
- 원인(추정, 검증 안 함):
  1. 2 epoch에서도 과적합이 아직 없다. 학습 loss는 1.24~1.31에서 멈췄고, 같은 query를 두 번 보는 정도로는 "다른 순서로 보여 주기"의 정규화 효과가 필요 없다.
  2. 리뷰 묶음 입력은 이미 리뷰를 거의 다 읽는다(약 91%). 이어붙이기와 달리 순서를 바꿔도 새로 보이는 리뷰가 거의 없다.
- 남은 가설(사용자 제안): epoch을 늘려 과적합이 생기면 섞기가 효과를 낼 수 있다. bi-encoder 전체 학습은 epoch 2 이후 val이 떨어졌다(0.5325 → 0.5065). CE 4 epoch 비교로 확인할 수 있다.
- 보고서: "Shuffling the review order did not help the cross-encoder at 1 or 2 epochs (0.6970 vs 0.6965): with review chunks almost every review is already read, and two passes over 4,000 queries do not overfit yet."

### F34. 순서 섞기로 학습한 CE에서도 TTA는 depth 100에서 거의 효과가 없다 (2026-12-12, 노트북)
- 시도: 최종 CE 레시피(hybrid_c510, 묶음 320, hn3f, 순서 섞기)를 train 4,000개·2 epoch로 작게 학습한 뒤, val에서 리뷰 순서 여러 개로 채점해 CE 점수를 평균(`src/probes/tta_shuf_local.sh`). 예전 TTA(F 표 pilot_b)는 고정 순서로 학습한 모델이었다.
- 결과(확인): depth 30에서는 순서 2~6개 평균이 원래 순서보다 +0.4~0.6점(0.7015 → 0.7055~0.7075). 그러나 실제 최종 설정인 depth 100에서는 순서 하나 0.7060~0.7090(평균 0.7075), 2개 평균 0.7110, 3개 평균 0.7080으로 +0.05~+0.35점에 그쳤고 순서 수를 늘려도 일관되게 오르지 않았다.
- 순서를 바꾸면 CE 1위가 27~32% query에서 바뀐다(확인). 섞어서 학습해도 모델이 순서에 둔감해지지 않았다.
- 원인(추정, 검증 안 함): depth 100에서는 하이브리드 가중치가 커서(w 1~2) CE 점수의 순서 잡음이 최종 순위에 덜 반영된다. TTA가 줄이는 오류를 하이브리드 점수가 이미 상당 부분 덮는다(F 표 pilot_b 해석과 같은 방향).
- 결정(사용자, 2026-12-12 16시): 그래도 최종 제출은 순서 2개 평균으로 낸다. 순서 앙상블이라 private leaderboard에서 더 안정적일 수 있다는 판단(추정). `run_tta.sh`(pass 0 재사용, 1회 추가 채점)로 AWS에서 실행한다. 참고로 Claude는 비용 대비 이득이 작다고 보았다: test depth 100 채점 1회가 L4에서 약 4시간이라, 순서 하나 추가에 +4시간·약 $5.4를 쓰고 val 오차 범위 안의 이득만 기대된다.
- 보고서: "Averaging the cross-encoder over several review orders (test-time augmentation) gave +0.4 at depth 30 but only +0.05 to +0.35 at depth 100, the depth used in the final system, while each extra order costs one more full test pass (~4 GPU hours); it was not used."

### F35. CE 앙상블: 파일럿에서는 이득, 실제 teacher에서는 거의 사라짐 (2026-12-12, CPU)
- 시도: 기존 val 점수 파일만으로 CE 여러 개의 점수를 z-평균한 뒤 하이브리드와 합쳤다(새 학습 없음). 비교는 2,000 query의 짝지은 bootstrap.
- 결과(확인):
  - 파일럿 규모(train 4,000개 묶음 CE 기준 0.6945): 같은 레시피 변형 3개 평균 +0.75%p(구간이 0 포함), 예전 이어붙이기 CE(`rerank_bert`, train 전체)와 평균 **+1.25%p**(구간 +0.20 ~ +2.30). 두 CE의 1등은 61% query에서 다르다(같은 레시피끼리는 39~41%).
  - 실제 teacher(val 0.7160 / 0.7195 / 0.7260, 깊이 30 / 50 / 100): `rerank_bert`를 더하면 −0.05 / +0.40 / +0.05%p, pseudo label로 학습한 `st_final`을 더하면 +0.55 / +1.05 / +0.60%p. 깊이 50의 `st_final`만 구간이 0을 넘는다.
  - teacher와 그 pseudo label로 다시 학습한 CE의 평균은 이득이 0이었다(0.6940 vs 0.6950).
- 원인:
  - (확인) "보는 방식이 다른" 모델끼리만 이득이 난다. 같은 레시피 반복이나 스승-제자 쌍은 틀리는 곳이 겹친다.
  - (추정) 짝이 약할수록 이득이 준다. 파일럿에서는 두 CE가 비슷한 수준(0.6945 / 0.6920)이었지만, teacher(0.716~0.726)는 예전 CE(0.692~0.700)보다 2~3%p 강하다.
  - (추정) 예전 CE는 예전 후보를 채점해서 새 top-100의 30%(`rerank_bert`)·81%(`st_final`)만 덮는다. 없는 자리는 최저점으로 채웠다.
- 결정: clean 버전에는 넣지 않는다. final 버전에 `st_final`을 넣을지는 val로 정할 수 없고 Kaggle 제출로만 알 수 있다(사용자 결정 전).
- 보고서: "Averaging two cross-encoders with different input views (truncated concatenation vs. review chunks) gained +1.25 points at pilot scale, but next to the full-size teacher the older, weaker model added nothing (+0.05 at depth 100): ensemble gains need partners of similar strength, not just different errors."
- 출처: `experiments.md` "Ensembles of cross-encoders".

### F36. late interaction(ColBERT식) 재정렬 — 파일럿에서 기각 (2026-12-12, 노트북)
- 시도: bi-encoder와 CE 사이의 세 번째 모델 계열. 리뷰와 상품을 따로 인코딩하되 token마다 벡터를 남기고, 리뷰 token별로 가장 잘 맞는 상품 token의 유사도를 (학습된 가중치로) 평균한다(`src/colbert.py`). test 채점이 몇 분이고 리뷰를 자르지 않는다는 점이 장점이었다. CE 파일럿과 같은 예산(train 4,000개, 3 epoch, 후보 `hybrid_c510`). 통과 기준은 실행 전에 "CE + 하이브리드에 더해 +1%p"로 정했다.
- 결과(확인, val R@10):
  - 혼자(깊이 30): 리뷰별 인코딩 0.5425, 510 token 묶음 0.5695. 같은 예산의 CE는 0.6660, 하이브리드는 0.6640.
  - 하이브리드에 더하면 0.6705(+0.65%p).
  - CE 파일럿 + 하이브리드(0.7025)에 더하면 0.7025 / 0.7065(+0.00 / +0.40%p), teacher + 하이브리드(0.7260, 깊이 100)에 더하면 0.7295 / 0.7280(+0.35 / +0.20%p). 모두 구간이 0을 포함한다.
- 원인(추정, 검증 안 함):
  1. 너무 약하다. CE와 1등이 약 80% query에서 다를 만큼 다르게 보지만, 혼자 점수가 10~12%p 낮아 보탤 것이 없다(F35와 같은 패턴).
  2. 학습 데이터가 적다. 임베딩 공간을 처음부터 배워야 하는 방식(bi-encoder, late interaction)은 4,000 query로는 덜 익는다. bi-encoder도 4,000개에서 dense 0.42, 18,000개에서 0.53이었다. CE는 BERT의 문장쌍 사전학습(NSP) 덕에 같은 예산에서 빨리 배운다.
  3. 질문 쪽이 길고 잡음이 많다. ColBERT는 짧은 질문(약 32 token)용 설계인데, 여기는 리뷰 5개(중앙값 370 token)이고 대부분의 token은 상품을 가리키지 않는다. token 가중치를 학습하게 했지만 이 예산에서는 부족했다.
  4. 리뷰를 따로 인코딩하면 더 나쁘다(묶음 대비 −2.7%p). bi-encoder의 F24~F26과 같은 방향이다.
- 하지 않은 것: train 전체 학습(AWS 약 2시간). bi-encoder처럼 +8~10%p 오르더라도 CE 혼자보다 낮을 것으로 보여, 남은 GPU 시간을 쓰지 않는다.
- 결정: 기각. 코드와 결과는 ablation용으로 남긴다.
- 보고서: "A late-interaction (ColBERT-style) reranker trained on the same 4,000 queries reached R@10 0.57 on its own against 0.67 for the cross-encoder and added nothing on top of cross-encoder + hybrid (+0.0 to +0.4, within noise). Token-level matching from long, noisy review sets needs more training data than the cross-encoder, which starts from BERT's sentence-pair pretraining."
- 출처: `experiments.md` "Late interaction (ColBERT-style) reranker, pilot".

### F37. 정답이 train 상품인 query를 먼저 골라내기(분류 후 따로 처리) — 분리가 절반만 됨 (2026-12-12, CPU)
- 배경: test 정답의 약 40%(추정)는 train 상품이다. 그런 query만 골라 리뷰 매칭을 쓰고 나머지는 train 상품을 후보에서 빼면, val 기준 상한이 0.7260 → 0.8010이다(F6의 12-12 추가 항목).
- 시도: 라벨 없이 볼 수 있는 통계 10개로 두 종류 query가 갈리는지 쟀다(`src/probes/memory_gate_probe.py`). val 정답은 train 상품이 아니므로 val 분포가 "정답이 train 상품이 아닌 query"의 기준선이다. test 분포와 val 분포의 최대 차이가 클수록 잘 갈리는 통계다. 완벽하면 차이가 train 상품 정답 비율(약 0.36)과 같아진다.
- 결과(확인):
  - 리뷰 매칭 1등의 z 점수 0.124, 1·2등 차이 0.091, 리뷰 매칭 1등이 기존 top-10 안인지 0.131.
  - 가장 좋은 통계("리뷰 점수를 더한 train 상품 최고점 − 나머지 상품 최고점", 가중치 1.0)도 0.200이다. 완벽한 분리의 절반 남짓이다.
- 원인:
  - (추정) 같은 상품이라도 구매자가 다르면 단어가 덜 겹친다(F6). 리뷰 매칭이 뚜렷한 query는 일부뿐이고, 나머지는 우연한 매칭과 구별되지 않는다.
  - (확인) val이 정확한 기준선이 아니다. 후보 100개 중 train 상품 수가 val은 평균 44.3개, test는 34.5개로 다르다(통계 `n_mem`의 차이 −0.291). 그래서 val로 정한 문턱을 test에 그대로 쓸 수 없다.
- 결론: query를 한쪽으로 확정해 보내지 않는다. 잘못 보내면 그 query는 0점이 되기 때문이다. 대신 top-10 자리를 두 경우에 나눠 주는 규칙을 쓴다(D19).
- 보고서: "A hard router (decide per query whether the answer is a train item) was not usable: the best label-free statistic separates the two query types only about half as well as a perfect one (test-val gap 0.20 against ~0.36), so we split the ten places between the two cases instead."
- 출처: `experiments.md` "Two-case ranking with the review memory, prototype".

### F38. 두 경우 규칙에서 train 쪽 온도를 따로 두기 — 효과 없음 (2026-12-12, CPU + Kaggle)
- 배경: 두 경우 규칙(p=0.5, w=0.5)에서 test 1등이 train 상품인 query가 69.9%였다. 리뷰 점수 없는 모델의 45.9%, 추정 비율 40~45%보다 훨씬 높아서 train 쪽 1등이 과하게 평가된다고 봤다.
- 시도: train 쪽 softmax 온도만 1.2 → 1.6 / 2.0으로 올렸다. 1등이 train 상품인 비율은 0.70 → 0.49(억제 포함 시 0.62 → 0.45 / 0.32)로 내려갔다.
- 결과(확인, Kaggle): 억제 없음 0.77359 → 0.77379, 억제 있음 0.78547 → 0.78618 / 0.78628. 차이 +0.02~0.08%p로 오차(±0.4%p) 안이다.
- 원인(추정): Recall@10은 top-10 안의 순서에 반응하지 않는다. 온도는 주로 1등 자리를 바꾸고, top-10에 들어가는 train 상품 수는 억제를 얹으면 4.2~4.6개로 거의 같다.
- 결론: 온도는 하나로 둔다(더 단순함). 1등 자리가 치우친 것은 이 평가 지표에서는 문제가 되지 않는다.
- 보고서: "Calibrating the two lists separately changed which list wins rank 1 (train items at rank 1: 70% → 32%) but not Recall@10 (+0.1), since the metric ignores the order inside the top ten."

### F39. bert-large cross-encoder — 혼자는 이기지만 합치면 절반 넘게 사라지고, 비용이 예산을 넘음 (2026-12-12, 노트북)
- 시도: 모델만 `bert-large-uncased`(336M)로 바꾸고 나머지는 bert-base 파일럿(`tta_shuf`)과 똑같이 했다(train 4,000개, 2 epoch, 후보 `hybrid_c510` top-30). 통과 기준은 실행 전에 "합친 점수 +1%p 이상"으로 정했다.
- 결과(확인, val R@10, 같은 후보에서 paired bootstrap):
  - CE 혼자: 0.6670 → 0.6890 (+2.20 [+0.80, +3.60]).
  - CE + 하이브리드: 0.7015 → 0.7105 (+0.90 [−0.20, +1.95]). 기준에 조금 못 미치고 구간이 0을 포함한다.
  - base와 large를 함께 쓰면 0.7115 (+1.00 [+0.10, +1.90]).
- 원인:
  - (확인) 큰 모델은 실제로 더 잘 맞힌다. 혼자 점수의 이득은 오차 밖이다.
  - (추정) 합치면 줄어드는 이유는 다른 재정렬 개선과 같다(F22, F32, F35). 큰 모델이 새로 맞히는 query의 상당수는 하이브리드 점수가 이미 도와주던 query다.
- 비용(추정): 노트북에서 step당 4배 느렸다. L4에서 전체 학습 약 11시간 + 깊이 100 채점 약 17시간(깊이 30이면 약 5시간). 남은 예산은 약 12시간이다.
- 결정: 전체 학습은 하지 않는다. 기대 이득(+1%p 안팎)이 비용에 비해 작고, 지금 병목은 재정렬 모델이 아니라 train 리뷰 매칭이다(D19).
- 보고서: "bert-large improved the cross-encoder alone by 2.2 points at pilot scale, but only 0.9 (within noise) after fusion with the hybrid score, at 3-4 times the compute; we kept bert-base."
- 출처: `experiments.md` "bert-large-uncased cross-encoder, pilot".

### F40. 검색용 bi-encoder를 리뷰↔리뷰 매칭에 그대로 쓰기 — BM25보다 못함 (2026-12-12, 노트북 + Kaggle)
- 배경: 두 경우 규칙의 병목은 train 쪽에서 맞는 상품을 위로 올리는 리뷰 매칭의 정확도다(D19). BM25는 단어가 같아야 잡으므로, 뜻으로 비교하는 dense 매칭이 더 나을 것으로 기대했다(D13).
- 시도: 로컬에 있는 검색용 bi-encoder(`ft_bert_listwise_neg3_ep8`, 리뷰 → 상품 설명으로 학습)로 test query의 리뷰 묶음과 train 상품의 리뷰 묶음을 각각 벡터로 만들고 cosine을 쟀다(`src/probes/review_dense_probe.py`).
- 결과(확인):
  - 라벨 없는 품질 지표("매칭 1등 == 모델 1등"의 test − val 차이): BM25 +9.6%p, dense +8.1%p. 우연 수준(val)은 dense가 더 높다(4.1% 대 3.1%).
  - Kaggle(teacher, 억제 포함): BM25만 0.78185, dense만 0.77449(−0.74%p), BM25 + dense 0.78446(+0.26%p, 오차 안).
- 원인(추정): 이 모델은 리뷰를 "상품 설명과 가까운 곳"에 놓도록 학습됐다. 그래서 같은 종류의 상품 리뷰끼리는 다 가깝게 나오고, "바로 그 상품"을 가르는 세부(특정 결함, 사용 상황)는 벡터 하나에 남지 않는다. BM25는 드문 단어가 겹치면 바로 잡는다.
- 원인 후보 추가 (사용자 지적, 2026-12-12 22:20, 검증 안 함): 이 bi-encoder는 리뷰 5개를 이어붙여 384 token까지만 읽는다. 리뷰 묶음의 중앙값이 370 token이라 절반 가까운 묶음이 양쪽 모두 뒤쪽 리뷰가 잘린 채 비교됐다. BM25는 전부 읽는다. dense가 BM25보다 못한 것에는 모델 한계와 잘림이 섞여 있다.
- 추가 결과 (2026-12-12 22:21): final CE 기준 BM25 + dense는 0.78970 (BM25만 0.78547, +0.42%p). 두 CE 모두에서 같은 방향(+0.26 / +0.42)이지만 각각 오차 한 칸 정도다.
- 잘림 검증 (사용자 요청, 2026-12-12 22:51, 확인): 리뷰를 382 token 이하 묶음으로 나눠 잘리지 않게 인코딩했다(세트당 평균 1.8묶음). 라벨 없는 지표는 +8.1 → +8.9~9.7%p로 올라 BM25(+9.6)와 비슷해졌다. 그러나 Kaggle(BM25 + dense)은 이어붙이기와 같다: teacher 0.78446 → 0.78587 / 0.78628, final CE 0.78970 → 0.78930. 묶음 쌍을 합치는 방식(최고 쌍, LSE, 전부 평균)도 차이가 없다. 즉 잘림은 dense가 약한 주된 이유가 아니다. 남는 설명은 모델이 리뷰끼리 비교하도록 학습되지 않았다는 것이다(추정).
- BM25 + dense는 여섯 번 제출 모두 BM25만보다 높았다(+0.26~0.44%p). dense 혼자는 약해도 BM25와 다른 것을 봐서 보탬이 된다.
- 라벨 없는 지표가 Kaggle 순서(BM25 > dense)를 미리 맞혔다. 다음 매칭 모델도 제출 전에 이 지표로 먼저 거른다.
- 다음: 리뷰끼리 비교하도록 따로 학습한 bi-encoder(리뷰 5개를 둘로 쪼갠 쌍). 사용자 결정 대기.
- 보고서: "Reusing the retrieval bi-encoder for review-to-review matching was worse than BM25 (-0.7 points): trained to place reviews near item descriptions, it groups reviews by product type rather than by product."
- 출처: `experiments.md` "Dense review-to-review score on the train side".

---

### F41. 리뷰↔리뷰 전용 bi-encoder — 학습은 되지만 실제 매칭은 BM25와 같음 (2026-12-13 00시 02분, 노트북)
- 배경: 검색용 bi-encoder는 리뷰를 상품 설명 쪽으로 보내도록 학습돼서 리뷰끼리의 매칭에는 BM25보다 못했다(F40). 리뷰끼리 비교하도록 직접 학습하면 나아질 것으로 기대했다(D21).
- 시도: train 상품의 리뷰 5개를 2개 + 3개로 쪼갠 쌍으로 bert-base-uncased를 3 epoch 학습했다(`src/review_match.py`, 갈래 `rm_base`, 43분).
- 결과(확인):
  - 학습 과제는 잘 풀린다: 남겨 둔 상품 2,000개에서 조각이 짝을 찾는 R@1이 0.068 → 0.393, R@10이 0.211 → 0.746.
  - 실제 과제의 라벨 없는 지표("매칭 1등 == 모델 1등"의 test − val)는 +9.55%p다. BM25 +9.6, 검색용 bi-encoder +8.9와 같은 수준이다.
  - 시간 점수를 심판으로 쓴 지표(글 점수가 고른 train 후보의 시간 점수가 양수인 비율, test − val)도 +0.162로 기존 dense +0.156, BM25만 +0.158과 구별되지 않는다.
- 원인(추정): 한 묶음의 리뷰 5개를 쪼갠 두 조각과, 서로 다른 묶음(train 5개와 test 5개)은 닮은 정도가 다르다. F8에서 글 기반 흉내 실험이 실제로 옮겨지지 않았던 것과 같은 현상이다. 학습 과제가 실제 과제보다 쉬워서, 모델이 배운 것이 실제 짝을 가르는 데는 BM25 이상을 주지 못한다.
- 검증 안 한 것: 왜 조각끼리가 더 닮았는지(같은 시기에 쓰인 리뷰끼리 묶였는지 등). `rm_ft`(검색용 bi-encoder에서 시작) 결과는 아직 없다.
- 추가 결과 (2026-12-13 00시 35분, Kaggle): BM25 점수에 더하면 +0.27~0.29%p다(m2e 0.85627 → 0.85899 / 0.85920). 혼자서는 BM25를 못 넘지만 합치면 보탬이 된다는 점은 F40과 같다. 다른 두 변화와 합친 m4a가 0.86554다(D26).
- `rm_ft` 결과 (2026-12-13 00시 59분): held-out R@1 0.424, 라벨 없는 지표 +10.1%p(rank-1) / +10.8%p(top-10). `rm_base`, BM25와 같은 수준이다. 출발점을 바꿔도 결론은 같다.
- 참고: `rm_ft`의 학습 전 값(= 검색용 bi-encoder 그대로)이 이미 held-out R@1 0.377이다. 전용 학습이 이 과제에서 더한 것은 0.377 → 0.39~0.42 정도다.
- 보고서: "A bi-encoder trained to match two halves of an item's review set learns its task (held-out R@1 0.39) but is no better than BM25 at matching test reviews to train reviews."

### F42. 시간과 helpful_vote를 더해도 "기억 있는 query"는 절반만 가려진다 (2026-12-13 00시 05분, CPU)
- 배경: 정답이 train 상품인 query를 가려낼 수 있으면, 그 query에는 train 후보만, 나머지에는 train 아닌 후보만 주면 된다(F37). 글 매칭만으로는 20%p 분리(완벽 36%p)에 그쳤다. 시간 점수가 강한 신호였으므로 다시 시도했다.
- 시도: query마다 "train 후보들의 증거가 얼마나 강한가"를 재는 통계량 여섯 가지를 만들고, val(기억 있는 query가 없음)의 95번째 백분위수를 기준으로 test에서 몇 %가 그 위에 있는지 셌다(`src/probes/memory_separability_probe.py`).
- 결과(확인): 글만 쓰면 기억 있는 query의 25~36%, 글 + 시간 + helpful_vote를 쓰면 45~48%가 기준 위에 있다. 가장 좋은 통계량은 "모델 사전확률로 가중한 증거의 합"이다.
- 원인(확인): 시간은 후보를 줄일 뿐 하나로 찍지 못한다. 2개 대 3개 리뷰로 18,000개 상품 중에서 찾으면 중앙 순위가 약 1,100등이다. 후보 100개 안에 train 상품이 35~45개 있으니, 그중 몇 개는 우연히 같은 시기다.
- 그래서: 딱 자르는 대신 query마다 확률 p_q를 추정해 두 줄을 섞는다(D24의 gate). val에서 0.7940 → 0.8395(기억 없는 쪽). 기억 있는 쪽의 손익은 Kaggle 확인 대기.
- 보고서: "Timestamps cannot identify memory queries outright (45-48% at 5% false positives), so the two lists are mixed with a per-query probability instead of a hard switch."

### F43. catalog 시기 예측 모델을 더 좋게 바꾸기 — 예측은 좋아져도 점수는 그대로 (2026-12-13 01시 38분, 노트북 + Kaggle)
- 배경: train 아닌 후보의 시기 점수는 catalog 글로 리뷰 시기를 맞히는 ridge 회귀에서 나온다(R² 0.46~0.48). 이 단계가 +0.9%p를 줬으므로 예측이 더 정확하면 더 오를 것으로 기대했다(사용자 제안: MLP, BERT, 섞기).
- 시도(`src/probes/cat_time_models.py`): 같은 TF-IDF 위의 MLP, `bert-base-uncased` fine-tuning 회귀, 그리고 예측값의 평균.
- 결과(확인):
  - 예측 정확도(val 상품): ridge R² 0.484, MLP 0.479, BERT 0.525, BERT + ridge 0.565.
  - val 순위(train 상품 제외): ridge 0.8110 → BERT 계열 0.8150~0.8210.
  - Kaggle(최고 설정에 넣어 8개 제출): 0.86514~0.86987. ridge를 쓴 m5a 0.86927과 같다.
- 원인(추정): 오차 표준편차가 2.35년에서 2.16년으로 줄어도, 상품들의 시기가 퍼진 정도(3.3년)에 비하면 여전히 거칠다. 시기 점수가 순위를 바꾸는 경우는 예측이 크게 어긋난 후보를 밀어내는 때인데, 그런 후보는 ridge로도 이미 걸러진다. 남은 오차를 조금 줄여도 10등 안팎의 순서는 거의 그대로다.
- 확인된 것 하나: 같은 ridge라도 오차 분포를 구하는 방식(5-fold 대 val 상품)에 따라 0.86927 대 0.86806으로 0.1%p가 움직인다. 모델 간 차이가 이 크기 안에 있다.
- 검증 안 한 것: 왜 val에서는 +0.5~0.9%p로 보였는지. val 상품의 오차로 분포를 만들고 같은 val query로 잰 것이 조금 유리했을 수 있다.
- 결론: ridge로 둔다. GPU 단계를 늘리지 않는다.
- 보고서: "A better time regressor (fine-tuned BERT, R2 0.57 vs 0.48 for ridge) did not change the leaderboard score: the prior only needs to rule out items of a clearly different era."

### F44. 아직 안 쓴 정보 찾기 — 새 신호 없음 (2026-12-13 11시 14분, CPU)
- 배경: 1등(0.907)과의 차이 3.7%p를 설명할 "아직 안 쓴 정보"가 있는지 확인했다(사용자 질문).
- 시도와 결과(확인):
  - ID와 파일 순서(`src/probes/unused_structure_probe.py`): `item_id`는 `I00000`~`I49999`로 익명화돼 있고, catalog 위치·train 줄 순서와 리뷰 시기·category의 상관이 0이다(상관 −0.013, 이웃 상품의 같은 category 비율 0.5%로 무작위와 같음).
  - 한 instance 안의 리뷰 순서: 시간순 정렬 비율 0.8%(우연 0.83%), 길이순도 우연 수준. 무작위로 섞여 있다.
  - test query와 맞춰진 train 상품의 시간 방향: test 리뷰가 더 늦을 확률 0.494. 한쪽이 항상 앞서거나 뒤서는 구조가 없다. 같은 timestamp나 같은 리뷰 글도 0건이다.
  - catalog 글 → 리뷰의 다른 특징(helpful_vote, 길이, 별점, verified)을 ridge로 맞혀 시기 prior처럼 쓰기(`src/probes/loss_breakdown_probe.py`): 예측 R² 0.16 / 0.23 / 0.07 / 0.08, val 0.8370 → 0.8345~0.8375. 이득 없음.
  - "정답이 train 상품인 query 비율"을 0.5 / 0.6 / 0.7로 올려 가정(`src/probes/prior_hub_variants.py`, `m8a`~`m8c`): val 0.8370 → 0.8030 / 0.7775 / 0.7520. 제출하지 않았다.
  - 인기 상품 억제 설정: τ 1.2 val 0.7985, 3회 반복(Sinkhorn식) 0.7625, λ 0.75 val 0.8385(`m8e`). `m8e`만 제출했고 Kaggle 0.86816으로 기준(0.86927)과 같다(오차 안).
- 함께 확인된 것:
  - 정답이 train 상품인 query 비율은 지금 가정(약 0.40)과 맞는다. val 분포의 아래쪽 절반 어디에서 재도 test 비율이 val의 0.59~0.66배로 일정하다. 이는 train 분할 기준 0.37~0.41, 전체 기준 0.41~0.45에 해당한다.
  - val(정답이 train 상품이 아닌 쪽)의 손실 위치: 정답 1등 41.8%, 2~10등 42.0%, 11~30등 8.6%, 31등 이하 1.3%, 후보 100개 밖 6.5%.
  - query별 p가 완벽하면 val 0.8370 → 0.8610이다(+2.4%p).
  - 리뷰가 짧은 query가 가장 약하다. 단어 수 하위 25%는 R@10 0.787(후보 안 0.914), 상위 25%는 0.881(후보 안 0.970).
- 원인(추정): 남은 오류는 "숨은 구조를 못 쓴 것"이 아니라 정보가 적은 query에서 비슷한 상품끼리 구별하지 못하는 것이다. catalog 글이 리뷰의 표·길이·별점을 거의 설명하지 못해서(R² 0.07~0.23) 시기처럼 prior로 쓸 수 없다.
- 보고서: "We looked for further unused structure (identifier order, order of the reviews, direction of time gaps, catalog-based priors for votes, length and rating) and found none; the remaining errors are short review sets whose text does not separate near-substitutes."

### F45. 1차 검색에 다른 정보를 더해 "후보 100개 밖"을 줄이기 — 상한 분석으로 보류 (2026-12-13 11시 38분, 노트북)
- 배경(사용자 제안): bi-encoder(1차 검색)에 다른 정보를 써서 정답이 100등 밖으로 밀리는 6.5%를 줄이자.
- 시도(`src/probes/first_stage_ceiling.py`): val 2,000개에서 50,000개 상품 전체 순위를 내고, 놓친 정답의 위치, 시기 prior를 1차 점수에 더했을 때의 변화, 후보 순위별로 정답이 최종 10등 안에 드는 비율을 쟀다.
- 결과(확인):
  - 놓친 124개의 52%는 101~200등, 36%는 201~500등에 있다. 하이브리드 R@100 0.938, R@200 0.9705, R@300 0.9825.
  - 시기 prior를 1차 점수에 더하면 R@100이 0.938 → 0.944~0.946(+0.6~0.8%p)이다.
  - 후보 목록에서 정답이 76~100등이면 최종 10등 안에 드는 비율이 29%, 51~75등이면 41%, 1~10등이면 98%다.
- 계산(추정, 실행 안 함): 새로 들어오는 정답은 목록 끝에 붙으므로 많아야 29%만 점수가 된다. 시기 prior는 0.7 × 0.29 = +0.2%p(Kaggle 약 +0.1), 후보를 200~300개로 늘리면 Kaggle +0.3~0.6%p가 상한이다.
- 원인: 후보에 들어오는 것과 10등 안에 드는 것은 다른 문제다. 1차 검색이 깊이 묻은 정답은 CE도 대체로 낮게 본다(둘 다 같은 글을 읽는다). catalog 글에서 뽑을 수 있는 다른 정보는 시기뿐이고(F44), category는 이미 맞고 있다(F5).
- 결정(제안): bi-encoder를 다시 학습하지 않는다. 하려면 재학습 없이 후보 깊이만 200으로 늘리는 쪽이 같은 효과를 더 싸게 낸다(CE 채점 1회 추가, AWS 약 4시간 추정).
- 보고서: "Deeper or better candidates have a low ceiling: a gold item at candidate rank 76-100 reaches the final top ten only 29% of the time, so recovering the 6.5% missed by the top-100 can add at most about half a point."

### F46. "val + 인기 상품 억제" 숫자가 약 5%p 부풀려져 있었다 — 원인 확인 (2026-12-13 11시 51분, CPU)
- 발견 경위: 사용자 질문("bi-encoder에서 높았던 후보가 끝에도 높은 건 하이브리드 점수를 더해서인가")을 확인하려고 하이브리드 가중치를 바꿨더니, 억제 전 val은 그대로인데 억제 후 val만 +1.3~1.8%p 올랐다. 억제의 τ를 키우면 0.8370 → 0.8735까지 올랐다. 너무 커서 의심했다.
- 원인(확인, `src/probes/hub_val_pool_probe.py`): 억제는 val query와 test query를 한데 묶어 계산한다. 이때 test query는 memory 20,000개(val 상품 포함)로 점수를 냈다. 그래서 val 정답 상품은 test query 쪽에서 "리뷰가 있는 상품"으로 취급되어 열 합(인기도)이 작게 나오고, 진짜 비-train 상품보다 덜 깎였다. val 정답만 유리해진 것이다.
- 확인 방법: test query를 train 분할 18,000개 memory로 점수 내서 묶으면(val 상품이 모든 query에게 비-train 상품) 같은 설정의 val이 0.8370 → **0.7865**다. 억제 없는 값은 0.7910이다. 즉 val(정답이 train 상품이 아닌 쪽)에서는 억제의 효과가 0이다.
- 영향:
  - 두 경우 규칙 이후 표의 "val (hub)" 열은 모두 약 5%p 높다. 억제 없는 val 열과 Kaggle 점수는 그대로 맞다.
  - 이 열로 내린 결정은 없다(설정은 전부 Kaggle로 골랐다). 다만 "train 아닌 쪽 0.84, train 쪽 0.91"이라는 추정(D30)은 틀렸다. train 아닌 쪽은 약 0.79이고, train 쪽은 0.95 이상이어야 Kaggle 0.869가 된다(역산, 추정).
  - 억제가 Kaggle에서 준 이득(+1.2~2.3%p)은 train 아닌 쪽이 아니라 train 쪽, 또는 두 쪽 사이의 균형 변화에서 온 것으로 보인다(추정, 검증 안 함).
- Kaggle 확인 (2026-12-13 12시 08분): 억제 λ 0 / 0.25 / 0.5 / 0.75 = 0.85204 / 0.86353 / 0.86927 / 0.86816. 억제는 지금 설정에서 +1.72%p이고 λ 0.5가 가장 높다. 깨끗한 val(0.7910 / 0.7960 / 0.7865 / 0.7730)은 이 순서를 보여 주지 못한다. val에는 정답이 train 상품인 query가 없기 때문이다.
- 교훈: 여러 query를 묶어 계산하는 단계는, 묶이는 상대가 val 정답을 어떻게 보는지까지 test와 같게 맞춰야 한다. "너무 좋은 숫자"가 나오면 먼저 평가 방법을 의심한다(F8, F13과 같은 계열).
- 보고서: val 표에는 억제 없는 값 또는 깨끗한 묶음의 값을 쓴다. 억제의 효과는 Kaggle 숫자로만 쓴다.

### F47. 하이브리드 점수를 더하는 방식 바꾸기 — 이득 없음 (2026-12-13 11시 51분, CPU)
- 배경: 후보 목록 뒤쪽(76~100등)의 정답이 최종 10등 안에 드는 비율이 29%뿐이다(F45). 하이브리드 점수를 더하기 때문인지 확인했다.
- 결과(확인, val, 후보 100개): 정답이 하이브리드 76~100등일 때 10등 안에 드는 비율은 CE 혼자 26%, CE + 하이브리드 5%다. 1~10등일 때는 84% → 96%다. 전체로는 0.6730 → 0.7345로 더하는 쪽이 +6.2%p다.
- 더하는 방식 8가지(가중치 0.5 / 1.5, 위·아래 자르기, 제곱근, 순위 로그, CE 혼자): 억제 전 val이 0.7855~0.7940으로 기준(0.7910)과 같고, CE 혼자만 0.7565로 낮다.
- 원인: 두 가지가 함께 있다. (확인) 하이브리드 점수를 더하면 뒤쪽 후보가 더 밀린다. (확인) 그런데 CE 혼자여도 뒤쪽 정답은 잘 못 올린다(84% → 26%). 두 모델이 같은 글을 읽어서 어려운 query가 겹친다(두 점수의 상관 0.45). 더하기를 약하게 하면 뒤쪽에서 얻는 만큼 앞쪽에서 잃는다.
- 보고서: "Adding the first-stage score helps on balance (+6.2): it costs deep candidates (0.26 -> 0.05 for gold items at hybrid rank 76-100) but confirms shallow ones (0.84 -> 0.96); no reweighting or clipping changed the total."

### F48. roberta-base CE를 앙상블 짝으로 — 학습이 시작되지 않음 (2026-12-13 13시 36분, 노트북)
- 배경: train 상품이 아닌 쪽(val 0.79)을 올리려면 글을 읽는 모델이 좋아져야 한다. CE 앙상블은 수준이 비슷하고 틀리는 곳이 다른 짝일 때만 이득이 났으므로(F35), 크기가 같은 다른 사전학습 모델로 CE를 하나 더 만들어 보기로 했다(사용자 승인). ELECTRA는 model card에 사전학습 데이터가 없어 학습 전에 뺐다(사용자 결정).
- 시도(`src/probes/backbone_local.sh`): bert-base 파일럿(`tta_shuf`)과 모델 이름만 다르게 `roberta-base`를 학습했다(train 4,000개, 2 epoch, val 상위 30개).
- 결과(확인): 학습 loss가 2,000 step 내내 2.08~2.11(찍기 수준 ln 8 = 2.08)이었다. CE 혼자 R@10 0.2865로 무작위(0.33)와 같다. bert-base는 0.6670이다.
- 원인을 가리려는 확인(각 400 step, 확인):
  - 가중치는 제대로 불러와졌다(load report에서 encoder는 정상, pooler만 새로 초기화).
  - 학습 안 된 pooler를 건너뛰고 [CLS]에 바로 점수층(`--raw_cls`): 400 step에 2.075. 그대로다.
  - 학습률 5e-5: 2.087. 둘 다: 2.122. 그대로다.
- 원인(추정, 검증 안 함): 문장 쌍 과제로 사전학습되지 않은 모델은 이 학습 방식에서 출발하지 못한다. 한 step에 query 4개, 정답 1개 + 어려운 오답 7개의 listwise loss라서, "리뷰와 상품이 맞는다"는 개념이 전혀 없는 상태에서는 신호가 너무 약하다. DeBERTa도 앞 500 step을 찍기 수준에서 보냈다(F23). BERT는 NSP로 학습된 pooler 덕에 100~200 step에 출발한다.
- 하지 않은 것: 쉬운 오답(무작위 상품)으로 먼저 학습시키는 단계, 훨씬 긴 학습. 둘 다 새 코드와 GPU 몇 시간이 들고 이득이 불확실하다.
- 결정(제안): 다른 backbone은 접는다. bert-base를 유지한다.
- 보고서: "RoBERTa-base and DeBERTa-v3-base did not start learning under our listwise recipe with hard negatives (loss at ln 8 for 2,000 and 500 steps), while BERT, whose pooler was pretrained on next-sentence prediction, started within 200 steps; we kept BERT."

### F49. 수업의 aspect-enhanced 검색(MADR, TaxoIndex)을 옮겨 보기 — 최종 순위에는 이득 없음 (2026-12-13 18시 08분, 노트북 CPU)

- 하려던 것: 수업자료 "Search 3" 끝의 방법을 우리 과제에 적용한다. 그 방법은 문서에 aspect(category, brand, 핵심 주제, 대표 구절)를 붙이고, 검색 모델이 아무 글에서나 그 aspect를 맞히도록 함께 학습시킨다(multi-task learning). query의 aspect는 "정답 문서의 aspect"를 라벨로 쓴다.
- 우리 데이터에서 aspect가 될 수 있는 것:
  - category: train 상품 20,000개에만 있다. 이미 쟀다(F5). 리뷰로 예측한 leaf는 +0.0, **정답 leaf를 알려줘도** 하이브리드 +1.25, 최종 +0.3이다. 틀린 상위 후보의 66.7%가 이미 정답과 같은 leaf다.
  - brand(store): 50,000개 상품에 23,549가지라서 분류 문제로 만들 수 없다. 리뷰에 store 이름이 나오는 query는 18%다.
  - 숫자·색·재질 같은 속성: 이미 쟀다(F11). +0.1~0.3, 잡음 수준이다.
  - 대표 구절(TaxoIndex의 indicative phrase): 이번에 쟀다.
- 한 일(`src/probes/aspect_bridge_probe.py`): 신경망 학습 없이 "라벨 옮겨 주기"로 구절 예측을 흉내 냈다. 상품의 구절 = title + store + features의 TF-IDF 1~2단어 묶음. query의 예측 구절 = 리뷰가 비슷한 train query들의 정답 상품 구절을 가중 평균한 것. 후보 점수 = 두 벡터의 내적. 16가지 설정.
- 결과(확인, val 2,000개, 억제 없음):
  - 혼자 쓰면 R@10 0.08~0.23, R@100 0.52~0.70이다. 하이브리드(0.6640)에 한참 못 미친다.
  - 하이브리드에 더하면 0.6600~0.6680(기준 0.6640). 변화 없다.
  - CE + 하이브리드에 더하면 0.7365~0.7485(기준 0.7345, 최대 +1.4). 단 "이웃의 정답 상품 자신"을 뺀 형태에서만 나온다.
  - train 상품을 뺀 순위에 더하면 0.8100~0.8205(기준 0.8170). 변화 없다(val 잡음 약 1%p 안).
  - 하이브리드 top-100이 놓친 129개 query 중 26~40%는 이 점수의 top-100에 정답이 있다.
- 원인(일부 확인): +1.4는 "비슷한 리뷰를 가진 train 상품 자신"이 점수를 못 받게 한 데서 나온다. 즉 train 후보를 내리는 효과다. train 상품을 뺀 순위에서 이득이 사라지는 것이 그 근거다. 두 경우 규칙이 이미 이 일을 하고 있으므로 최종 순위에 더할 것이 없다.
- 원인(추정): 리뷰 5개에는 category와 대략의 상품 종류가 이미 충분히 드러나 있다. 부족한 것은 같은 종류 안에서 변형(크기, 모델)을 가르는 정보인데, 주제·구절 수준의 aspect는 그보다 굵다. TaxoIndex가 겨냥한 "짧고 전문 용어가 다른 학술 query"와 상황이 반대다.
- 하지 않은 것: 두 경우 규칙 + gate 전체 안에서의 측정, test 파일, aspect 분류 head를 단 bi-encoder를 실제로 학습(GPU 몇 시간). 1차 검색 쪽 상한이 +0.3~0.6이라(F45) 학습해도 기대 이득이 그 안에 갇힌다.
- 결정(제안): 접는다. GPU 시간을 쓰지 않는다.
- 보고서: "Aspect-enhanced retrieval as covered in class (category, phrase aspects): the true leaf category of the answer adds only +0.3 to the final ranking, and transferred indicative phrases add nothing once train items are handled by the two-case rule; the remaining errors are between variants inside one category."

### F50. 상품 그래프로 점수 고치기(학습 없는 퍼뜨리기, 학습한 GNN, category 연결) — val에서는 오르지만 Kaggle에서는 그대로 (2026-12-13 22시 25분, CPU)

- 하려던 것: 수업의 GNN 아이디어를 넣을 자리를 찾는다(사용자 질문). 후보 100개를 노드로, 글이 비슷한 상품끼리를 연결로 두고 이웃의 점수로 자기 점수를 고친다.
- 한 일 세 가지:
  - 학습 없는 형태: meta + b·(이웃 20개 점수의 유사도 가중 평균). GNN 한 층에서 학습 가중치를 뺀 것이다.
  - 학습한 GNN: attention 2층. CE가 보지 않은 val query 1,660개로 5등분 교차 학습했다.
  - 연결 종류 바꾸기: 같은 store, 같은 (예측) leaf category, 같은 3단계 상위, 글 이웃을 leaf 안팎으로 나누기.
- 결과(확인, val, 억제 없음):
  - "train 상품을 뺀 순위"(0.8170)에서 학습 없는 형태 +1.20 [+0.40, +2.00], 학습한 GNN +0.55 [−0.35, +1.45], 그래프 없는 같은 신경망 +0.00.
  - 같은 store 연결 0, category 연결 −0.4~0. 글 이웃을 같은 leaf 안으로 제한하면 +0.75로, 제한하지 않은 것보다 낮다.
  - `m5a` 전체 과정 안에서 학습 없는 형태는 12개 설정 모두 +0.15~+1.00이었다.
- 결과(확인, Kaggle): `m12d` 0.87037 (+0.11), `m12e` 0.86796 (−0.13), `m12l` 0.86806 (−0.12). `m5a` 0.86927과 차이가 없다.
- 원인(확인): val 이득의 큰 부분이 "순위가 좋아져서"가 아니라 "train 상품이 top-10에서 밀려나서"였다.
  - 학습한 GNN의 보정값을 평균 0으로 맞춰 넣으면 +1.55인데, 이때 query별 p가 0.242 → 0.160으로 내려가고 top-10의 train 상품이 2.28 → 1.93개로 준다.
  - 두 목록의 균형을 그대로 둔 채 순서만 바꾸면 +0.25~+0.35 [−0.7, +1.25]로 줄어든다.
  - 순위 이득이 0인 "그래프 없는 신경망"도 같은 경로로 +0.55가 나온다.
  - val에는 정답이 train 상품인 query가 없어서, train 상품을 밀어내는 변화는 val에서 항상 이득으로 보인다(F46과 같은 함정).
- 원인(추정): 남은 순수한 순위 이득(+0.3~0.6)은 인기 상품 억제와 겹칠 수 있다. 억제 없는 쌍을 Kaggle에 내야 가를 수 있는데 내지 않았다.
- 원인(확인, category): 한 후보는 나머지 99개 중 평균 45.9개와 leaf가 같다. category 연결은 후보 절반을 서로 잇는 것이라 구별력이 없다. 글 유사도 그래프가 category를 이미 담고 있다.
- 학습한 GNN이 단순한 형태를 못 이긴 이유(추정): 학습 그래프가 약 1,300개뿐이다. train query는 CE가 이미 학습한 것이라 쓸 수 없고, 깨끗한 점수를 전부 얻으려면 CE를 k-fold로 다시 학습해야 한다(AWS 약 70시간, D34).
- 결정(제안): 접는다. `m13*` 파일은 제출하지 않았다.
- 교훈: val에서 무언가를 넣을 때는 "top-10의 train 상품 수"와 "평균 p"가 그대로인지 함께 본다. 변했다면 그 이득은 val만의 것이다.
- 보고서: "Propagating scores over an item-similarity graph (a parameter-free GNN layer) and a GNN trained on held-out validation queries raised validation Recall@10 by up to 1.6 points, but not the leaderboard score (+0.1 / −0.1): most of the validation gain came from pushing train items out of the top ten, which validation cannot penalise because it contains no query whose answer is a train item."

### F51. aspect를 함께 맞히도록 bi-encoder 학습(multi-task, 수업의 MTBERT·TaxoIndex 방식) — 이득 없음, 비중을 키우면 손해 (2026-12-13 22시 26분, 노트북)

- 하려던 것: F49의 값싼 근사 대신, 수업 방법 그대로 검색 학습에 aspect 분류를 붙여 학습해 본다(사용자 요청).
- 한 일: bi-encoder 파일럿(`bi_chunks_c510`, train 4,000개, 3 epoch)에 head 두 개를 붙였다. 주제 head는 taxonomy 노드 687개, 구절 head는 상품 대표 구절(어휘 30,000개, 상품당 15개)을 맞힌다. query의 라벨은 정답 상품의 aspect다. 통과 기준은 실행 전에 "하이브리드 R@100 0.9260 이상"으로 정했다.
- 결과(확인, val):
  - 비중 0.1: dense R@10 0.4255 → 0.4145, 하이브리드 R@10 / R@100 0.6145 / 0.9160 → 0.6030 / 0.9130. 파일럿 잡음(약 1%p) 안에서 이득 없음.
  - 비중 0.5: dense R@10 0.3885(−3.7), 하이브리드 0.5880 / 0.9110. 손해.
  - 예측한 구절로 만든 두 번째 점수는 혼자 R@10 0.049이고, 하이브리드에 더하면 내려가기만 한다.
- 원인(확인): head는 학습됐다. 리뷰에서 leaf category를 54~57% 맞히고, 정답 상품 구절의 24%를 상위 20개 안에 예측한다. 그런데 예측하는 구절이 "mug, coffee mug, ceramic", "pasta, pot, strainer", "opener, bottle opener"처럼 **상품 종류**다. 종류는 검색이 이미 찾는다. 어느 머그인지는 말해 주지 않는다.
- 원인(추정): 비중을 키우면 벡터가 "종류를 가르는 방향"으로 쏠려서 같은 종류 안의 구별이 오히려 흐려진다. F5(정답 category를 줘도 +0.3), F49, F50의 category 연결과 같은 이유다.
- 하지 않은 것: 주제 head만 / 구절 head만 따로, 전체 크기(18,000개) 학습, TaxoIndex의 backbone 고정 + 추가 모듈 구조 그대로.
- 결정(제안): 접는다.
- 보고서: "Training the bi-encoder to also predict the item's taxonomy nodes and indicative phrases (multi-aspect retrieval, TaxoIndex) did not improve retrieval at pilot scale (hybrid R@100 0.916 → 0.913) and hurt with a larger weight: the heads learn the product type (e.g. 'mug, coffee mug, ceramic'), which the retriever already finds, not the specific product."

### F52. category로 이은 상품 그래프 위에서 GNN 학습(수업 15의 Pinterest·PinSage 방식) — 이득 없음 (2026-12-14 01시 59분, 노트북)

- 하려던 것: 같은 category의 상품을 서로 이어진 것으로 보고 GNN을 학습한다(사용자 질문). F50에서는 category 연결을 학습 없이만, 학습한 GNN을 글 유사도 연결로만 해 봐서 이 조합이 비어 있었다.
- 한 일 1, 후보 그래프(`src/probes/gnn_category_probe.py`): F50의 학습 GNN(후보 100개 중 train 아닌 것, val 1,660개로 5-fold 교차 학습)에 "같은 leaf" 연결을 넣었다.
- 한 일 2, Pinterest 방식(`src/probes/pinsage_category_probe.py`): 상품 = pin, category = board. 고정한 bi-encoder 벡터 위에 층 하나를 두고, catalog 50,000개 전체에서 같은 leaf 평균, 같은 3단계 상위 평균, leaf 안 가까운 10개 평균을 섞는다. 학습 없는 형태와 학습한 형태(GraphSAGE 층, 차원별 가중치 층) 둘 다 쟀다. 통과 기준은 실행 전에 "하이브리드 R@100 +1.0, 그래프 없는 대조군보다 위"로 정했다.
- 결과(확인, val):
  - 후보 그래프: 기준 0.8170. 같은 leaf 연결 0.8155(−0.15 [−1.00, +0.70]), 글 이웃 0.8250, 글 이웃 + 같은 leaf 0.8245(글 이웃 대비 −0.05). 정답 상품에 진짜 leaf를 줘도 0.8180.
  - catalog 전체, 학습 없음: leaf 평균을 섞으면 하이브리드 R@100 0.9380 → 0.9445(+0.65 [+0.15, +1.15]). 그런데 train 아닌 상품끼리만 순위를 매기면 0.9705 → 0.9690이다. category 평균을 빼는 쪽은 크게 손해(0.9280~0.6070).
  - catalog 전체, 학습: 모든 설정·step 중 최고가 하이브리드 R@100 0.9425(+0.45 [−0.05, +1.00]), train 아닌 상품끼리는 0.9690. 통과 못 함.
  - dense만 보면 조금 오른다: 차원별 가중치 층 + category 그래프가 dense R@100 0.8555 → 0.8810(그래프 없는 같은 층 0.8650). category를 안 쓰는 "가까운 10개" 그래프도 0.8750으로 비슷하다.
- 원인(확인):
  - 이 단계에서 GNN이 손댈 수 있는 상품(train에 없는 상품)에는 진짜 category가 없다. 상품 글로 예측한 leaf(정확도 0.7755)를 쓴다. Pinterest의 board는 글에 없는 정보지만, 여기 category 연결은 글에서 나온 정보다. category 없는 글 이웃 그래프가 같은 결과를 내는 것이 그 증거다.
  - 전체 순위에서 보이는 +0.65는 train 상품(진짜 leaf를 가진 쪽)이 뒤로 밀려서 생긴다. val에는 train 상품이 정답인 query가 없어서 이득처럼 보인다(F46, F50과 같은 편향).
- 원인(추정): dense 혼자서는 오르는데 하이브리드는 그대로인 것은, 이웃 평균이 보태는 "어떤 종류의 상품인가"를 BM25가 이미 주기 때문이다. Pinterest는 "같은 주제의 pin 찾기"라 이웃끼리 비슷해지는 것이 목표지만, 우리 과제는 같은 category 안에서 정확한 상품 하나를 가르는 것이라 방향이 반대다(F5: 틀린 1등의 72%가 이미 정답과 같은 leaf).
- 중간에 고친 것: 첫 실행(학습률 1e-3, 50~200 step)은 그래프 없는 대조군부터 무너졌다(dense R@10 0.5180 → 0.1650). 정답 1,600개로 상품 쪽 층만 학습하면 "어느 상품이 정답인가"를 외운다. 학습률을 2e-4로 낮추고 이른 step과 가벼운 층을 넣어 다시 돌렸다. 첫 로그는 `outputs/ab/logs/pinsage_category_probe_lr1e-3.log`.
- 하지 않은 것: encoder와 그래프 층을 처음부터 함께 학습(TextGNN·GraphFormers 형태), CE 위에 후보끼리 보는 attention 층을 얹어 함께 학습(HLATR 형태). 사용자가 2026-12-14에 물었고 결정 대기(D39).
- 결정(제안): category 그래프 방향은 접는다.
- 보고서: "A GraphSAGE layer over an item-category graph (items of one leaf as neighbours, as in PinSage) on top of the frozen bi-encoder did not improve the candidate list (hybrid R@100 0.938 → 0.943, and 0.971 → 0.969 when ranked among non-train items only). Unlike Pinterest boards, the category of an unseen item must be predicted from its own text, so the edges carry no information beyond the content; a category-free nearest-neighbour graph gives the same result."
- 출처: `experiments.md` "A GNN over an item - category graph".

### F53. CE 위에 후보끼리 보는 attention 층을 얹어 함께 학습(GNN과 CE를 한 모델로) — 이득 없음 (2026-12-14 14시 15분, 노트북)

- 하려던 것: GNN과 CE를 이어 하나의 모델로 학습한다(사용자 질문, D39). F50·F52의 GNN은 val 1,660개로만 학습했다. 이번에는 train query로 BERT와 그래프 층을 처음부터 함께 학습한다.
- 한 일(`src/probes/rerank_listattn.py`, `src/probes/listattn_local.sh`): CE의 (리뷰 묶음, 상품) 쌍마다 나오는 [CLS] 벡터를 256차원으로 줄이고, 한 query의 후보들이 서로를 보는 self-attention 층 2개를 통과시킨 값을 CE 점수에 더한다. 후보를 모두 이은 그래프 위의 GAT와 같다. 층의 출력은 0에서 시작한다. 나머지 설정은 기준 파일럿(`tta_shuf` pass 0)과 같다(train 4,000개, 2 epoch, val top-30). 통과 기준은 실행 전에 CE + 하이브리드 0.7115 이상(+1.0)으로 정했다.
- 결과(확인, val R@10):
  - CE + 하이브리드 0.7015 → 0.6985(−0.30 [−1.25, +0.65]). CE 단독 0.6670 → 0.6670(+0.00 [−1.15, +1.15]). 통과 못 함.
  - 같은 모델에서 층의 항을 빼면 CE 단독 0.6605, CE + 하이브리드 0.7010이다. 층은 CE 단독에서 +0.65 [+0.05, +1.25]를 주지만, BERT 쪽 점수가 그만큼 낮아져 합은 기준과 같다.
  - R@1은 CE + 하이브리드에서 0.3640 → 0.3740(+1.00 [−0.05, +2.05])으로 노이즈 안이다.
- 원인(확인, `src/probes/listattn_listsize.py`로 저장한 층을 다시 적용):
  - 층은 다른 후보를 실제로 본다. 층이 더하는 값의 query 안 표준편차가 후보 30개를 함께 넣으면 0.50, 후보를 하나씩 따로 넣으면 0.06이다.
  - 그런데 그 값은 모델 자신의 쌍 점수를 따라간다(query 안 상관 0.87, 정답 상품에서 평균보다 +1.23). 이미 위에 있는 후보를 더 위로 미는 것이라 순위가 거의 바뀌지 않는다.
  - 학습 때 후보 8개, 채점 때 30개라는 차이는 원인이 아니다. 8개·15개씩 나눠 넣어도 CE + 하이브리드는 0.6970~0.7020으로 같다.
- 원인(추정): 후보 벡터에는 "이 리뷰와 이 상품이 맞는가"만 들어 있고, 경쟁 후보와 무엇이 다른지(변형·규격 차이)는 들어 있지 않다. 그래서 층이 후보끼리 비교해도 새 정보가 없다. 남은 오류는 리뷰에 그 차이가 적혀 있지 않은 경우가 많다(F5, D30).
- 한계: 4,000 query × 2 epoch 파일럿 하나, seed 하나다. 전체 학습(18,000 query)에서는 다를 수 있지만, 층을 뺀 점수와 넣은 점수가 CE + 하이브리드에서 같다는 점은 규모와 무관한 신호로 본다(추정).
- 실행 중 문제: 12시 20분~13시 57분에 GPU 전력이 약 42 W에서 약 19 W로 떨어져 2시간 8분이 걸렸다(예상 약 55분). 배터리 10%, 충전 3.8 W였다. 속도만 느려졌고 loss 곡선은 기준과 같다.
- 기준 CE와 앙상블(사용자 질문, 15시 48분, `src/probes/listattn_ensemble.py`): CE + 하이브리드 0.7015 → 0.7055(+0.40 [−0.25, +1.10]). 기준 모델을 리뷰 순서만 바꿔 한 번 더 채점해 평균한 것(0.7055)과 같고, 층의 값을 뺀 같은 모델과 앙상블한 것(0.7075)보다 높지 않다. 앙상블 이득은 "모델 하나 더"에서 오고 층에서 오지 않는다(확인). 도메인 사전학습 CE와 앙상블하면 0.7110(+0.95 [+0.10, +1.80])이다.
- 결정(제안): 접는다. 최종 후보는 `m5a` 그대로.
- 보고서: "A self-attention layer over the candidates of a query, trained jointly with the cross-encoder (equivalent to a GAT on the complete candidate graph), did not help (pilot, val R@10 0.7015 → 0.6985). The layer does attend to the other candidates, but its output follows the pairwise score (within-query correlation 0.87) and leaves the order unchanged."
- 출처: `experiments.md` "Cross-encoder + self-attention over the candidates".

### F54. MS MARCO reranker checkpoint에서 시작한 CE(MiniLM-L12-v2, electra-base) — 통과 못 함 (2026-12-14 21시 25분, 노트북)

- 하려던 것: TA가 MS MARCO를 허용했으므로(D40), 검색용으로 이미 학습된 reranker에서 CE 학습을 시작하면 더 좋은 CE나 더 좋은 앙상블 짝이 되는지 본다(D41).
- 한 일(`src/probes/reranker_local.sh`, `src/rerank.py`는 그대로): `--init`만 `cross-encoder/ms-marco-MiniLM-L12-v2`, `cross-encoder/ms-marco-electra-base`로 바꿨다. 이미 학습된 점수층은 그대로 이어서 학습한다. 나머지는 기준 파일럿(`tta_shuf` pass 0)과 같다(train 4,000개, 2 epoch, val top-30). 통과 기준은 실행 전에 "CE + 하이브리드 0.7115 이상, 또는 기준 CE와 앙상블 +1.0 이상"으로 정했다.
- 결과(확인, val R@10, n=2,000, `python src/probes/reranker_compare.py`):
  - MiniLM: CE 단독 0.6670 → 0.6435(−2.35 [−4.00, −0.70]), CE + 하이브리드 0.7015 → 0.6955(−0.60 [−1.75, +0.55]). 기준과 앙상블 0.7065(+0.50 [−0.35, +1.35]).
  - electra-base: CE 단독 0.6805(+1.35 [−0.25, +2.85]), CE + 하이브리드 0.7070(+0.55 [−0.60, +1.70]). 기준과 앙상블 0.7100(+0.85 [−0.05, +1.70]).
  - 같은 크기의 대조 앙상블: 기준 + 도메인 사전학습 CE +0.95, 기준 + bert-large +0.75, 기준의 두 번째 리뷰 순서 +0.40. electra-base는 이들과 구별되지 않는다([기준 + electra] − [기준 + dapt] −0.10 [−1.00, +0.80]).
  - 세 모델 앙상블(기준 + dapt + large, 0.7155)에 더하면 electra −0.70 [−1.30, −0.15], MiniLM −0.10 [−0.75, +0.55].
- 확인된 것: 새 모델은 기준 CE와 많이 다르게 고른다(1등이 같은 query 비율 0.376, 0.401. dapt 0.535, large 0.464). 그런데도 앙상블 이득은 더 크지 않다. electra-base의 이득은 CE 단독에서만 보이고, 하이브리드 점수를 더하면 사라진다(세 모델 앙상블 위에서 CE 단독 +0.95 [+0.20, +1.70], 하이브리드 포함 −0.70).
- 원인(추정):
  - MS MARCO에서 배운 "질문과 문단의 관련성"은 하이브리드 점수(BM25 + bi-encoder)가 이미 주는 정보와 겹친다. 그래서 CE 단독으로는 오르고 합치면 남지 않는다.
  - 이 파일럿의 CE + 하이브리드는 앙상블을 어떻게 짜도 0.7065~0.7155에 모인다(단일 모델은 0.6955~0.7130). 남은 오답은 같은 category 안의 변형·규격 차이(F5, F11)이고, 웹 검색 데이터로는 배우기 어려운 구분이다.
  - MiniLM은 작아서(3,300만 parameter, 384차원) 긴 리뷰 묶음 입력을 4,000 query로 배우는 데 부족했다. 학습 loss가 끝까지 높았다(1.55. 기준 1.31~1.34, electra 1.29~1.35).
- 가리지 못한 것: electra-base는 사전학습 방식(ELECTRA)과 MS MARCO 학습이 함께 다르다. MS MARCO 학습이 없는 `google/electra-base-discriminator` 대조군은 돌리지 않았다. 따라서 CE 단독 +1.35가 MS MARCO 덕인지 ELECTRA 덕인지 모른다.
- 한계: 4,000 query × 2 epoch 파일럿, seed 하나, val top-30이다. 전체 학습(18,000 query, self-training 포함)에서는 차이가 더 줄어들 가능성이 높다(추정: in-domain 학습량이 많을수록 시작 모델의 영향이 작아짐).
- 결정(제안): MS MARCO reranker는 최종 방법에 넣지 않는다. 최종 후보는 `m5a` 그대로.
- 보고서: "Starting the cross-encoder from MS MARCO rerankers (MiniLM-L12-v2, ELECTRA-base) did not help after fusion with the first-stage score (pilot, val R@10 0.7015 → 0.6955 / 0.7070), and as ensemble partners they were not better than a second BERT cross-encoder."
- 출처: `experiments.md` "MS MARCO reranker checkpoints as the cross-encoder start".

### F55. 새 파이프라인 최종 파일의 설정 변형 — 이득 없음 (2026-12-16 11시 31분, 노트북 CPU)

- 하려던 것: `best_e5_dapt`(Kaggle 0.88588)의 결합 설정을 하나씩 바꿔 점수를 더 올린다. 설정은 BERT 파이프라인에서 정한 값을 그대로 가져온 것이라, 새 점수에 맞는 값이 따로 있을 수 있다고 봤다.
- 한 일(`src/probes/fuse_grid.py`): 리뷰 encoder 가중치 1.5 / 2.0, 시간 가중치 0.75, hubness lam 0.4 / 0.6, tau 3을 각각 제출했다.
- 결과(확인): 0.88609 / 0.88417 / 0.88568 / 0.88488 / 0.88659 / 0.88417. 기준 대비 −0.17 ~ +0.07.
- 확인된 것: val(hubness 포함)에서 가장 좋아 보인 tau 3(0.8890, 기준 0.8630)이 Kaggle에서는 −0.17이다. hubness를 넣은 val 숫자는 설정 선택에 쓸 수 없다는 기존 결론(F46)과 같다.
- 원인(추정): 이 설정들은 BERT 파이프라인에서 이미 Kaggle로 맞춘 값이고, 새 점수에서도 최적 부근이 넓고 평평하다. 변형 파일은 기준과 1등이 93~97% 같아서 움직일 여지가 작다.
- 부수 결과: 기존 teacher CE를 세 번째 모델로 더하면 val이 내려간다(CE + 하이브리드 0.7540 → 0.7490~0.7530). 제출하지 않았다.
- 결정: 설정은 바꾸지 않는다.
- 보고서: "Re-tuning the fusion weights and the hubness strength on the new scores did not change the public score beyond ±0.2."
- 출처: `experiments.md` "Variants of the best file of the new pipeline".

### F56. pseudo label의 이득으로 읽었던 +3.2점은 대부분 후보 깊이(30 → 100) 효과였다 — 해석 정정 (2026-12-16 23시 49분, 노트북 CPU)

- 하려던 것: 보고서 ablation 표에 "pseudo label로 다시 학습한 CE"의 기여를 넣는다. 지금까지는 `teacher_e5_dapt` 0.82405 → `final_e5_dapt` 0.85597(+3.2)을 그 기여로 읽었다.
- 문제: 두 파일은 CE만 다른 것이 아니다. teacher는 시간을 아끼려고 후보 30개만 채점했고(`TEACHER_DEPTHS=30`), final CE는 100개를 채점했다. 차이에 두 가지가 섞여 있다.
- 한 일: final CE 점수를 하이브리드 상위 30개로 잘라(`final_ce_e5_dapt_d30`, 새 채점 없음) 같은 설정으로 다시 결합하고 제출했다.
- 결과(확인, Kaggle public):

| 비교 | 재정렬만 | 최종 방법 전체 |
|---|---|---|
| teacher, 깊이 30 | 0.77731 | 0.85376 |
| final CE(pseudo label), 깊이 30 | 0.78114 (+0.38) | 0.85436 (+0.06) |
| final CE, 깊이 100 | 0.78859 (+0.75) | 0.88588 (+3.15) |

- 확인된 것: 같은 깊이에서 pseudo label의 이득은 +0.06 ~ +0.38이다. 이 크기는 public 점수의 흔들림(±0.2)과 구분하기 어렵다. BERT 경로(둘 다 깊이 100)의 +0.24 / +0.48과 같은 크기다. +3.2의 거의 전부는 후보를 100개까지 본 효과다.
- 원인(추정): train 리뷰 증거(날짜 등)는 31~100등에 있던 train 상품을 끌어올릴 수 있다. CE만으로는 그 순위의 상품을 거의 올리지 못한다. 그래서 깊이의 이득이 재정렬만 할 때(+0.75)보다 최종 방법에서(+3.15) 훨씬 크다. 끌어올려진 상품의 원래 순위 분포는 계산하지 않았다.
- 보고서에 쓸 때: pseudo label은 "작은 이득(+0.1 ~ +0.4)"으로 쓰고, 큰 이득은 후보 깊이와 리뷰 증거의 조합으로 쓴다. `teacher_e5_dapt`와 `final_e5_dapt`를 나란히 놓고 pseudo label 효과라고 쓰지 않는다.
- 출처: `experiments.md` "Ablations for the report, new pipeline".

## 보고서 4장 case study 후보 (실제 query 예시는 나중에 뽑기)
- **성공**: 긴 query(>700 token)에서 이어붙이기 CE는 놓치고 묶음 CE가 맞힌 사례(F14). `outputs/ab/`의 a·b 점수로 뽑을 수 있다.
- **실패 1 (같은 category 안 혼동)**: 정답과 같은 leaf의 대체 상품이 1등인 사례(F5). 예: 같은 시트의 King / California King 같은 변형.
- **실패 2 (리뷰 속 속성이 상품 규격이 아님)**: "6개 중 2개" 같은 숫자 때문에 다른 규격 상품이 올라온 사례(F11).
- **실패 3 (train 상품 밀어내기/끌어올리기)**: train 리뷰 점수 때문에 다른 train 상품이 정답을 밀어낸 사례(F6). val로는 정답 확인이 어려워 Kaggle 쪽 설명으로만 쓸 수 있다.
- 필요한 것: 최종 방법의 val top-10 예측 저장 파일에서 위 유형별로 1~2개씩 뽑는 스크립트(나중에).
