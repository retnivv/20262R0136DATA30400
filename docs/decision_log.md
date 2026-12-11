# 결정 기록 (decision log)

보고서를 쓸 때 "무엇을 왜 했고, 무엇을 왜 안 했는지"를 다시 찾을 수 있게 남기는 기록이다.
- 숫자와 실행 방법의 원본은 `experiments.md`에 있다. 여기에는 결정, 근거, 남은 질문만 적는다.
- 새 결정은 아래에 날짜순으로 덧붙인다. 바뀐 결정은 지우지 않고 "변경"으로 새 항목을 쓴다.
- 상태: `확정` / `진행 중` / `보류` / `폐기`

---

## 2026-12-10 ~ 12-11 (새벽)

### D1. GPT로 만든 가짜 리뷰는 쓰지 않는다 — 폐기
- 하려던 것: 모든 상품에 GPT-4o mini로 "구매자 말투 리뷰"를 만들어 붙이기. train 상품에만 진짜 리뷰가 있는 불균형(→ LTR 붕괴의 원인)을 없애고 val로 정직하게 재기 위함.
- 규칙 처리:
  - prompt에는 상품 metadata(title, store, features, description)만 넣었다.
  - train 리뷰를 few-shot 예시로 주는 안은 "리뷰 텍스트(요약·재작성 포함) 외부 LLM 전송 금지"에 걸려 버렸다.
  - 리뷰 길이 같은 데이터 통계도 넣지 않았다. 길이 범위는 상식으로 정했다.
- 실험: val 200개 query × top-15 후보(2,876 상품). v1 = 15~60단어, v2 = 30~80단어 + "N개 모두 답하라".
- 결과: 어느 방식으로 더해도 이득 없음.
  - v2, 모든 후보 커버, BM25(가짜 리뷰만) + 현재 점수: R@10 0.670 → 0.660, MRR 0.458 → 0.450.
  - v1의 작은 이득(+0.006 MRR)은 v2에서 사라짐 → 우연으로 판단.
- 이유(추론): 가짜 리뷰는 metadata를 말투만 바꾼 것이라 새 정보가 없다. 지어낸 경험("생일 파티에 씀")은 어느 상품에나 붙어 구별력이 없다. 패턴도 고정적이었다(강한 부정 리뷰의 96%가 3번째 자리).
- GPT 사용량: 누적 102 / 1,000회. 401 인증 실패 6회 포함(모델에 닿지 않았지만 보수적으로 셈). 로그는 `llm_logs/`.
- 보고서: "LLM 생성 리뷰는 효과 없음" 부정 결과. Tutorial 3 슬라이드 9쪽("LLM은 만능이 아님")과 연결.
- 코드: `src/gpt_synth_reviews.py`(생성, 로그·호출 수 관리), `src/probes/synth_review_pilot.py`(평가).

### D2. GPT는 더 쓰지 않는다 — 확정
- 남은 후보(category 라벨, 키워드 확장, 빈 description 채우기, 가짜 리뷰를 학습 데이터로)는 모두 metadata를 다시 쓰는 것이라 새 정보가 없다.
- category는 정답 category를 줘도 최종 +0.003뿐이었다(`experiments.md` Category signal). 오류의 72%가 같은 category 안의 혼동이기 때문이다.

### D3. 진짜 train 리뷰는 "+1.0 고정 덧셈"으로만 쓴다 — 확정
- 최종 점수: `z(CE) + 2·z(hybrid) + 1.0·z(BM25, train 상품 텍스트에 train 리뷰 5개를 붙인 문서)`, 하이브리드 top-100 안에서. Kaggle 0.73270(현재 최고).
- 가중치 1.0은 Kaggle에서 1/2/4 중 고름(0.73270 / 0.72817 / 0.70339). val로는 잴 수 없다(val 정답은 train 상품이 아님).
- 진짜 리뷰가 효과 있는 이유: 같은 상품을 다른 구매자가 쓴 리뷰라 상품 설명에 없는 구체적 사실이 겹친다.
- 효과가 작은 이유: 리뷰를 붙이면 train 상품 전체가 점수를 더 받아, 정답이 train 상품이 아닌 query에서는 정답을 밀어낸다.
- 학습형 결합기(LTR)에는 넣지 않는다. 리뷰를 나눠 흉내 낸 실험이 효과를 약 9배 부풀렸고, 그걸로 학습한 LTR이 Kaggle 0.52로 무너졌다.

### D4. 가장 큰 손실은 재정렬(CE) 단계 — 확정 (방향 결정의 근거)
- val에서 정답의 93.8%가 하이브리드 top-100 안에 있지만 R@10은 0.700. 24%p가 11~100등에 있다.
- CE 혼자(0.639)가 하이브리드(0.662)보다 낮다. 제대로 된 CE라면 더 높아야 한다.
- 리뷰 길이별 CE 혼자 − 하이브리드 R@10:

  | 리뷰 5개 길이 | query 수 | 차이 |
  |---|---|---|
  | ≤250 token | 531 | −0.006 |
  | 250~450 | 698 | +0.003 |
  | 450~700 | 421 | −0.024 |
  | >700 | 350 | **−0.100** |

- 결론: CE 입력이 512 token에서 잘리는 것이 긴 query에서 크게 손해다. 지금 CE 입력은 리뷰 54%, 상품 75%만 들어간다.
- retriever(하이브리드)는 R@50 0.8725, R@100 0.938로 상한 쪽은 아직 여유가 있다. 그래서 우선순위는 CE다.

### D5. 모델 선택 — `deberta-v3-base` 후보, `-large`는 보류
- `deberta-v3-base`/`-large`: 일반 텍스트(Wikipedia, BookCorpus, OpenWebText, CC-News, Stories)로 사전학습만 한 모델이라 허용 범위로 판단. 쓰기 전에 model card를 인용해 기록할 것.
- **근거 점검 (2026-12-11, 공식 문서 원문 확인)**:
  - HF model card(`microsoft/deberta-v3-base`, `-large` 둘 다): "This model was trained using the 160GB data as DeBERTa V2." / "ELECTRA-Style pre-training with Gradient Disentangled Embedding Sharing". 카드의 SQuAD 2.0·MNLI는 평가 결과와 예시 스크립트이고, 공개 checkpoint를 그 과제로 학습했다는 말은 없다.
  - DeBERTaV3 논문(arXiv 2111.09543) 4.1절: "We train those models with 160GB data, which is the same as DeBERTaV2 and RoBERTa". 부록 A.2: "a combination of Wikipedia, Bookcorpus, CCNews, Stories and OpenWebText". 목적: generator는 MLM, discriminator(공개 모델)는 RTD(대체 token 판별). 둘 다 일반 언어모델 사전학습이다.
  - 다섯 문서(카드 2개, 논문 2개, GitHub README) 어디에도 Amazon, 상품 리뷰, 검색·순위 학습 언급이 없다.
  - 로컬 확인: 불러올 때 사전학습용 head(`mask_predictions`, `lm_predictions`)가 남아 있었다. 분류·검색용으로 학습된 checkpoint가 아니라 사전학습 그대로의 checkpoint라는 정황이다.
  - 시기: DeBERTaV3는 2021-11 공개다. 과제 데이터로 보이는 Amazon Reviews 2023은 그 뒤에 나왔으므로, 이 checkpoint가 과제 데이터 자체를 봤을 수는 없다(공개 시점에 근거한 추론).
  - 남는 점: CC-News, OpenWebText, Stories는 웹 수집 텍스트라 amazon.com 페이지가 일부 섞였을 수는 있다. TA 답변(11-06)상 일반 사전학습(MLM 등)에 쓰인 Amazon 데이터는 괜찮고, 금지는 QA·검색 같은 downstream 학습이다. RTD는 사전학습 목적이라 허용 범위로 판단한다. bert-base의 BookCorpus·Wikipedia보다 웹 비중이 큰 점은 보고서에 그대로 적는다.
  - 사용자 질문(OpenWebText에도 Amazon이 없나?)에 대한 정리: 없다고 보장할 수 없다. OpenWebText는 Reddit에 올라온 링크의 본문을 모은 것이라 amazon.com 상품 페이지가 일부 들어 있을 가능성이 높다(추정, 직접 확인 안 함). 판단 기준은 데이터에 Amazon이 섞였는지가 아니라 어떤 학습에 쓰였는지다. MS MARCO 모델은 섞인 데이터로 검색 학습(downstream)을 했기 때문에 보류했고, DeBERTa는 섞였더라도 일반 사전학습이라 TA 기준상 허용이다.
- 로컬 RTX 4060(8GB) 속도 실측, 512 token, 한 step에 32문장:

  | 모델 | 학습 | 추론 | 메모리 |
  |---|---|---|---|
  | bert-base | 44 문장/초 (AWS L4의 약 절반) | 150 문장/초 | 3.4~7.3GB |
  | deberta-v3-base | 17 문장/초 | 53 문장/초 | 4.0GB |
  | deberta-v3-large | 1 문장/초 (8GB 초과로 메모리가 넘침) | 19 문장/초 | 10.2GB |

- large는 로컬에서 학습 불가. AWS L4에서도 1 epoch에 7시간 이상으로 추정되어 보류.
- MS MARCO로 학습한 checkpoint는 계속 보류. 애매한 이유: MS MARCO는 일반 웹 데이터지만 검색(downstream) 학습이고, amazon.com 문단이 섞여 있다(v1.1 train 82,326 query 중 606개 행에 "amazon.com"). TA의 "섞여 있어도 금지" 기준에 걸릴 수 있다. → TA 확인 필요.
- retriever에 DeBERTa를 쓰는 안은 보류. 병목이 CE이고, ELECTRA 방식 사전학습 모델은 문장 임베딩에 약하다는 보고가 많다(추론).

### D6. 계산 자원 분담 — 확정 (사용자 결정)
- 가능성 판단용 작은 실험은 **로컬 GPU**(RTX 4060 Laptop 8GB)에서, AWS는 확실한 본 실행에만 쓴다.
- 로컬 환경: `~/venvs/data304`의 torch를 `2.10.0+cu128`로 교체(AWS와 같은 버전), `sentencepiece 0.2.3` 추가(DeBERTa 토크나이저용).
- 이 노트북은 "최신 대기 모드(S0 저전원 유휴)"라서 화면이 꺼지면 프로그램이 멈춘다(실제로 27분 멈춤). 장시간 실행 때는 화면 켜짐까지 포함한 잠자기 방지(`SetThreadExecutionState(0x80000003)`)를 건다. 화면 끄기 명령이나 전원 버튼은 쓰지 않는다.
- 발열: 밤새 최고 80°C, 보통 64~75°C. 93°C가 3분 이어지면 자동 중지하는 감시를 붙였다. 필요하면 85°C에서 쉬었다 가는 기능을 추가할 수 있다.

### D7. CE 입력 방식 비교 실험 (로컬) — b 채택, DeBERTa 재시도 필요
- **결과 (2026-12-11 06시 확인)**: 리뷰 묶음(b)이 이어붙이기(a)보다 확실히 좋다. 차이가 작지 않으므로 D8의 "이어붙이기 + 순서 섞기" 분기는 쓰지 않고 **묶음 방식으로 간다**.

  | | CE 혼자 | CE+하이브리드 | >700 token query, CE 혼자 / +하이브리드 |
  |---|---|---|---|
  | 하이브리드만 | | 0.662 | 0.706 |
  | a 이어붙이기 | 0.609 | 0.672 | 0.606 / 0.700 |
  | b 리뷰 묶음 | **0.650** | **0.684** | **0.740** / **0.746** |

  - 긴 query에서 CE 혼자 +13.4%p. 잘림이 원인이라는 D4의 추론과 맞는다. 짧은 query(≤450)에서도 +1.1%p.
- c(deberta 이어붙이기)는 **학습 첫 100 step부터 loss가 nan**이었다. 모델 가중치가 망가져 결과가 의미 없으므로 val 채점 도중(06:11) 중지했고, d도 같은 문제가 예상돼 시작 전에 취소했다. 
  - **원인 확인 (2026-12-11 오전 진단)**: 로컬 transformers 5.24.1은 checkpoint에 저장된 자료형 그대로 모델을 불러온다. `deberta-v3-base`는 fp16으로 저장돼 있어서 가중치 자체가 fp16이었고, fp16 가중치를 AdamW로 직접 갱신하다 nan이 났다. bert-base는 fp32로 저장돼 있어 문제가 없었다.
  - 확인 방법: 불러온 직후 가중치 자료형이 `float16`이었다. fp32로 바꾸고 bf16 autocast로 30 step 학습하자 loss 1.8~2.4, gradient 정상, nan 없음.
  - 수정: `src/rerank.py` `CrossEncoder.__init__`에서 `self.float()`로 가중치를 fp32로 고정(계산은 계속 bf16). AWS 등 다른 버전에서도 같은 결과가 나오게 하려는 목적도 있다.
  - 진단 스크립트: scratchpad `diag_deberta.py`(저장소 밖).
- 채점 속도 수정 (2026-12-11): 학습이 끝난 뒤에도 AdamW 상태(가중치의 fp32 사본 2개), 마지막 gradient, 학습 때 잡아 둔 캐시 메모리가 GPU에 남아 있었다. 그래서 채점 batch가 공유 메모리로 넘쳤다고 추정한다(같은 GPU 벤치마크에서 optimizer를 지우자 추론 속도가 회복됐었다). `src/rerank.py`에 `free_gpu()`를 넣어 채점 직전에 gradient를 비우고 캐시를 반납하게 했고, 최종 채점 전에는 optimizer를 삭제한다. 채점 직전 GPU 사용량을 로그에 찍어 다음 실행에서 확인한다. 아직 실행해서 검증하지는 않았다.
- 다음: DeBERTa 묶음 방식(d)을 같은 조건으로 다시 돌려 b와 비교한다.
- 채점 속도 문제: 학습 뒤 val 채점이 매우 느려졌다(GPU 메모리 7.9/8 GB, 공유 메모리로 넘침 추정). deberta 6만 쌍 채점이 2시간 넘게 걸렸다. 채점 전에 optimizer를 지우는 등 메모리를 비우도록 고친다.
- 공통: train 앞 4,000 query, 1 epoch, 정답 1 + 오답 7(하이브리드 top-30), val top-30 재정렬, pseudo label 없음.
- 실험:
  - a: bert-base, 이어붙여 512 cut (현재 CE와 같은 방식). **결과: CE 혼자 0.6085, CE+하이브리드 0.6720(w=2)**, 하이브리드만 0.6625.
  - b: bert-base, 리뷰 묶음(리뷰를 통째로 320 token 묶음에 담고 묶음별 점수를 logsumexp로 합침). 리뷰 token 91% 보존.
  - c: deberta-v3-base, 이어붙여 512 cut.
  - d: deberta-v3-base, 리뷰 묶음 (gradient checkpointing).
- 고려했다 버린 것: 384 token(속도 때문)은 리뷰 41~44%만 남아 현재보다 나빠서 버림. 리뷰별 고르게 자르기(512, 리뷰 320 + 상품 189)는 리뷰 57%로 개선 폭이 작아 묶음 방식으로 대체.
- 근거 문헌: 긴 문서를 조각으로 나눠 점수를 모으는 BERT-MaxP/SumP (Dai & Callan, 2019).
- 코드: `src/rerank.py`(`--query_mode chunks|per_review`, `--micro_q`, `--train_limit`, `--val_limit`, `--grad_ckpt`), `src/probes/ce_ab_local.sh`, `ce_ab_local_d.sh`, `ce_ab_compare.py`. 결과는 `outputs/ab/ab_summary.txt`.

### D8. A/B 이후 계획 — 확정 (사용자 결정, 결과에 따라 분기)
- 리뷰 묶음과 이어붙이기의 차이가 작으면: 이어붙이기 + **리뷰 순서 섞기·일부 빼기**(학습용 augmentation)로 간다. 이유: 이어붙이기는 매번 뒤쪽 리뷰가 잘리는데, 순서를 섞으면 epoch마다 다른 리뷰가 잘려 결국 모든 리뷰가 학습에 쓰인다.
- 어느 쪽이든 넣을 것:
  - 잡음 제거(`<br>`, `[[VIDEOID]]`, URL). BM25에는 효과가 없었지만, CE에서는 token을 아껴 내용이 더 들어간다.
  - 어려운 오답: 최종 파이프라인이 헷갈린 상품을 오답으로 학습. 같은 category 안의 혼동(오류의 72%)을 겨냥한다.
    - 기존: 하이브리드 top-30(정답 제외)에서 7개를 균등하게 무작위 추출. 평균 약 2.2개만 1~10등에서 나온다.
    - 근거 수치: train 후보는 검색 모델이 학습한 query라 val보다 쉽다(하이브리드 R@1 0.419 vs 0.309, R@30 0.922 vs 0.811).
    - 결정 (2026-12-11, 사용자 승인): 비용 순서로 2단계. **1단계** = 1~10등에서 4개 + 11~30등에서 3개(`--neg_top 10 --neg_top_k 4`). 추가 계산이 없다. **2단계** = 1차 CE가 정답보다 높게 매긴 오답으로 재학습. train 전체 채점이 필요해서(AWS 약 1시간 추정) 1단계 효과가 있을 때만 한다.
    - 오답을 전부 최상위에서만 뽑지 않는 이유: 1등 근처에는 정답과 사실상 같은 상품(색·용량 변형)이 섞여 있을 수 있어서, 이를 세게 밀어내면 오히려 해롭다.
    - 1단계 로컬 비교: `src/probes/hardneg_local.sh`(b와 같은 조건, 오답 뽑기만 다름, 실험 이름 `ab_bert_chunks_hn4`). TTA 실험이 끝나면 자동으로 시작한다.
  - **test-time augmentation**: 리뷰 순서를 바꿔 여러 번 채점하고 평균. 추론 시간이 배수로 늘어서 횟수는 val 효과와 AWS 시간을 보고 정한다.
- 순서 섞기의 효과는 본 실행 전에 로컬 작은 실험으로 먼저 확인한다.
- TTA 재검토 (2026-12-11, 사용자 의견): 묶음 방식은 잘림이 거의 없지만, 순서가 바뀌면 위치 정보와 묶음 구성이 달라져 점수가 달라지므로 평균이 여전히 도움이 될 수 있다. `src/rerank.py --tta K`(순서 K개 채점 후 평균, 0번 = 원래 순서), `src/probes/tta_local.sh`, `tta_compare.py`를 만들었다.
  - 1차 실행(08:17~08:32): b 모델로 4개 순서를 계획했으나, 시간 때문에 사용자 요청으로 1번째 채점 후 중지했다. 1번째 결과는 b와 완전히 같아(최대 차이 0.0000) 재현성은 확인됐고, 채점 1회 693초(속도 수정 후, 이전 약 25분)였다. **TTA 효과는 아직 측정 못 함** — 2번째 순서가 있어야 비교할 수 있다.
  - **2개 순서 결과 (09:31, 배터리 28%라 3·4번째 순서와 어려운 오답 실험은 중지)**: 순서 하나만 쓰면 CE 혼자 0.6505 / 0.6430, CE+하이브리드 0.6845 / 0.6875. 두 순서 평균은 CE 혼자 **0.6555**, CE+하이브리드 **0.6890**(w=1)이다. 순서 하나 대비 +0.3~0.5%p다. val 2,000개 기준이라 잡음 수준(약 ±0.5%p)과 비슷해서 아직 확정은 못 한다.
  - 순서만 바꿔도 CE 1등 상품이 query의 29.8%에서 바뀐다. 모델이 리뷰 순서에 꽤 민감하다는 뜻이고, 사용자가 말한 "순서가 바뀌면 의미가 있을 수 있다"와 맞는다. 이 민감도는 학습 때 순서 섞기로 줄일 수도 있다(그러면 TTA 효과는 줄고 순서 하나의 점수는 오를 것으로 추정).
  - 이어 돌리기: `--tta_resume`을 추가해 이미 저장된 순서는 불러오고 빠진 순서만 채점한다(`tta_local.sh`에 기본 포함). 같은 `--name`이면 같은 모델·설정이라고 가정하므로, 모델을 바꾸면 이름도 바꾼다.

### D9. pseudo label(self-training) 사용 방식 — 변경
- 지금 최고점의 CE는 train + pseudo label(val 282 + test 2,693 query)로 다시 학습한 것이다. Kaggle +0.012(0.71376 → 0.72575).
- 문제: val query를 학습에 넣고 val로 설정을 골랐다. 라벨은 정답이 아니라 예측이지만, 방법론상 val이 깨끗하지 않다.
- 변경: 앞으로 pseudo label은 **test에서만** 뽑고 val은 학습에서 뺀다. 보고서 표에는 self-training을 쓴 것과 안 쓴 것을 모두 넣는다.
- test 입력 사용의 정당성:
  - Tutorial 3 슬라이드 7쪽: "unlabeled reviews to generate additional training pairs (pseudo-labeling, self-training)". "test"라고 명시돼 있지는 않다.
  - 과제 PDF 보고서 요구사항 2번이 self-training을 예시로 든다.
  - 금지된 것은 숨겨진 test 정답을 알아내는 것이다.
  - 제공 데이터에서 라벨 없는 리뷰는 test 리뷰뿐이다.
- 일반 머신러닝 원칙(test는 학습에 쓰지 않음)과 다르므로, 보고서에 "transductive setting, test labels never used"로 명시한다. 정보검색의 pseudo-relevance feedback과 같은 계열이다.
- 효과의 원인(데이터 증가 / test 적응 / 재학습 우연)은 분리하지 않았다. 시간이 되면 "pseudo label 없이 재학습" 대조 실험을 한다.
- → TA 확인 필요.

### D10. retriever 개선 후보 — 보류
- 리뷰마다 임베딩을 만들고 평균(또는 attention pooling)해 query 벡터 하나로 만드는 bi-encoder는 아직 fine-tuning으로 해 본 적이 없다. 이전에 나빴던 것은 "리뷰별로 따로 검색한 뒤 결과 합치기"(BM25)로, 다른 방법이다.
- 지금 bi-encoder는 384 token에서 잘려 query token의 37%를 버린다. 리뷰 하나는 93%가 256 token 안에 든다.
- CE 결과를 본 뒤 로컬 작은 실험(이어붙이기 vs 리뷰별 평균)으로 판단한다.

### D11. AWS 예산 — 진행 중
- 기존 계정(`ku-bda-11`): 로그로 추정한 사용량 23.5~30.5시간 → 남은 시간 약 7~14시간. 콘솔(CloudWatch, CloudTrail)은 권한이 없어 확인 불가.
- 추가 계정(`ku-bda-04`) 배정(2026-12-11 공지). "사용량 평균 10.49%로 통일 일괄 적용 예정" → 예산이 기존과 같다면 약 34시간 사용 가능(추정).
- 할 일: 기존 계정 디스크의 checkpoint(`outputs/ckpt/`: CE, bi-encoder)를 내려받아 새 계정이나 Google Drive로 옮긴다. README 빠른 재현용 Drive 링크로도 쓴다.

### D12. CE 파일럿 7개를 AWS에서 이어서 실행 — 준비 완료 (사용자 결정, 2026-12-11)
- 이유: 노트북은 배터리·발열 문제가 있고(수업 중 배터리 28%로 중지), L4가 약 2배 빠르며, DeBERTa-large는 8GB GPU에 안 들어간다.
- 계정: 기존 계정(`ku-bda-11`). 파일럿에 필요한 하이브리드 후보 파일이 그 디스크에 있다.
- 공통 조건: train 앞 4,000 query, 1 epoch, 정답 1 + 오답 7(하이브리드 top-30), 리뷰 묶음(≤320 token, logsumexp), val top-30.
- 실험(우선순위 순, 하나만 바꿈): `pilot_b`(기준, 로컬 b를 같은 GPU에서 다시) → `pilot_hn4`(어려운 오답 4개) → `pilot_shuf`(순서 섞기 + 30% 확률로 리뷰 1개 빼기) → `pilot_clean`(잡음 제거) → `pilot_deb`(deberta-v3-base) → `pilot_b_tta`(기준 모델로 순서 4개 평균, 0번은 `pilot_b` 점수 재사용) → `pilot_debL`(deberta-v3-large, lr 1e-5, gradient checkpointing). 예상 약 5시간, 약 $7.
  - 기준을 AWS에서 다시 돌리는 이유: GPU가 바뀌면 같은 설정도 점수가 조금 달라질 수 있어서, 비교 대상은 같은 GPU에서 낸다.
  - large만 lr을 1e-5로 낮춘 이유: 큰 모델은 2e-5에서 불안정한 경우가 많다(일반적인 권장값). 모델과 lr 두 가지가 함께 바뀐다는 점은 결과 해석 때 감안한다.
- 잡음 제거 내용(데이터 확인 결과): `<br />` 리뷰 37,457개(19%), `[[VIDEOID:…]]` 3,624개, URL 238개, HTML entity(`&#34;` 등) 5,399개, `[[ASIN:id 상품명]]` 539개. ASIN 링크는 상품명이 정보라서 ID만 지우고 이름은 남긴다. CE 입력에만 적용하고 하이브리드 후보는 원문 그대로다.
- 순서 섞기는 오답 추출과 다른 난수 생성기를 써서, 오답은 기준과 똑같이 뽑힌다.
- 코드: `run_pilots.sh`(셀이 부르는 스크립트), `src/rerank.py`(`--train_shuffle`, `--drop_review_p`, `--clean_text`, `--no_ckpt`, `--neg_top_k`, `--tta`), `aws_one_cell.py`(`RUN_PILOTS`).
- 결과 zip은 이번 실행에서 새로 생긴 파일만 담는다(이전 결과 제외, 다운로드 속도 때문 — 사용자 요청). checkpoint와 후보 파일은 별도 zip(`ckpt_*.zip`, 무압축)으로 받는다: bi-encoder `ft_bert_listwise_neg3_ep8`, CE `rerank_bert`, `st_final`, `hybrid_bert_*.npz`, `st_final_*_scores.npz`, `outputs/pseudo/`.
- 로컬 점검: 새 옵션을 모두 켠 작은 실행(train 40, val 20)이 오류 없이 돌았다. `run_pilots.sh`는 `DRY_RUN=1`로 명령만 확인했고, zip 부분은 로컬 파일로 시험했다. AWS 실제 실행은 아직.

### TA에게 물을 것 (미해결)
1. test 리뷰를 라벨 없이 self-training(pseudo-labeling)에 써도 되는지 (D9)
2. MS MARCO로 학습한 checkpoint(예: `cross-encoder/ms-marco-*`)를 써도 되는지 (D5)
3. 추가 계정의 예산과 마감, 기존 계정의 남은 시간 (D11)
