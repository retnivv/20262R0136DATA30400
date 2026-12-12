# 참고문헌 정리 (보고서용)

2026-12-13 01시 15분에 정리했다. 아래 서지 정보는 웹 검색으로 대조한 것이다(ACL Anthology, arXiv, DOI, PMLR, JMLR, 출판사 페이지). 보고서에 넣기 전에 실제로 인용하는 항목만 한 번 더 열어 보면 된다.

"어디에 쓰이나"는 우리 방법의 어느 부분을 설명할 때 인용하는지다. 번호는 이 문서 안에서만 쓰는 번호다.

## 1. 검색과 순위 모델

| # | 문헌 | 어디에 쓰이나 |
|---|---|---|
| R1 | Robertson, S., & Zaragoza, H. 2009. The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*, 3(4):333–389. https://doi.org/10.1561/1500000019 | BM25 baseline, hybrid의 sparse 쪽, 리뷰↔리뷰 BM25 점수(ZR) |
| R2 | Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. 2019. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *Proceedings of NAACL-HLT 2019*, pages 4171–4186. https://aclanthology.org/N19-1423/ | 모든 신경망 모델의 출발점 `bert-base-uncased` |
| R3 | Karpukhin, V., Oguz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W. 2020. Dense Passage Retrieval for Open-Domain Question Answering. *Proceedings of EMNLP 2020*, pages 6769–6781. https://aclanthology.org/2020.emnlp-main.550/ | bi-encoder 검색, in-batch negative + BM25 hard negative |
| R4 | Reimers, N., & Gurevych, I. 2019. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *Proceedings of EMNLP-IJCNLP 2019*, pages 3982–3992. https://aclanthology.org/D19-1410/ | 두 입력을 같은 encoder로 따로 인코딩하는 구조(리뷰 쪽과 상품 쪽) |
| R5 | van den Oord, A., Li, Y., & Vinyals, O. 2018. Representation Learning with Contrastive Predictive Coding. arXiv:1807.03748. https://arxiv.org/abs/1807.03748 | InfoNCE loss: bi-encoder 학습, 리뷰↔리뷰 bi-encoder(`src/review_match.py`) |
| R6 | Cao, Z., Qin, T., Liu, T.-Y., Tsai, M.-F., & Li, H. 2007. Learning to Rank: From Pairwise Approach to Listwise Approach. *Proceedings of ICML 2007*, pages 129–136. https://doi.org/10.1145/1273496.1273513 | listwise loss (정답 1개 + 오답 여러 개의 softmax cross-entropy), pointwise·pairwise와의 비교 |
| R7 | Nogueira, R., & Cho, K. 2019. Passage Re-ranking with BERT. arXiv:1901.04085. https://arxiv.org/abs/1901.04085 | cross-encoder reranker (리뷰 묶음 + 상품 글을 한 입력으로) |
| R8 | Khattab, O., & Zaharia, M. 2020. ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT. *Proceedings of SIGIR 2020*, pages 39–48. https://doi.org/10.1145/3397271.3401075 | late interaction 파일럿(채택 안 함), 묶음 쌍 점수를 최댓값으로 합치는 MaxSim |

## 2. test 시점 처리와 준지도 학습

| # | 문헌 | 어디에 쓰이나 |
|---|---|---|
| R9 | Radovanović, M., Nanopoulos, A., & Ivanović, M. 2010. Hubs in Space: Popular Nearest Neighbors in High-Dimensional Data. *Journal of Machine Learning Research*, 11(86):2487–2531. https://jmlr.org/papers/v11/radovanovic10a.html | hubness: 몇몇 상품이 많은 query의 상위에 반복해서 나오는 현상 |
| R10 | Smith, S. L., Turban, D. H. P., Hamblin, S., & Hammerla, N. Y. 2017. Offline bilingual word vectors, orthogonal transformations and the inverted softmax. *ICLR 2017*. https://arxiv.org/abs/1702.03859 | hubness 억제에 쓰는 inverted softmax (`final_fuse.py`) |
| R11 | Cheng, X., Lin, H., Wu, X., Yang, F., & Shen, D. 2021. Improving Video-Text Retrieval by Multi-Stream Corpus Alignment and Dual Softmax Loss. arXiv:2109.04290. https://arxiv.org/abs/2109.04290 | dual softmax (시험만 해 봄, `src/probes/dual_softmax_probe.py`) |
| R12 | Lee, D.-H. 2013. Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks. *ICML 2013 Workshop on Challenges in Representation Learning*. | pseudo labeling / self-training (final CE) |

## 3. 두 경우 규칙의 확률 계산

| # | 문헌 | 어디에 쓰이나 |
|---|---|---|
| R13 | Parzen, E. 1962. On Estimation of a Probability Density Function and Mode. *The Annals of Mathematical Statistics*, 33(3):1065–1076. https://doi.org/10.1214/aoms/1177704472 | kernel density: 상품의 리뷰 시기 분포 $f_X(t)$, helpful_vote 분포 |
| R14 | Dempster, A. P., Laird, N. M., & Rubin, D. B. 1977. Maximum Likelihood from Incomplete Data via the EM Algorithm. *Journal of the Royal Statistical Society: Series B*, 39(1):1–38. https://doi.org/10.1111/j.2517-6161.1977.tb01600.x | 여러 폭의 kernel을 섞는 비율을 EM으로 맞춤 (`TimeModel`, `FieldModel`) |
| R15 | Hoerl, A. E., & Kennard, R. W. 1970. Ridge Regression: Biased Estimation for Nonorthogonal Problems. *Technometrics*, 12(1):55–67. https://doi.org/10.1080/00401706.1970.10488634 | catalog 글 → 리뷰 시기 회귀 (`CatalogTime`) |
| R16 | Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. 2017. On Calibration of Modern Neural Networks. *Proceedings of ICML 2017*, PMLR 70:1321–1330. https://proceedings.mlr.press/v70/guo17a.html | 모델 점수를 확률로 바꾸는 온도 t (val에서 맞춤) |
| R17 | Kass, R. E., & Raftery, A. E. 1995. Bayes Factors. *Journal of the American Statistical Association*, 90(430):773–795. https://doi.org/10.1080/01621459.1995.10476572 | 증거 통계량 D: "정답이 train 후보에 있다" 대 "없다"의 marginal likelihood 비 |
| R18 | Efron, B. 2010. *Large-Scale Inference: Empirical Bayes Methods for Estimation, Testing, and Prediction*. IMS Monographs 1. Cambridge University Press. https://doi.org/10.1017/CBO9780511761362 | query별 p: null 표본(val)과 섞인 표본(test)의 분포 비로 개별 확률을 구함. local false discovery rate 장을 인용 |
| R19 | Efron, B., Tibshirani, R., Storey, J. D., & Tusher, V. 2001. Empirical Bayes Analysis of a Microarray Experiment. *Journal of the American Statistical Association*, 96(456):1151–1160. https://doi.org/10.1198/016214501753382129 | R18과 같은 생각의 원 논문. 아래 주의 참고 |
| R20 | Bickel, S., Brückner, M., & Scheffer, T. 2007. Discriminative Learning for Differing Training and Test Distributions. *Proceedings of ICML 2007*, pages 81–88. https://doi.org/10.1145/1273496.1273507 | 두 표본을 구분하는 분류기로 분포의 비율을 추정 |
| R21 | Sugiyama, M., Suzuki, T., & Kanamori, T. 2012. *Density Ratio Estimation in Machine Learning*. Cambridge University Press. https://doi.org/10.1017/CBO9781139035613 | density ratio 추정 일반 (R20 대신 또는 함께) |
| R22 | Zadrozny, B., & Elkan, C. 2002. Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of KDD 2002*, pages 694–699. https://doi.org/10.1145/775047.775151 | isotonic regression으로 점수를 단조 보정 (`Gate`) |
| R23 | Elkan, C., & Noto, K. 2008. Learning Classifiers from Only Positive and Unlabeled Data. *Proceedings of KDD 2008*, pages 213–220. https://doi.org/10.1145/1401890.1401920 | 한쪽 클래스만 아는 표본 + 라벨 없는 섞인 표본으로 확률을 구하는 설정(우리는 negative 쪽을 아는 거울상) |

## 인용할 때 주의

- **R11**: 저자는 Cheng, Lin, Wu, Yang, Shen이다. 내가 처음 기억한 목록에는 없는 사람("Zeng")이 들어 있었다.
- **R19**: 서지 정보는 확인했지만, 이 논문에 "local false discovery rate"라는 용어가 실제로 나오는지는 확인하지 못했다. local fdr의 출처로는 R18(책의 해당 장)을 쓰고, R19는 원문을 직접 본 뒤에만 넣는다.
- **R12**: 워크숍 논문이라 DOI와 공식 페이지가 없다. URL 없이 워크숍 이름만 적는다. 일부 인용에 붙는 권·호 표기는 공식 기록으로 확인되지 않으니 쓰지 않는다.
- **R14**: 쪽수는 토론 포함 1–38이 통상적인 인용이다(Crossref 기록은 1–22).
- **R6**: 같은 제목의 Microsoft Research 기술보고서가 따로 있다. ICML판을 인용한다.
- **R20**: 확장한 저널판은 다른 논문이다("Discriminative Learning Under Covariate Shift", JMLR 10, 2009). 둘을 섞지 않는다.
- 8쪽 제한이 있으므로 전부 넣지 않아도 된다. 최소로는 R1, R2, R3, R6, R7, R10, R12, R17, R18, R22 정도면 방법의 각 블록에 출처가 하나씩 붙는다.

## 보고서에 쓸 수 있는 문장 (query별 p)

> Validation queries have no answer in the train-split memory, so their evidence statistic follows the null distribution; test queries scored against the same memory are a mixture in which the catalog share of train items (36%) have one. The ratio of the two densities, estimated with isotonic regression [R22], gives each query's likelihood ratio and, by Bayes' rule, the posterior probability that its answer is a train item, in the same way as a local false discovery rate [R18]. No test label is used.
