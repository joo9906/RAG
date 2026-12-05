# 한국어 규정 문서 RAG 벤치마크

> **"한국어 법령 RAG에서 실제로 효과가 있는 기법은 무엇인가"** 를 같은 데이터·같은 지표로 비교한다.

07_RAG 의 실험들(청킹, BM25/kNN/RRF, 리랭킹, GraphRAG, Self-RAG)을 **하나의 질문셋, 하나의 채점 기준** 위에 다시 올린다.

## 설계 원칙

| 원칙 | 왜 |
|---|---|
| **정답은 청크가 아니라 조문 ID** (`법령명:제32조:1`) | 청킹 방식이 바뀌어도 정답이 그대로 → 청킹끼리 공정하게 비교 |
| 청크가 조문을 "충분히" 담아야 정답으로 인정 (조문의 50% 이상 또는 200자 이상) | 한 글자만 걸친 청크를 맞힌 걸로 치면 고정 크기 청킹이 부당하게 유리 |
| **질문 유형별로 따로 보고** | "평균 +2%p" 밑에 "구어체 +20%p, 단순 사실 -5%p" 가 숨어 있다 |
| **95% 부트스트랩 신뢰구간 + paired 비교** | 질문 200개면 3%p 안팎 차이는 잡음일 수 있다 |
| 질문-조문 **어휘 겹침 기록** | LLM 이 조문을 베껴 질문을 만들면 BM25 가 부당하게 유리 |
| 근거 대조는 **코드로**(결정적), 정답 정확도는 LLM 심사 + **사람과의 일치율** | 심사 결과를 믿어도 되는지를 수치로 같이 낸다 |

## 빠른 시작

```bash
cd 07_RAG/benchmark
python -m venv .venv && .venv/Scripts/activate     # macOS/Linux: source .venv/bin/activate
pip install pyyaml pytest                           # 샘플·테스트만 돌릴 때
pytest -q                                           # 20개 통과해야 함

# 의존성 없이 돌아가는 샘플 (테스트용 가상 법령 1개, 질문 8개)
python -m ragbench run configs/sample_fixed_bm25.yaml configs/sample_article_bm25.yaml --out results/_sample
python -m ragbench report --results results/_sample --baseline sample_fixed_bm25
```

## 전체 흐름

```bash
pip install -r requirements.txt
cp .env.example .env          # LAW_OC, OPENAI_API_KEY 채우기

# 1) 법령 수집 → data/laws.jsonl  (원본 JSON 은 data/raw/)
python -m ragbench collect --list data/law_list.txt

# 2) 질문셋 초안 (LLM) → 검수
python -m ragbench build-qa --n 300
python -m ragbench stats
python -m ragbench review     # y 채택 / e 질문 고쳐 쓰기 / n 삭제 / s 건너뜀 / q 저장 후 종료

# 3) 실험 (단계별)
python -m ragbench run configs/s1_chunk/*.yaml
python -m ragbench run configs/s2_retrieval/*.yaml    # 청킹은 1단계 최고안으로 바꿔 넣기
python -m ragbench run configs/s3_embedding/*.yaml
python -m ragbench run configs/gen_best.yaml          # 생성 + 채점 (LLM 비용 발생)

# 4) 결과표 → results/REPORT.md
python -m ragbench report --baseline s1_fixed
```

`--limit 20` 을 붙이면 앞 20문항만 돌려 설정을 빠르게 점검할 수 있다.

## 질문 유형

| 유형 | 예시 | 무엇을 시험하나 | 정답 조문 고르는 규칙 |
|---|---|---|---|
| `simple` | 전자금융사고 보고 기한은? | 기본 검색 | 아무 조문 |
| `colloquial` | 카드 잃어버리면 누가 물어줘요? | 임베딩, 질문 재작성 | 아무 조문 |
| `exception` | ~하지 않아도 되는 경우는? | 청크 경계 | "다만/제외/그러하지 아니하다" 가 든 조문 |
| `multihop` | 보고 안 하면 과태료는? | GraphRAG | 같은 법령의 다른 조를 참조하는 조문 + 참조된 조 |
| `unanswerable` | (법령에 없는 내용) | 환각·거절 | 정답 없음 — 검색 지표에서 제외, 생성에서 거절률로 채점 |

## 지표

- **검색**: Recall@k, Hit@k, MRR, nDCG@k (조문 ID 기준. 같은 조문을 담은 중복 청크는 nDCG gain 0)
- **생성**: 심사 점수(0/0.5/1), 근거 대조 점수(문장별 완전 포함 → 문자 3-gram 겹침), 근거 없는 문장 수, 답 없음 거절률
- **비용**: 청크 수·평균 길이, 색인 시간, 질문당 검색 ms

LLM 심사를 쓸 때는 50문항을 직접 채점해 `ragbench.llm.agreement(심사, 사람)` 으로 일치율·kappa 를 구해 결과표에 함께 적는다.

## 실험 단계

| 단계 | 바꾸는 것 | 설정 |
|---|---|---|
| 1 청킹 | 고정 500 / 문장 / **조 단위** / 항 단위 / 의미 기반 | `configs/s1_chunk/` |
| 2 검색 | BM25(bigram·kiwi) / ES Nori / dense / RRF / +리랭커(다국어 vs ms-marco) | `configs/s2_retrieval/` |
| 3 임베딩 | MiniLM(기존) / bge-m3 / multilingual-e5 / KURE | `configs/s3_embedding/` |
| 4 GraphRAG | LightRAG — 멀티홉 유형에서만 비교, 색인 비용 같이 기록 | 다음 단계 |
| 5 Self-RAG | LangGraph 재검색 루프 — 정확도 vs 지연 | 다음 단계 |

단계마다 최고안을 다음 단계로 넘긴다. 전 조합을 다 돌리지 않는다.

## 구조

```
ragbench/
  schema.py      Provision · Law · Chunk · QAItem, 조문 ID 매칭 규칙
  law_api.py     국가법령정보센터 Open API 수집·파싱
  text.py        한국어 토큰화(bigram / kiwi), 문장 분리, 어휘 겹침
  chunkers.py    fixed · sentence · article(조/항) · semantic — 모두 같은 "조문 구간" 방식으로 pids 계산
  retrievers.py  bm25 · dense · es_bm25(Nori) · hybrid(RRF) · rerank — index()/search() 하나로 통일
  embed.py       sentence-transformers + 디스크 캐시
  metrics.py     Recall/Hit/MRR/nDCG, 부트스트랩 CI, paired bootstrap
  grounding.py   답변 근거 대조 (LLM 없이 결정적)
  llm.py         OpenAI 호환 클라이언트(로컬 vLLM 가능), 답변 생성, LLM 심사, 일치율
  qa_builder.py  질문셋 초안 생성, 검수 CLI
  runner.py      설정 yaml → results/<name>/
  report.py      결과표 마크다운
configs/         실험 설정
data/sample/     테스트용 가상 법령(실제 법령 아님)과 질문 8개
```

새 검색기를 추가하려면 `Retriever` 를 상속해 `index(chunks)` / `search(query, k)` 를 구현하고 `RETRIEVERS` 에 등록하면 된다.

## 알아둘 것

- 법령 파서는 API 응답 **모양을 흉내 낸 고정 데이터**로만 테스트했다. 첫 수집 후 `data/raw/*.json` 하나를 열어 조문 수가 맞는지 확인할 것.
- ES Nori 는 `docker compose up -d --build` 로 띄운다 (Nori 플러그인이 설치된 이미지를 빌드). 기존 `07_ElasticSearch/docker-compose.yml` 에는 Nori 가 설치되어 있지 않다.
- 06_Preprocess 의 청커는 docling(PDF) 기반이라 API 로 받은 조문 텍스트에는 그대로 맞지 않아 새로 짰다.
