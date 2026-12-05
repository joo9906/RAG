"""검색기. 모두 index(chunks) → search(query, k) 인터페이스 하나로 맞춘다.

설정(yaml)에서 조합한다. hybrid / rerank 는 다른 검색기를 감싼다.

  {name: bm25, params: {tokenizer: bigram}}
  {name: dense, params: {model: BAAI/bge-m3}}
  {name: es_bm25, params: {url: http://localhost:9200}}         # Nori, docker-compose 필요
  {name: hybrid, params: {retrievers: [<cfg>, <cfg>], rank_constant: 60}}
  {name: rerank, params: {base: <cfg>, model: BAAI/bge-reranker-v2-m3, depth: 30}}
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter

from .schema import Chunk
from .text import get_tokenizer

Hit = tuple[Chunk, float]


class Retriever:
    def index(self, chunks: list[Chunk]) -> None:
        raise NotImplementedError

    def search(self, query: str, k: int) -> list[Hit]:
        raise NotImplementedError


class BM25(Retriever):
    """순수 파이썬 BM25 (Okapi). tokenizer: bigram(기본, 의존성 없음) | kiwi."""

    def __init__(self, tokenizer: str = "bigram", k1: float = 1.5, b: float = 0.75):
        self.tok = get_tokenizer(tokenizer)
        self.k1, self.b = k1, b

    def index(self, chunks):
        self.chunks = chunks
        self.tfs = [Counter(self.tok(c.text)) for c in chunks]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict[str, list[int]] = {}
        for i, tf in enumerate(self.tfs):
            for t in tf:
                self.postings.setdefault(t, []).append(i)

    def search(self, query, k):
        scores: dict[int, float] = {}
        for t in set(self.tok(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.postings[t]:
                f = self.tfs[i][t]
                norm = f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl))
                scores[i] = scores.get(i, 0.0) + idf * norm
        top = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [(self.chunks[i], s) for i, s in top]


class Dense(Retriever):
    """임베딩 내적 검색(전수 비교). 법령 수십 개 규모면 ANN 없이 충분히 빠르다."""

    def __init__(self, model: str = "BAAI/bge-m3", query_prefix: str = "", passage_prefix: str = ""):
        self.model, self.qp, self.pp = model, query_prefix, passage_prefix

    def index(self, chunks):
        from .embed import encode

        self.chunks = chunks
        self.mat = encode(self.model, [c.text for c in chunks], prefix=self.pp)

    def search(self, query, k):
        import numpy as np

        from .embed import encode

        q = encode(self.model, [query], prefix=self.qp, cache=False)[0]
        sims = self.mat @ q
        top = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in top]


class ElasticBM25(Retriever):
    """Elasticsearch + Nori 형태소 분석기 BM25. benchmark/docker-compose.yml 로 띄운다.

    청크 집합마다 인덱스를 새로 만든다(이름 = 청크 해시). 이미 있으면 재사용.
    """

    def __init__(self, url: str = "http://localhost:9200", decompound_mode: str = "mixed"):
        self.url, self.decompound = url.rstrip("/"), decompound_mode

    def _req(self, method, path, body=None, ndjson=False):
        import json
        import urllib.error
        import urllib.request

        data = None
        headers = {"Content-Type": "application/x-ndjson" if ndjson else "application/json"}
        if body is not None:
            data = (body if ndjson else json.dumps(body)).encode("utf-8")
        req = urllib.request.Request(self.url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            if method == "HEAD" and e.code == 404:
                return None
            raise RuntimeError(f"ES {method} {path} 실패: {e.read()[:300]!r}") from e

    def index(self, chunks):
        import json

        self.by_id = {c.cid: c for c in chunks}
        h = hashlib.sha1("".join(c.cid for c in chunks).encode()).hexdigest()[:10]
        self.name = f"ragbench-{self.decompound}-{h}"
        if self._req("HEAD", f"/{self.name}") is not None:
            return
        self._req("PUT", f"/{self.name}", {
            "settings": {"analysis": {
                "tokenizer": {"nori_t": {"type": "nori_tokenizer", "decompound_mode": self.decompound}},
                "analyzer": {"ko": {"type": "custom", "tokenizer": "nori_t",
                                    "filter": ["nori_part_of_speech", "nori_readingform", "lowercase"]}},
            }},
            "mappings": {"properties": {"text": {"type": "text", "analyzer": "ko"}}},
        })
        for i in range(0, len(chunks), 500):
            lines = []
            for c in chunks[i : i + 500]:
                lines.append(json.dumps({"index": {"_index": self.name, "_id": c.cid}}))
                lines.append(json.dumps({"text": c.text}, ensure_ascii=False))
            self._req("POST", "/_bulk?refresh=true", "\n".join(lines) + "\n", ndjson=True)

    def search(self, query, k):
        res = self._req("POST", f"/{self.name}/_search", {"size": k, "query": {"match": {"text": query}}})
        return [(self.by_id[h["_id"]], h["_score"]) for h in res["hits"]["hits"]]


class Hybrid(Retriever):
    """여러 검색기 결과를 RRF 로 합친다: score = Σ 1/(rank_constant + rank).

    ES 내장 rank.rrf 대신 클라이언트에서 계산해 버전·라이선스와 무관하게 아무 조합이나 섞을 수 있다.
    """

    def __init__(self, retrievers: list[dict], rank_constant: int = 60, depth: int = 50, weights: list[float] | None = None):
        self.subs = [build_retriever(c) for c in retrievers]
        self.c, self.depth = rank_constant, depth
        self.w = weights or [1.0] * len(self.subs)

    def index(self, chunks):
        for r in self.subs:
            r.index(chunks)

    def search(self, query, k):
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for w, r in zip(self.w, self.subs):
            for rank, (c, _) in enumerate(r.search(query, self.depth), 1):
                fused[c.cid] = fused.get(c.cid, 0.0) + w / (self.c + rank)
                by_id[c.cid] = c
        top = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [(by_id[cid], s) for cid, s in top]


class Rerank(Retriever):
    """base 검색기의 상위 depth 개를 CrossEncoder 로 재정렬.

    02_history_improve 에서 쓴 ms-marco-MiniLM 은 영어로 학습된 모델이라 한국어 법령에는
    다국어 리랭커(bge-reranker-v2-m3 등)를 기본값으로 둔다. 둘을 비교하는 것도 좋은 실험.
    """

    def __init__(self, base: dict, model: str = "BAAI/bge-reranker-v2-m3", depth: int = 30, batch_size: int = 16):
        self.base = build_retriever(base)
        self.model_name, self.depth, self.bs = model, depth, batch_size

    def index(self, chunks):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise ImportError("rerank 는 pip install sentence-transformers 가 필요합니다") from e
        self.model = CrossEncoder(self.model_name)
        self.base.index(chunks)

    def search(self, query, k):
        cands = self.base.search(query, self.depth)
        if not cands:
            return []
        scores = self.model.predict([(query, c.text) for c, _ in cands], batch_size=self.bs)
        ranked = sorted(zip(cands, scores), key=lambda x: -float(x[1]))[:k]
        return [(c, float(s)) for (c, _), s in ranked]


RETRIEVERS = {"bm25": BM25, "dense": Dense, "es_bm25": ElasticBM25, "hybrid": Hybrid, "rerank": Rerank}


def build_retriever(cfg: dict) -> Retriever:
    name = cfg["name"]
    if name not in RETRIEVERS:
        raise ValueError(f"알 수 없는 retriever: {name} ({list(RETRIEVERS)})")
    return RETRIEVERS[name](**cfg.get("params", {}))
