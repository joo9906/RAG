"""청킹 전략 4종. 모두 같은 방식으로 "청크가 어느 조문을 담고 있나(pids)"를 계산한다.

1) 법령을 하나의 텍스트로 렌더링하면서 각 Provision 이 차지하는 (start, end) 를 기록하고
2) 청킹은 그 텍스트의 구간 [s, e) 을 고르는 일일 뿐이며
3) 구간과 Provision 구간이 충분히 겹치면 그 pid 를 청크에 단다(covered_pids).

"충분히" = 조문 길이의 절반 이상, 또는 COVER_MIN_CHARS 자 이상 겹침.
한 글자만 걸친 청크를 정답으로 쳐 주면 고정 크기 청킹이 부당하게 유리해지기 때문이다.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .schema import Chunk, Law
from .text import sentence_spans

COVER_RATIO = 0.5
COVER_MIN_CHARS = 200


@dataclass
class Rendered:
    law: Law
    text: str
    spans: list[tuple[int, int, str]]  # (start, end, pid) — 조문 본문 구간
    articles: list[tuple[int, int, str, list[int]]]  # (start, end, 머리줄, provision 인덱스들)


def render(law: Law) -> Rendered:
    """조문 머리줄 + 항 본문을 줄 단위로 이어 붙인다.

    제9조(접근매체의 관리)
    ① 금융회사는 ...
    ② ...
    """
    parts: list[str] = []
    pos = 0
    spans: list[tuple[int, int, str]] = []
    articles: list[tuple[int, int, str, list[int]]] = []

    def emit(s: str) -> tuple[int, int]:
        nonlocal pos
        start = pos
        parts.append(s)
        pos += len(s)
        return start, pos

    i, provs = 0, law.provisions
    while i < len(provs):
        art = provs[i].article
        header = art + (f"({provs[i].title})" if provs[i].title else "")
        a_start, _ = emit(header + "\n")
        idxs = []
        while i < len(provs) and provs[i].article == art:
            s, e = emit(provs[i].text)
            spans.append((s, e, provs[i].pid))
            emit("\n")
            idxs.append(i)
            i += 1
        articles.append((a_start, pos, header, idxs))
        emit("\n")
    return Rendered(law, "".join(parts), spans, articles)


def covered_pids(r: Rendered, s: int, e: int) -> list[str]:
    out = []
    for ps, pe, pid in r.spans:
        ov = min(e, pe) - max(s, ps)
        if ov > 0 and (ov >= (pe - ps) * COVER_RATIO or ov >= COVER_MIN_CHARS):
            out.append(pid)
    return out


def _cid(law: str, s: int, e: int, kind: str) -> str:
    return f"{kind}-" + hashlib.sha1(f"{law}|{s}|{e}".encode()).hexdigest()[:12]


class BaseChunker:
    kind = "base"

    def __init__(self, context_header: bool = True, **_):
        # context_header: 청크 앞에 "[법령명]" 을 붙인다(Contextual chunk header). 끄고 켜서 효과 측정 가능.
        self.context_header = context_header

    def spans(self, r: Rendered) -> list[tuple[int, int, str]]:
        """(start, end, 추가 머리말) 목록을 반환. 하위 클래스가 구현."""
        raise NotImplementedError

    def chunk(self, law: Law) -> list[Chunk]:
        r = render(law)
        out = []
        for s, e, extra in self.spans(r):
            body = r.text[s:e].strip()
            if not body:
                continue
            prefix = (f"[{law.name}]\n" if self.context_header else "") + (extra + "\n" if extra else "")
            out.append(Chunk(_cid(law.name, s, e, self.kind), law.name, prefix + body, covered_pids(r, s, e)))
        return out

    def chunk_all(self, laws: list[Law]) -> list[Chunk]:
        return [c for law in laws for c in self.chunk(law)]


class FixedChunker(BaseChunker):
    """고정 글자 수 슬라이딩 윈도우. 구조를 전혀 모르는 기준선."""

    kind = "fixed"

    def __init__(self, size: int = 500, overlap: int = 100, **kw):
        super().__init__(**kw)
        if overlap >= size:
            raise ValueError("overlap 은 size 보다 작아야 합니다")
        self.size, self.overlap = size, overlap

    def spans(self, r):
        n, step = len(r.text), self.size - self.overlap
        return [(s, min(s + self.size, n), "") for s in range(0, max(n - self.overlap, 1), step)]


class SentenceChunker(BaseChunker):
    """문장을 max_chars 까지 채워 묶는다. overlap_sents 개 문장을 다음 청크와 겹친다."""

    kind = "sentence"

    def __init__(self, max_chars: int = 500, overlap_sents: int = 1, **kw):
        super().__init__(**kw)
        self.max_chars, self.overlap_sents = max_chars, overlap_sents

    def spans(self, r):
        return [(s, e, "") for s, e in _pack(sentence_spans(r.text), self.max_chars, self.overlap_sents)]


class ArticleChunker(BaseChunker):
    """구조 기반. level=article: 조 하나 = 청크 하나(길면 항 경계에서 자름). level=paragraph: 항 하나 = 청크 하나.

    잘린 조각과 항 청크에는 조문 머리줄(제N조(제목))을 다시 붙여 문맥을 잃지 않게 한다.
    """

    kind = "article"

    def __init__(self, level: str = "article", max_chars: int = 1500, **kw):
        super().__init__(**kw)
        if level not in ("article", "paragraph"):
            raise ValueError("level 은 article | paragraph")
        self.level, self.max_chars = level, max_chars

    def spans(self, r):
        out = []
        for a_start, a_end, header, idxs in r.articles:
            if self.level == "article" and a_end - a_start <= self.max_chars:
                out.append((a_start, a_end, ""))
                continue
            if self.level == "paragraph":
                out.extend((r.spans[i][0], r.spans[i][1], header) for i in idxs)
                continue
            groups = _pack([(r.spans[i][0], r.spans[i][1]) for i in idxs], self.max_chars, 0)
            out.append((a_start, groups[0][1], ""))  # 첫 조각은 머리줄 포함
            out.extend((s, e, header) for s, e in groups[1:])
        return out


class SemanticChunker(BaseChunker):
    """인접 문장 임베딩 거리가 상위 percentile 을 넘는 곳에서 자른다. sentence-transformers 필요."""

    kind = "semantic"

    def __init__(self, model: str = "BAAI/bge-m3", percentile: float = 90, max_chars: int = 1000, **kw):
        super().__init__(**kw)
        self.model_name, self.percentile, self.max_chars = model, percentile, max_chars

    def _embed(self, texts):
        from .embed import encode  # 지연 import

        return encode(self.model_name, texts)

    def spans(self, r):
        sents = sentence_spans(r.text)
        if len(sents) < 3:
            return [(sents[0][0], sents[-1][1], "")] if sents else []
        vecs = self._embed([r.text[s:e] for s, e in sents])
        dists = [1 - sum(a * b for a, b in zip(vecs[i], vecs[i + 1])) for i in range(len(vecs) - 1)]
        cut = sorted(dists)[min(int(len(dists) * self.percentile / 100), len(dists) - 1)]
        out, start = [], sents[0][0]
        for i, d in enumerate(dists):
            if d >= cut or sents[i][1] - start >= self.max_chars:
                out.append((start, sents[i][1], ""))
                start = sents[i + 1][0]
        out.append((start, sents[-1][1], ""))
        return out


def _pack(units: list[tuple[int, int]], max_chars: int, overlap: int) -> list[tuple[int, int]]:
    """연속 구간들을 max_chars 이하로 묶는다. 단위 하나가 max_chars 를 넘으면 그대로 한 묶음."""
    out, i = [], 0
    while i < len(units):
        j = i
        while j + 1 < len(units) and units[j + 1][1] - units[i][0] <= max_chars:
            j += 1
        out.append((units[i][0], units[j][1]))
        if j + 1 >= len(units):
            break
        i = max(j + 1 - overlap, i + 1)
    return out


CHUNKERS = {c.kind: c for c in (FixedChunker, SentenceChunker, ArticleChunker, SemanticChunker)}


def build_chunker(cfg: dict) -> BaseChunker:
    cfg = dict(cfg)
    name = cfg.pop("name")
    if name not in CHUNKERS:
        raise ValueError(f"알 수 없는 chunker: {name} ({list(CHUNKERS)})")
    return CHUNKERS[name](**cfg.get("params", {}))
