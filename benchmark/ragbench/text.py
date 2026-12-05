"""한국어 토큰화·문장 분리 (BM25, 어휘 겹침, grounding 공용).

- bigram: 공백 어절 + 어절별 문자 bigram. 의존성 없음. 조사가 붙어도 bigram 이 겹쳐 잡힌다.
- kiwi:   kiwipiepy 형태소 분석(체언·용언 어간·외국어·숫자). pip install kiwipiepy
"""

from __future__ import annotations

import re
from functools import lru_cache

_WORD_RE = re.compile(r"[가-힣A-Za-z0-9]+")
_SENT_RE = re.compile(r"(?<=[다요음함됨임\.\?!])\s+|\n+")
_KIWI_TAGS = {"NNG", "NNP", "NNB", "NR", "SL", "SN", "SH", "VV", "VA", "XR"}


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def bigram_tokens(text: str) -> list[str]:
    out = []
    for w in words(text):
        out.append(w)
        if len(w) > 2:
            out.extend(w[i : i + 2] for i in range(len(w) - 1))
    return out


@lru_cache(maxsize=1)
def _kiwi():
    try:
        from kiwipiepy import Kiwi
    except ImportError as e:
        raise ImportError("tokenizer: kiwi 를 쓰려면 pip install kiwipiepy") from e
    return Kiwi()


def kiwi_tokens(text: str) -> list[str]:
    return [t.form for t in _kiwi().tokenize(text) if t.tag in _KIWI_TAGS]


TOKENIZERS = {"bigram": bigram_tokens, "kiwi": kiwi_tokens}


def get_tokenizer(name: str):
    if name not in TOKENIZERS:
        raise ValueError(f"알 수 없는 tokenizer: {name} ({list(TOKENIZERS)})")
    return TOKENIZERS[name]


def sentence_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """text[start:end] 를 문장 단위 (s, e) 절대 위치로 자른다. 공백만 있는 조각은 버린다."""
    end = len(text) if end is None else end
    spans, pos = [], start
    for m in _SENT_RE.finditer(text, start, end):
        if text[pos : m.start()].strip():
            spans.append((pos, m.start()))
        pos = m.end()
    if text[pos:end].strip():
        spans.append((pos, end))
    return spans


def char_ngrams(text: str, n: int = 3) -> set[str]:
    s = re.sub(r"\s+", "", text)
    return {s[i : i + n] for i in range(len(s) - n + 1)} if len(s) >= n else ({s} if s else set())


def lexical_overlap(query: str, doc: str) -> float:
    """질문의 문자 bigram 중 문서에도 있는 비율(0~1). 조사가 붙어도 잡힌다.

    높으면 LLM 이 원문 단어를 베껴 질문을 만든 것 → BM25 가 부당하게 유리해진다.
    """
    q = char_ngrams(query, 2)
    if not q:
        return 0.0
    d = char_ngrams(doc, 2)
    return len(q & d) / len(q)
