"""생성 답변의 근거 대조(faithfulness). LLM 없이 결정적으로 판정한다.

답변을 문장으로 나누고, 문장마다 검색된 문맥과 대조한다.
  - 정규화 후 문맥에 그대로 들어 있으면 1.0
  - 아니면 문자 3-gram 중 문맥에도 있는 비율
문장 점수가 threshold 미만이면 "근거 없는 문장"으로 센다.

같은 입력에 항상 같은 점수가 나오므로 실험끼리 비교할 때 LLM 심사의 흔들림이 없다.
대신 바꿔 말한(의역) 문장은 낮게 나온다 → 그래서 LLM 심사(judge.py)와 함께 본다.
"""

from __future__ import annotations

import re

from .text import char_ngrams, sentence_spans

REFUSAL_RE = re.compile(r"답할 수 없|찾을 수 없|확인할 수 없|명시되어 있지 않|포함되어 있지 않")


def _norm(s: str) -> str:
    s = re.sub(r"[\"'“”‘’`*_#>\-\[\]()]", "", s)
    return re.sub(r"\s+", "", s)


def sentence_support(sentence: str, context: str, context_grams: set[str] | None = None) -> float:
    ns = _norm(sentence)
    if not ns:
        return 1.0
    if ns in _norm(context):
        return 1.0
    grams = char_ngrams(ns, 3)
    ctx = context_grams if context_grams is not None else char_ngrams(_norm(context), 3)
    return len(grams & ctx) / len(grams) if grams else 0.0


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL_RE.search(answer))


def grounding(answer: str, context: str, threshold: float = 0.5) -> dict:
    """{"score": 문장 점수 평균, "min": 최저, "ungrounded": 기준 미달 문장 수, "n": 문장 수, "refusal": bool}."""
    refusal = is_refusal(answer)
    sents = [answer[s:e].strip() for s, e in sentence_spans(answer)]
    sents = [s for s in sents if len(_norm(s)) >= 5]  # "네." 같은 짧은 조각 제외
    if not sents or refusal:
        return {"score": None, "min": None, "ungrounded": 0, "n": len(sents), "refusal": refusal}
    ctx = char_ngrams(_norm(context), 3)
    scores = [sentence_support(s, context, ctx) for s in sents]
    return {
        "score": sum(scores) / len(scores),
        "min": min(scores),
        "ungrounded": sum(1 for x in scores if x < threshold),
        "n": len(scores),
        "refusal": refusal,
    }
