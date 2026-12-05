"""OpenAI 호환 LLM 클라이언트 + 답변 생성 + LLM 심사.

OPENAI_BASE_URL 을 바꾸면 vLLM·Ollama 등 로컬 서버도 그대로 쓸 수 있다(2번 프로젝트와 연결).
temperature=0, seed 고정으로 최대한 재현 가능하게 부른다.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache

DEFAULT_MODEL = os.getenv("RAGBENCH_MODEL", "gpt-4o-mini")
JUDGE_MODEL = os.getenv("RAGBENCH_JUDGE_MODEL", DEFAULT_MODEL)


@lru_cache(maxsize=1)
def _client():
    try:
        from openai import OpenAI
    except ImportError as e:
        raise ImportError("LLM 호출은 pip install openai 가 필요합니다") from e
    return OpenAI()  # OPENAI_API_KEY, OPENAI_BASE_URL 환경변수 사용


def chat(prompt: str, system: str = "", model: str | None = None, json_mode: bool = False, max_tokens: int = 800) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    kw = {"response_format": {"type": "json_object"}} if json_mode else {}
    r = _client().chat.completions.create(
        model=model or DEFAULT_MODEL, messages=msgs, temperature=0, seed=0, max_tokens=max_tokens, **kw
    )
    return r.choices[0].message.content or ""


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"JSON 없음: {text[:200]}")
    return json.loads(m.group())


# ── 답변 생성 ─────────────────────────────────────────

ANSWER_SYSTEM = "너는 한국 법령 질의응답 도우미다. 주어진 조문만 근거로 답한다."
ANSWER_PROMPT = """[조문]
{context}

[질문]
{question}

규칙
- 위 조문에 있는 내용만으로 답한다. 조문에 없으면 "주어진 조문으로는 답할 수 없습니다."라고만 답한다.
- 근거 조문(법령명 제N조 제N항)을 답 끝에 괄호로 적는다.
- 3문장 이내로 답한다."""


def answer(question: str, contexts: list[str], model: str | None = None) -> str:
    ctx = "\n\n---\n\n".join(contexts)
    return chat(ANSWER_PROMPT.format(context=ctx, question=question), system=ANSWER_SYSTEM, model=model)


# ── LLM 심사 ──────────────────────────────────────────

JUDGE_PROMPT = """너는 법령 질의응답 채점자다. 참고 정답과 비교해 모델 답변을 채점한다.

[질문]
{question}

[참고 정답]
{reference}

[모델 답변]
{answer}

채점 기준
- 2: 참고 정답의 핵심 내용을 모두 맞게 담았다. 표현이 달라도 된다.
- 1: 일부만 맞거나, 맞는 내용과 틀린 내용이 섞였다.
- 0: 틀렸거나, 답할 수 있는데 답하지 않았다.
참고 정답이 "답할 수 없음"이면, 모델이 답을 거절했을 때 2, 지어낸 답을 했으면 0 이다.

JSON 으로만 답한다: {{"score": 0|1|2, "reason": "한 문장"}}"""


def judge(question: str, reference: str, model_answer: str, model: str | None = None) -> dict:
    raw = chat(
        JUDGE_PROMPT.format(question=question, reference=reference or "답할 수 없음", answer=model_answer),
        model=model or JUDGE_MODEL,
        json_mode=True,
        max_tokens=200,
    )
    d = parse_json(raw)
    s = int(d.get("score", 0))
    return {"score": max(0, min(2, s)), "reason": str(d.get("reason", ""))}


def agreement(judge_scores: list[int], human_scores: list[int]) -> dict:
    """심사-사람 일치율과 Cohen's kappa. 결과표에 심사 신뢰도로 같이 적는다."""
    n = len(judge_scores)
    if n == 0 or n != len(human_scores):
        raise ValueError("점수 개수가 맞지 않습니다")
    po = sum(a == b for a, b in zip(judge_scores, human_scores)) / n
    labels = set(judge_scores) | set(human_scores)
    pe = sum((judge_scores.count(l) / n) * (human_scores.count(l) / n) for l in labels)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return {"n": n, "accuracy": po, "kappa": kappa}
