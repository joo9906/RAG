"""질문셋 초안 생성 (LLM) + 검수 CLI.

유형별로 정답 조문을 고르는 규칙이 다르다.
  simple       아무 조문 하나
  colloquial   아무 조문 하나, 일상 표현으로 질문
  exception    "다만", "제외", "그러하지 아니하다" 가 든 조문
  multihop     같은 법령의 다른 조를 참조("제N조")하는 조문 → 정답 = [그 조문, 참조된 조]
  unanswerable 법령 목차만 보여 주고, 이 법령으로는 답할 수 없는 질문 → 정답 = []

LLM 이 원문 단어를 그대로 베끼면 BM25 가 유리해지므로 프롬프트에서 바꿔 말하게 하고,
질문-조문 어휘 겹침(lexical_overlap)을 기록해 둔다. 검수 때 너무 높은 건 고쳐 쓰자.
"""

from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path

from .schema import PID_SEP, Law, Provision, QAItem, load_qa, write_jsonl
from .text import lexical_overlap

EXCEPTION_RE = re.compile(r"다만|제외한다|그러하지 아니하다|예외")
REF_RE = re.compile(r"제(\d+)조(?:의(\d+))?")
# 「은행법」 제5조, 같은 법 제5조, 시행령 제5조 처럼 다른 법령을 가리키는 참조는 제외
OTHER_LAW_RE = re.compile(r"(」|같은\s*법|시행령|시행규칙)\s*$")

TYPE_GUIDE = {
    "simple": "조문에 적힌 사실(기한, 주체, 의무, 금액 등)을 묻는 질문.",
    "colloquial": "법을 모르는 일반인이 일상 말투로 묻는 질문. 법률 용어를 쓰지 말고 상황으로 묻는다. 예: '카드 잃어버렸는데 누가 책임져요?'",
    "exception": "조문의 예외·단서('다만', '제외', '그러하지 아니하다')를 묻는 질문. 예: '~하지 않아도 되는 경우는?'",
    "multihop": "두 조문을 모두 읽어야 답할 수 있는 질문. 앞 조문이 뒤 조문을 참조한다는 점을 이용한다.",
}

GEN_PROMPT = """아래 한국 법령 조문을 근거로 평가용 질문 1개와 정답을 만든다.

[법령] {law}
{provisions}

[질문 유형] {guide}

규칙
- 질문에 조문 번호(제N조)나 법령명을 넣지 않는다.
- 조문 문장을 그대로 베끼지 말고, 핵심 단어도 가능하면 다른 말로 바꿔 묻는다.
- 정답은 조문 내용만으로 1~2문장.

JSON 으로만: {{"question": "...", "answer": "..."}}"""

UNANSWERABLE_PROMPT = """아래는 한국 법령 하나의 조문 제목 목록이다.

[법령] {law}
{titles}

이 법령과 주제가 비슷해 보이지만 **이 법령의 어떤 조문으로도 답할 수 없는** 질문 1개를 만든다.
(다른 법령에 있을 법한 내용, 또는 법령이 정하지 않는 구체적 사실)

JSON 으로만: {{"question": "...", "answer": "답할 수 없음"}}"""


def _article_pid(p: Provision) -> str:
    return f"{p.law}{PID_SEP}{p.article}"


def _fmt(provs: list[Provision]) -> str:
    return "\n\n".join(f"{p.article}({p.title}) {'제%d항' % p.paragraph if p.paragraph else ''}\n{p.text}" for p in provs)


def candidates(law: Law) -> dict[str, list[tuple[list[Provision], list[str]]]]:
    """유형 → [(LLM 에 보여 줄 조문들, 정답 pid 목록)]."""
    by_article: dict[str, list[Provision]] = {}
    for p in law.provisions:
        by_article.setdefault(p.article, []).append(p)
    singles = [([p], [p.pid]) for p in law.provisions if len(p.text) >= 30]
    out = {
        "simple": singles,
        "colloquial": singles,
        "exception": [([p], [p.pid]) for p in law.provisions if EXCEPTION_RE.search(p.text)],
        "multihop": [],
    }
    for p in law.provisions:
        for m in REF_RE.finditer(p.text):
            if OTHER_LAW_RE.search(p.text[max(0, m.start() - 12) : m.start()]):
                continue
            art = f"제{m.group(1)}조" + (f"의{m.group(2)}" if m.group(2) else "")
            if art != p.article and art in by_article:
                ref = by_article[art]
                out["multihop"].append(([p, *ref], [p.pid, _article_pid(ref[0])]))
    return out


def _qid(question: str) -> str:
    return "q-" + hashlib.sha1(question.encode("utf-8")).hexdigest()[:10]


def build_draft(laws: list[Law], n: int, mix: dict[str, float], seed: int = 0, model: str | None = None) -> list[QAItem]:
    from .llm import chat, parse_json

    rng = random.Random(seed)
    cands = [(law, candidates(law)) for law in laws]
    by_pid = {p.pid: p for law in laws for p in law.provisions}
    total = sum(mix.values())
    items: list[QAItem] = []
    seen_gold: set[tuple[str, ...]] = set()

    for qtype, w in mix.items():
        want = round(n * w / total)
        tries = 0
        made = 0
        while made < want and tries < want * 4:
            tries += 1
            law, c = rng.choice(cands)
            try:
                if qtype == "unanswerable":
                    titles = sorted({f"{p.article}({p.title})" for p in law.provisions})
                    d = parse_json(chat(UNANSWERABLE_PROMPT.format(law=law.name, titles="\n".join(titles)), json_mode=True, model=model))
                    gold: list[str] = []
                else:
                    if not c.get(qtype):
                        continue
                    provs, gold = rng.choice(c[qtype])
                    if tuple(gold) in seen_gold:
                        continue
                    prompt = GEN_PROMPT.format(law=law.name, provisions=_fmt(provs), guide=TYPE_GUIDE[qtype])
                    d = parse_json(chat(prompt, json_mode=True, model=model))
            except Exception as e:  # 한 건 실패로 전체를 멈추지 않는다
                print(f"  [skip] {qtype}: {e}")
                continue
            q = str(d.get("question", "")).strip()
            if not q:
                continue
            seen_gold.add(tuple(gold))
            gold_text = " ".join(by_pid[g].text for g in gold if g in by_pid)
            items.append(QAItem(
                qid=_qid(q), question=q, gold=gold, qtype=qtype, answer=str(d.get("answer", "")).strip(),
                verified=False, source="llm",
                lexical_overlap=round(lexical_overlap(q, gold_text), 3) if gold_text else None,
            ))
            made += 1
        print(f"  {qtype}: {made}/{want}")
    return items


# ── 검수 ──────────────────────────────────────────────


def review(path: str | Path, laws: list[Law], overlap_warn: float = 0.6) -> None:
    """미검수 항목을 하나씩 보여 주고 y(채택) / e(질문 수정) / n(삭제) / s(건너뜀) / q(저장 후 종료)."""
    items = load_qa(path)
    by_pid = {p.pid: p for law in laws for p in law.provisions}
    by_article: dict[str, list[Provision]] = {}
    for p in by_pid.values():
        by_article.setdefault(f"{p.law}{PID_SEP}{p.article}", []).append(p)

    todo = [q for q in items if not q.verified]
    print(f"검수 대상 {len(todo)} / 전체 {len(items)}")
    deleted: set[str] = set()
    for i, q in enumerate(todo, 1):
        print("\n" + "=" * 70)
        print(f"[{i}/{len(todo)}] {q.qtype}  overlap={q.lexical_overlap}" + ("  ⚠️ 원문과 너무 비슷함" if (q.lexical_overlap or 0) >= overlap_warn else ""))
        print(f"Q: {q.question}\nA: {q.answer}")
        for g in q.gold:
            for p in by_article.get(g, [by_pid[g]] if g in by_pid else []):
                print(f"  ─ {p.pid}\n    {p.text[:400]}")
        cmd = input("[y/e/n/s/q] > ").strip().lower()
        if cmd == "q":
            break
        if cmd == "y":
            q.verified = True
        elif cmd == "e":
            new = input("새 질문 > ").strip()
            if new:
                q.question, q.source, q.verified = new, "human", True
                gold_text = " ".join(by_pid[g].text for g in q.gold if g in by_pid)
                q.lexical_overlap = round(lexical_overlap(new, gold_text), 3) if gold_text else None
        elif cmd == "n":
            deleted.add(q.qid)
    write_jsonl(path, [q for q in items if q.qid not in deleted])
    print(f"저장: 채택 {sum(q.verified for q in items if q.qid not in deleted)}건, 삭제 {len(deleted)}건")
