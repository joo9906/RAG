"""벤치마크 전체가 공유하는 데이터 모델과 jsonl 입출력.

정답은 청크가 아니라 **조문 ID(pid)** 로 단다. 청킹 방식이 바뀌어도 정답이 그대로라
청킹끼리 공정하게 비교할 수 있다.

pid 형식
  "{법령명}:{조}"        항이 없는 조문, 또는 조 단위 정답   예) "전자금융거래법:제9조"
  "{법령명}:{조}:{항}"   항 단위                             예) "전자금융거래법:제9조:1"
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

PID_SEP = ":"


@dataclass
class Provision:
    """조문의 최소 단위(항). 항이 없는 조문은 조 자체가 하나의 Provision."""

    pid: str
    law: str
    article: str  # "제32조", "제32조의2"
    title: str  # 조문제목 (없으면 "")
    paragraph: int | None
    text: str  # 조문 머리(제N조(제목))를 뺀 본문. 호·목 포함


@dataclass
class Law:
    name: str
    law_id: str
    provisions: list[Provision]

    @classmethod
    def from_dict(cls, d: dict) -> "Law":
        return cls(d["name"], d.get("law_id", ""), [Provision(**p) for p in d["provisions"]])


@dataclass
class Chunk:
    cid: str
    law: str
    text: str
    pids: list[str]  # 이 청크가 "충분히 담고 있는" 조문들 (chunkers.covered_pids 참고)


@dataclass
class QAItem:
    qid: str
    question: str
    gold: list[str]  # 정답 pid 목록. 답 없음 유형은 []
    qtype: str  # simple | colloquial | multihop | exception | unanswerable
    answer: str = ""  # 참고 정답 (생성 평가용)
    verified: bool = False
    source: str = "llm"  # llm | human
    lexical_overlap: float | None = None  # 질문-정답조문 어휘 겹침 (BM25 편향 점검용)
    meta: dict = field(default_factory=dict)


def gold_covered(chunk_pids: Iterable[str], gold: str) -> bool:
    """gold 가 조 단위면 그 조의 어떤 항이든, 항 단위면 그 항만 맞힌 걸로 본다.

    "법:제5조" 는 "법:제5조:1" 을 포함하지만 "법:제5조의2" 는 포함하지 않는다.
    """
    prefix = gold + PID_SEP
    return any(p == gold or p.startswith(prefix) for p in chunk_pids)


# ── jsonl ──────────────────────────────────────────────


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            if not isinstance(r, dict):
                r = asdict(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_laws(path: str | Path) -> list[Law]:
    return [Law.from_dict(d) for d in read_jsonl(path)]


def load_qa(path: str | Path, verified_only: bool = False) -> list[QAItem]:
    items = [QAItem(**d) for d in read_jsonl(path)]
    return [q for q in items if q.verified] if verified_only else items
