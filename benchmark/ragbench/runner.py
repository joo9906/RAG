"""실험 하나 = yaml 하나. 청킹 → 색인 → 검색 → (선택) 생성·채점 → results/<name>/.

산출물
  results/<name>/config.yaml        실행한 설정 그대로
  results/<name>/per_question.jsonl 질문별 순위·지표 (paired 비교에 쓴다)
  results/<name>/summary.json       유형별 평균 + 95% 신뢰구간, 청크 통계, 시간
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import yaml

from .chunkers import build_chunker
from .metrics import aggregate, score_question
from .retrievers import build_retriever
from .schema import load_laws, load_qa, write_jsonl

ROOT = Path(__file__).resolve().parent.parent


def _path(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg.setdefault("name", Path(path).stem)
    cfg.setdefault("ks", [1, 3, 5, 10])
    cfg.setdefault("verified_only", True)
    cfg.setdefault("generate", {"enabled": False})
    return cfg


def run(config_path: str | Path, out_dir: str | Path = "results", limit: int | None = None) -> dict:
    cfg = load_config(config_path)
    name, ks = cfg["name"], sorted(cfg["ks"])
    out = _path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    laws = load_laws(_path(cfg["laws"]))
    qa = load_qa(_path(cfg["qa"]), verified_only=cfg["verified_only"])
    if limit:
        qa = qa[:limit]
    if not qa:
        raise SystemExit("평가할 질문이 없습니다. verified_only: true 인데 검수(review)를 안 했는지 확인하세요.")

    t0 = time.perf_counter()
    chunks = build_chunker(cfg["chunker"]).chunk_all(laws)
    t_chunk = time.perf_counter() - t0
    retriever = build_retriever(cfg["retriever"])
    t0 = time.perf_counter()
    retriever.index(chunks)
    t_index = time.perf_counter() - t0
    print(f"[{name}] 청크 {len(chunks)}개 (청킹 {t_chunk:.1f}s, 색인 {t_index:.1f}s), 질문 {len(qa)}개")

    gen = cfg["generate"]
    gen_on = bool(gen.get("enabled"))
    depth = max(ks + ([gen.get("top_k", 5)] if gen_on else []))
    rows, lat = [], []
    for q in qa:
        t0 = time.perf_counter()
        hits = retriever.search(q.question, depth)
        lat.append(time.perf_counter() - t0)
        row = {"qid": q.qid, "qtype": q.qtype, "question": q.question, "gold": q.gold,
               "ranked": [{"cid": c.cid, "pids": c.pids, "score": round(s, 4)} for c, s in hits]}
        if q.gold:
            row.update(score_question(q.gold, [c.pids for c, _ in hits], ks))
        if gen_on:
            row.update(_generate(q, [c.text for c, _ in hits[: gen.get("top_k", 5)]], gen))
        rows.append(row)

    write_jsonl(out / "per_question.jsonl", rows)
    keys = [f"{m}@{k}" for m in ("recall", "hit", "ndcg") for k in ks] + ["mrr"]
    retrieval_rows = [r for r in rows if r["gold"]]
    summary = {
        "name": name,
        "chunker": cfg["chunker"],
        "retriever": cfg["retriever"],
        "n_questions": len(qa),
        "chunks": {"n": len(chunks), "avg_chars": round(sum(len(c.text) for c in chunks) / max(len(chunks), 1)),
                   "no_pid_ratio": round(sum(1 for c in chunks if not c.pids) / max(len(chunks), 1), 3)},
        "time": {"chunk_s": round(t_chunk, 2), "index_s": round(t_index, 2),
                 "search_ms_mean": round(1000 * sum(lat) / len(lat), 1)},
        "retrieval": aggregate(retrieval_rows, keys),
    }
    if gen_on:
        summary["generation"] = aggregate(rows, ["judge", "grounding", "ungrounded", "refusal_correct"])
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    o = summary["retrieval"]["overall"]
    k5 = 5 if 5 in ks else ks[-1]
    if f"recall@{k5}" in o:
        r = o[f"recall@{k5}"]
        print(f"[{name}] recall@{k5} = {r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]  mrr = {o['mrr']['mean']:.3f}")
    return summary


def _generate(q, contexts: list[str], gen: dict) -> dict:
    from .grounding import grounding
    from .llm import answer, judge

    ans = answer(q.question, contexts, model=gen.get("model"))
    g = grounding(ans, "\n".join(contexts))
    res = {"answer": ans, "grounding": g["score"], "ungrounded": g["ungrounded"], "refusal": g["refusal"]}
    if not q.gold:  # 답 없음: 거절했으면 정답
        res["refusal_correct"] = float(g["refusal"])
    if gen.get("judge", True):
        j = judge(q.question, q.answer, ans, model=gen.get("judge_model"))
        res["judge"] = j["score"] / 2  # 0~1 로 맞춘다
        res["judge_reason"] = j["reason"]
    return res
