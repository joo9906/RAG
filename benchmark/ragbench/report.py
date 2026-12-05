"""results/*/summary.json 을 모아 마크다운 결과표를 만든다.

--baseline 을 주면 각 실험이 기준 실험보다 나은지 같은 질문 위에서 paired bootstrap 으로 본다.
신뢰구간이 0 을 걸치면(✗) "차이 없음"으로 읽는다.
"""

from __future__ import annotations

import json
from pathlib import Path

from .metrics import paired_bootstrap
from .schema import read_jsonl


def _fmt(cell: dict | None, ci: bool = True) -> str:
    if not cell:
        return "-"
    return f"{cell['mean']:.3f} [{cell['lo']:.2f}–{cell['hi']:.2f}]" if ci else f"{cell['mean']:.3f}"


def build_report(results_dir: Path, metric: str = "recall@5", baseline: str | None = None) -> str:
    sums = []
    for p in sorted(results_dir.glob("*/summary.json")):
        sums.append(json.loads(p.read_text(encoding="utf-8")))
    if not sums:
        return "결과가 없습니다."

    qtypes = sorted({t for s in sums for t in s["retrieval"]["by_type"]})
    lines = [f"## 검색 결과 ({metric}, 95% 부트스트랩 신뢰구간)", ""]
    head = ["실험", "청크 수", "평균 길이", metric, "MRR", *qtypes, "색인 s", "검색 ms"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for s in sorted(sums, key=lambda s: -s["retrieval"]["overall"].get(metric, {}).get("mean", 0)):
        o, bt = s["retrieval"]["overall"], s["retrieval"]["by_type"]
        cells = [s["name"], str(s["chunks"]["n"]), str(s["chunks"]["avg_chars"]), _fmt(o.get(metric)), _fmt(o.get("mrr"), False)]
        cells += [_fmt(bt.get(t, {}).get(metric), False) + f" (n={bt.get(t, {}).get('n', 0)})" for t in qtypes]
        cells += [str(s["time"]["index_s"]), str(s["time"]["search_ms_mean"])]
        lines.append("| " + " | ".join(cells) + " |")

    gens = [s for s in sums if "generation" in s]
    if gens:
        lines += ["", "## 생성 결과", "", "| 실험 | 심사 점수(0~1) | 근거 대조 | 근거 없는 문장 수 | 답 없음 거절률 |", "|---|---|---|---|---|"]
        for s in gens:
            g = s["generation"]["overall"]
            lines.append(f"| {s['name']} | {_fmt(g.get('judge'))} | {_fmt(g.get('grounding'))} | {_fmt(g.get('ungrounded'), False)} | {_fmt(g.get('refusal_correct'), False)} |")

    if baseline:
        base = {r["qid"]: r for r in read_jsonl(results_dir / baseline / "per_question.jsonl") if r.get(metric) is not None}
        lines += ["", f"## 기준 `{baseline}` 대비 {metric} 차이 (paired bootstrap)", "",
                  "| 실험 | 차이 | 95% CI | 유의 |", "|---|---|---|---|"]
        for s in sums:
            if s["name"] == baseline:
                continue
            other = {r["qid"]: r for r in read_jsonl(results_dir / s["name"] / "per_question.jsonl") if r.get(metric) is not None}
            common = sorted(base.keys() & other.keys())
            if not common:
                continue
            d = paired_bootstrap([base[q][metric] for q in common], [other[q][metric] for q in common])
            sig = "✓" if d["lo"] > 0 or d["hi"] < 0 else "✗"
            lines.append(f"| {s['name']} | {d['diff']:+.3f} | [{d['lo']:+.3f}, {d['hi']:+.3f}] | {sig} |")
    return "\n".join(lines) + "\n"
