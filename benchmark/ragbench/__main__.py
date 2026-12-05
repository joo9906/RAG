"""python -m ragbench <명령>

  collect   법령 수집 → data/laws.jsonl
  build-qa  질문셋 초안 생성(LLM) → data/qa.jsonl
  review    질문셋 검수 (대화형)
  stats     질문셋 현황(유형별 개수, 검수율, 어휘 겹침)
  run       실험 실행 (configs/*.yaml 여러 개 가능)
  report    결과표 → results/REPORT.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .runner import ROOT, _path


def _load_env():
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(ROOT / ".env")


def main(argv=None):
    _load_env()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="ragbench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="국가법령정보센터에서 법령 수집")
    c.add_argument("--list", default="data/law_list.txt", help="한 줄에 법령명 하나")
    c.add_argument("--out", default="data/laws.jsonl")

    b = sub.add_parser("build-qa", help="LLM 으로 질문셋 초안 생성")
    b.add_argument("--laws", default="data/laws.jsonl")
    b.add_argument("--out", default="data/qa.jsonl")
    b.add_argument("--n", type=int, default=300)
    b.add_argument("--mix", default="simple=0.3,colloquial=0.25,multihop=0.15,exception=0.15,unanswerable=0.15")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--model", default=None)
    b.add_argument("--append", action="store_true", help="기존 파일에 이어 붙이기")

    r = sub.add_parser("review", help="질문셋 검수")
    r.add_argument("--laws", default="data/laws.jsonl")
    r.add_argument("--qa", default="data/qa.jsonl")

    s = sub.add_parser("stats", help="질문셋 현황")
    s.add_argument("--qa", default="data/qa.jsonl")

    ru = sub.add_parser("run", help="실험 실행")
    ru.add_argument("configs", nargs="+")
    ru.add_argument("--out", default="results")
    ru.add_argument("--limit", type=int, default=None, help="앞에서 N 문항만 (빠른 점검용)")

    rp = sub.add_parser("report", help="결과표 생성")
    rp.add_argument("--results", default="results")
    rp.add_argument("--metric", default="recall@5")
    rp.add_argument("--baseline", default=None)

    a = ap.parse_args(argv)

    if a.cmd == "collect":
        from .law_api import fetch_law, get_oc
        from .schema import write_jsonl

        oc = get_oc()
        names = [l.strip() for l in _path(a.list).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        laws = []
        for n in names:
            try:
                law = fetch_law(n, oc, raw_dir=ROOT / "data" / "raw")
                print(f"  ✓ {law.name}: 조문 {len(law.provisions)}개")
                laws.append(law)
            except Exception as e:
                print(f"  ✗ {n}: {e}")
        write_jsonl(_path(a.out), laws)
        print(f"저장: {a.out} ({len(laws)}/{len(names)})")

    elif a.cmd == "build-qa":
        from .qa_builder import build_draft
        from .schema import load_laws, load_qa, write_jsonl

        mix = {k: float(v) for k, v in (p.split("=") for p in a.mix.split(","))}
        items = build_draft(load_laws(_path(a.laws)), a.n, mix, seed=a.seed, model=a.model)
        out = _path(a.out)
        if a.append and out.exists():
            old = load_qa(out)
            seen = {q.qid for q in old}
            items = old + [q for q in items if q.qid not in seen]
        write_jsonl(out, items)
        print(f"저장: {a.out} ({len(items)}건). 다음: python -m ragbench review")

    elif a.cmd == "review":
        from .qa_builder import review
        from .schema import load_laws

        review(_path(a.qa), load_laws(_path(a.laws)))

    elif a.cmd == "stats":
        from collections import Counter

        from .schema import load_qa

        items = load_qa(_path(a.qa))
        cnt, ver = Counter(q.qtype for q in items), Counter(q.qtype for q in items if q.verified)
        print(f"{'유형':<14}{'전체':>6}{'검수':>6}{'평균 겹침':>10}")
        for t in sorted(cnt):
            ov = [q.lexical_overlap for q in items if q.qtype == t and q.lexical_overlap is not None]
            avg = f"{sum(ov) / len(ov):.2f}" if ov else "-"
            print(f"{t:<14}{cnt[t]:>6}{ver[t]:>6}{avg:>10}")
        print(f"{'합계':<14}{len(items):>6}{sum(ver.values()):>6}")

    elif a.cmd == "run":
        from .runner import run

        for cfg in a.configs:
            run(cfg, out_dir=a.out, limit=a.limit)

    elif a.cmd == "report":
        from .report import build_report

        md = build_report(_path(a.results), metric=a.metric, baseline=a.baseline)
        (_path(a.results) / "REPORT.md").write_text(md, encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()
