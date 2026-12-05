"""샘플(가상 법령)로 run → report 전 과정이 돌아가는지."""
import json

from ragbench.qa_builder import candidates
from ragbench.report import build_report
from ragbench.runner import ROOT, run
from ragbench.schema import load_laws


def test_sample_pipeline(tmp_path):
    for cfg in ("sample_fixed_bm25", "sample_article_bm25"):
        s = run(ROOT / f"configs/{cfg}.yaml", out_dir=tmp_path)
        assert s["n_questions"] == 8
        assert s["retrieval"]["overall"]["n"] == 7  # 답 없음 1건 제외
    s = json.loads((tmp_path / "sample_article_bm25/summary.json").read_text(encoding="utf-8"))
    assert s["retrieval"]["overall"]["recall@5"]["mean"] > 0.5
    md = build_report(tmp_path, baseline="sample_fixed_bm25")
    assert "sample_article_bm25" in md and "paired" in md


def test_qa_candidates_find_multihop_and_exception():
    c = candidates(load_laws(ROOT / "data/sample/laws.jsonl")[0])
    golds = [g for _, g in c["multihop"]]
    assert ["샘플전자금융법:제4조:2", "샘플전자금융법:제3조"] in golds
    assert ["샘플전자금융법:제6조:1", "샘플전자금융법:제5조"] in golds
    assert any(g == ["샘플전자금융법:제4조:2"] for _, g in c["exception"])
