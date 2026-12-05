from ragbench.chunkers import ArticleChunker, FixedChunker, SentenceChunker, covered_pids, render
from ragbench.runner import ROOT
from ragbench.schema import load_laws

LAW = load_laws(ROOT / "data/sample/laws.jsonl")[0]
ALL = {p.pid for p in LAW.provisions}


def test_render_spans_match_text():
    r = render(LAW)
    for (s, e, pid), p in zip(r.spans, LAW.provisions):
        assert r.text[s:e] == p.text and pid == p.pid


def test_article_chunks_cover_whole_articles():
    chunks = ArticleChunker(level="article").chunk(LAW)
    assert len(chunks) == 6  # 조 6개
    c3 = next(c for c in chunks if "제3조(접근매체의 관리)" in c.text)
    assert c3.pids == ["샘플전자금융법:제3조:1", "샘플전자금융법:제3조:2"]
    assert {p for c in chunks for p in c.pids} == ALL


def test_paragraph_level_repeats_header():
    chunks = ArticleChunker(level="paragraph").chunk(LAW)
    assert len(chunks) == len(LAW.provisions)
    c = next(c for c in chunks if c.pids == ["샘플전자금융법:제4조:2"])
    assert "제4조(금융회사의 책임)" in c.text and c.text.startswith("[샘플전자금융법]")


def test_long_article_split_keeps_all_provisions():
    chunks = ArticleChunker(level="article", max_chars=120).chunk(LAW)
    assert {p for c in chunks for p in c.pids} == ALL
    assert all(len(c.text) < 400 for c in chunks)


def test_fixed_and_sentence_cover_everything():
    for ch in (FixedChunker(size=150, overlap=30), SentenceChunker(max_chars=150)):
        chunks = ch.chunk(LAW)
        assert {p for c in chunks for p in c.pids} == ALL, ch.kind


def test_cover_rule_ignores_tiny_overlap():
    r = render(LAW)
    s, e, pid = r.spans[1]  # 제2조
    assert pid not in covered_pids(r, e - 3, e + 50)  # 끝 3글자만 걸침
    assert pid in covered_pids(r, s, s + (e - s) // 2 + 1)


def test_context_header_toggle():
    c = FixedChunker(size=150, overlap=30, context_header=False).chunk(LAW)[0]
    assert not c.text.startswith("[")
