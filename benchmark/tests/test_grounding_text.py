from ragbench.grounding import grounding, sentence_support
from ragbench.llm import agreement
from ragbench.text import bigram_tokens, lexical_overlap, sentence_spans

CTX = "금융회사는 전자금융사고가 발생한 날부터 5영업일 이내에 그 내용을 감독기관에 보고하여야 한다."


def test_exact_and_partial_support():
    assert sentence_support("5영업일 이내에 그 내용을 감독기관에 보고하여야 한다.", CTX) == 1.0
    assert sentence_support("사고 후 30일 안에 경찰에 신고하면 된다.", CTX) < 0.3


def test_grounding_counts_ungrounded_and_refusal():
    g = grounding("금융회사는 5영업일 이내에 감독기관에 보고해야 합니다. 위반하면 영업이 정지됩니다.", CTX)
    assert g["n"] == 2 and g["ungrounded"] == 1
    assert grounding("주어진 조문으로는 답할 수 없습니다.", CTX)["refusal"] is True


def test_text_utils():
    assert "영업" in bigram_tokens("5영업일")
    assert [ "가다.", "나다." ] == [ "가다. 나다."[s:e] for s, e in sentence_spans("가다. 나다.") ]
    assert lexical_overlap("감독기관에 보고 기한은?", CTX) > lexical_overlap("카드 잃어버리면?", CTX)


def test_agreement():
    a = agreement([2, 1, 0, 2], [2, 1, 0, 0])
    assert a["accuracy"] == 0.75 and 0 < a["kappa"] < 1
