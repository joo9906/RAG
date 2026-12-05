"""검색 지표 + 부트스트랩 신뢰구간.

모든 지표는 조문 ID 기준이다. 청크가 정답 조문을 담고 있으면(schema.gold_covered) 맞힌 것.
답 없음 유형(gold=[])은 검색 지표에서 뺀다.

- Recall@k : 정답 조문 중 상위 k 안에서 잡힌 비율 (멀티홉처럼 정답이 여럿이면 부분 점수)
- Hit@k    : 정답 조문이 하나라도 잡혔나
- MRR      : 정답을 담은 첫 청크 순위의 역수
- nDCG@k   : 아직 안 잡힌 정답을 새로 담은 청크만 gain 1 (같은 조문을 담은 중복 청크로 점수 부풀리기 방지)
"""

from __future__ import annotations

import math
import random
from statistics import mean

from .schema import gold_covered


def score_question(gold: list[str], ranked_pids: list[list[str]], ks: list[int]) -> dict[str, float]:
    """ranked_pids[i] = i 번째 검색 결과 청크가 담은 pid 목록."""
    out: dict[str, float] = {}
    first_hit_rank = None
    found: set[str] = set()
    gains: list[int] = []
    for rank, pids in enumerate(ranked_pids, 1):
        new = {g for g in gold if g not in found and gold_covered(pids, g)}
        gains.append(1 if new else 0)
        if new and first_hit_rank is None:
            first_hit_rank = rank
        found |= new
        for k in ks:
            if rank == k:
                out[f"recall@{k}"] = len(found) / len(gold)
                out[f"hit@{k}"] = float(bool(found))
    for k in ks:  # 결과가 k 개보다 적을 때
        out.setdefault(f"recall@{k}", len(found) / len(gold))
        out.setdefault(f"hit@{k}", float(bool(found)))
        dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))
        idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
        out[f"ndcg@{k}"] = dcg / idcg
    out["mrr"] = 1 / first_hit_rank if first_hit_rank else 0.0
    return out


def bootstrap_ci(values: list[float], n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """(평균, 하한, 상한). 질문 200개 수준이면 3%p 안팎 차이는 신뢰구간 안에 들어가기 쉽다."""
    if not values:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    m = len(values)
    means = sorted(mean(rng.choices(values, k=m)) for _ in range(n))
    return mean(values), means[int(n * alpha / 2)], means[int(n * (1 - alpha / 2)) - 1]


def paired_bootstrap(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> dict[str, float]:
    """같은 질문 위에서 두 실험(b - a) 차이의 신뢰구간과, 차이가 0 이하로 나오는 비율(p 근사)."""
    if len(a) != len(b):
        raise ValueError("두 실험의 질문 수가 다릅니다 (같은 qa 셋으로 돌렸는지 확인)")
    if not a:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p": float("nan")}
    rng = random.Random(seed)
    d = [y - x for x, y in zip(a, b)]
    m = len(d)
    boots = sorted(mean(rng.choices(d, k=m)) for _ in range(n))
    diff = mean(d)
    p = sum(1 for x in boots if (x <= 0 if diff > 0 else x >= 0)) / n
    return {"diff": diff, "lo": boots[int(n * 0.025)], "hi": boots[int(n * 0.975) - 1], "p": p}


def aggregate(rows: list[dict], metric_keys: list[str]) -> dict:
    """rows: [{qtype, <metric>: v, ...}] → {"overall": {...}, "by_type": {qtype: {...}}}."""

    def summarize(rs):
        res = {"n": len(rs)}
        for key in metric_keys:
            vals = [r[key] for r in rs if r.get(key) is not None]
            if vals:
                m, lo, hi = bootstrap_ci(vals)
                res[key] = {"mean": m, "lo": lo, "hi": hi}
        return res

    by_type: dict[str, list[dict]] = {}
    for r in rows:
        by_type.setdefault(r["qtype"], []).append(r)
    return {"overall": summarize(rows), "by_type": {t: summarize(rs) for t, rs in sorted(by_type.items())}}
