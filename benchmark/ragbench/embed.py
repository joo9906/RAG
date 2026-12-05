"""sentence-transformers 임베딩 + 디스크 캐시. 같은 모델·같은 텍스트는 다시 계산하지 않는다."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache" / "emb"


@lru_cache(maxsize=4)
def _model(name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError("dense 검색/semantic 청킹은 pip install sentence-transformers 가 필요합니다") from e
    return SentenceTransformer(name)


def encode(model: str, texts: list[str], prefix: str = "", batch_size: int = 32, cache: bool = True) -> list[list[float]]:
    """정규화된 임베딩(코사인 = 내적). e5 계열은 prefix 로 'query: ' / 'passage: ' 를 넘긴다."""
    import numpy as np

    texts = [prefix + t for t in texts]
    key = hashlib.sha1((model + "\x00" + "\x00".join(texts)).encode("utf-8")).hexdigest()
    path = CACHE_DIR / f"{key}.npy"
    if cache and path.exists():
        return np.load(path)
    vecs = _model(model).encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 200)
    vecs = np.asarray(vecs, dtype="float32")
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
    return vecs
