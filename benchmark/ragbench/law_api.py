"""국가법령정보센터 Open API 수집기.

  검색: https://www.law.go.kr/DRF/lawSearch.do?OC=..&target=law&type=JSON&query=법령명
  본문: https://www.law.go.kr/DRF/lawService.do?OC=..&target=law&type=JSON&MST=법령일련번호

OC 는 open.law.go.kr 에서 신청한 인증값(보통 가입 이메일의 @ 앞부분)이다. 환경변수 LAW_OC.

응답 JSON 은 항목이 하나뿐이면 list 대신 dict 로, 여러 줄이면 str 대신 list 로 오는 등
모양이 일정하지 않다. 그래서 파서는 _as_list / _as_text 로 전부 정규화한다.
원본은 data/raw/ 에 그대로 저장해 두니, 파싱이 이상하면 원본부터 보자.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from .schema import PID_SEP, Law, Provision

BASE = "https://www.law.go.kr/DRF"

_CIRCLED = {chr(0x2460 + i): i + 1 for i in range(20)}  # ①~⑳
_CIRCLED.update({chr(0x3251 + i): i + 21 for i in range(15)})  # ㉑~㉟
_HEADER_RE = re.compile(r"^\s*제\s*\d+\s*조(?:\s*의\s*\d+)?\s*(?:\([^)]*\))?\s*")
_DELETED_RE = re.compile(r"^\s*삭제\s*(?:<[^>]*>)?\s*$")


def _as_list(x) -> list:
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def _as_text(x) -> str:
    if x is None:
        return ""
    if isinstance(x, list):
        return "\n".join(_as_text(i) for i in x if i)
    return str(x).strip()


def _paragraph_no(s: str) -> int | None:
    s = (s or "").strip()
    if s and s[0] in _CIRCLED:
        return _CIRCLED[s[0]]
    m = re.match(r"\d+", s)
    return int(m.group()) if m else None


def _items_text(node: dict) -> str:
    """항/조문 아래의 호·목을 줄 단위 텍스트로."""
    lines = []
    for ho in _as_list(node.get("호")):
        lines.append(_as_text(ho.get("호내용")))
        for mok in _as_list(ho.get("목")):
            lines.append(_as_text(mok.get("목내용")))
    return "\n".join(l for l in lines if l)


def parse_law(raw: dict) -> Law:
    """lawService.do 응답(JSON) → Law."""
    body = raw.get("법령", raw)
    info = body.get("기본정보", {})
    name = _as_text(info.get("법령명_한글")) or _as_text(info.get("법령명한글"))
    law_id = _as_text(info.get("법령ID"))

    provisions: list[Provision] = []
    for unit in _as_list(body.get("조문", {}).get("조문단위")):
        if _as_text(unit.get("조문여부")) != "조문":  # "전문" = 장·절 제목
            continue
        no = _as_text(unit.get("조문번호"))
        branch = _as_text(unit.get("조문가지번호"))
        article = f"제{no}조" + (f"의{branch}" if branch and branch != "0" else "")
        title = _as_text(unit.get("조문제목"))
        head_body = _HEADER_RE.sub("", _as_text(unit.get("조문내용")), count=1).strip()
        if _DELETED_RE.match(head_body):
            continue

        paragraphs = _as_list(unit.get("항"))
        # 항 없이 호만 매달린 조문은 항 노드가 {"호": [...]} 하나로 오기도 한다
        real = [p for p in paragraphs if _as_text(p.get("항내용"))]
        if not real:
            text = "\n".join(t for t in (head_body, _items_text(unit), *(_items_text(p) for p in paragraphs)) if t)
            if text:
                provisions.append(Provision(f"{name}{PID_SEP}{article}", name, article, title, None, text))
            continue

        for i, p in enumerate(real, 1):
            no_p = _paragraph_no(_as_text(p.get("항번호"))) or i
            text = "\n".join(t for t in (_as_text(p.get("항내용")), _items_text(p)) if t)
            if _DELETED_RE.match(re.sub(r"^\s*\S\s*", "", text, count=1)):
                continue
            pid = f"{name}{PID_SEP}{article}{PID_SEP}{no_p}"
            provisions.append(Provision(pid, name, article, title, no_p, text))

    return Law(name=name, law_id=law_id, provisions=provisions)


# ── HTTP ──────────────────────────────────────────────


def _get_json(endpoint: str, params: dict, retries: int = 3) -> dict:
    url = f"{BASE}/{endpoint}?{urllib.parse.urlencode(params)}"
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                text = r.read().decode("utf-8")
            return json.loads(text)
        except json.JSONDecodeError as e:
            # 인증 실패 등은 HTML 로 온다
            raise RuntimeError(f"JSON 이 아닌 응답: {text[:300]}") from e
        except OSError as e:
            last = e
            time.sleep(2**attempt)
    raise RuntimeError(f"요청 실패: {url}") from last


def search_law(name: str, oc: str) -> dict | None:
    """법령명으로 검색해 현행 법령 하나를 고른다(이름 완전 일치 우선)."""
    res = _get_json("lawSearch.do", {"OC": oc, "target": "law", "type": "JSON", "query": name, "display": 20})
    hits = _as_list(res.get("LawSearch", {}).get("law"))
    if not hits:
        return None
    exact = [h for h in hits if _as_text(h.get("법령명한글")) == name]
    return (exact or hits)[0]


def fetch_law(name: str, oc: str, raw_dir: str | Path | None = None) -> Law:
    hit = search_law(name, oc)
    if hit is None:
        raise LookupError(f"법령을 찾지 못함: {name}")
    mst = _as_text(hit.get("법령일련번호"))
    raw = _get_json("lawService.do", {"OC": oc, "target": "law", "type": "JSON", "MST": mst})
    if raw_dir:
        p = Path(raw_dir) / f"{name}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    return parse_law(raw)


def get_oc() -> str:
    oc = os.getenv("LAW_OC", "").strip()
    if not oc:
        raise SystemExit("LAW_OC 환경변수(국가법령정보센터 Open API 인증값)가 필요합니다. .env.example 참고")
    return oc
