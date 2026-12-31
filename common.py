"""팀과 혼자 하는 AI가 함께 쓰는 것들: 모델, 리뷰 찾기 도구, 검사, 순위표."""
import json
import os
import re
from pathlib import Path
from typing import Literal

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain.tools import tool
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# ── 숫자로 정한 규칙 (AI에게 부탁하지 않고 코드로 막는다) ──
MAX_TOPICS = 5       # 조장이 나눌 수 있는 불만 주제 수
SEARCH_LIMIT = 3     # 일꾼 한 명이 '리뷰 찾기'를 쓸 수 있는 횟수
MAX_REDO = 1         # 다시 맡길 수 있는 횟수

COORDINATOR_MODEL = os.getenv("COORDINATOR_MODEL", "gpt-5.6-terra")  # 조장: 큰 모델
WORKER_MODEL = os.getenv("WORKER_MODEL", "gpt-5.6-luna")             # 일꾼: 작은 모델

ROOT = Path(__file__).parent


def make_model(role):
    """role 이 'worker' 면 작은 모델, 아니면 큰 모델을 만든다."""
    name = WORKER_MODEL if role == "worker" else COORDINATOR_MODEL
    return ChatOpenAI(model=name, use_responses_api=True, timeout=180, max_retries=2)


def load_inputs():
    return json.loads((ROOT / "data" / "inputs.json").read_text(encoding="utf-8"))["inputs"]


# ── AI가 채워야 하는 답안지 칸 ──
class Evidence(BaseModel):
    review_id: str = Field(description="리뷰 번호. 예: B03")
    quote: str = Field(description="그 리뷰에서 글자 그대로 옮긴 문장이나 구절")


class Finding(BaseModel):
    review_ids: list[str] = Field(description="이 불만이 들어 있는 리뷰 번호 전부")
    cause: str = Field(description="리뷰로 짐작할 수 있는 원인. 추측이면 추측이라고 쓴다")
    evidence: list[Evidence] = Field(description="근거 1~3개")
    severity: Literal[1, 2, 3] = Field(description="1 조금 불편, 2 다시 오기 망설여짐, 3 다시 안 올 정도")
    solution: str = Field(description="사장님이 바로 해 볼 수 있는 해결책 1~2개")
    not_found: str = Field(description="리뷰만으로 알 수 없는 점. 없으면 '없음'")


def make_search_tool(reviews):
    @tool
    def find_reviews(keyword: str) -> str:
        """전체 리뷰에서 단어가 들어 있는 리뷰를 찾는다. 단어 하나만 넣는다. 예: 연기"""
        hits = [f"{r['id']}: {r['text']}" for r in reviews if keyword.strip() and keyword.strip() in r["text"]]
        return "\n".join(hits) or "찾은 리뷰가 없습니다."
    return find_reviews


def run_agent(model, reviews, schema, system, user, limit):
    """도구를 쓰는 AI 하나를 돌리고 (답안지, 실제 도구 사용 횟수, 토큰) 을 돌려준다."""
    usage = UsageMetadataCallbackHandler()
    agent = create_agent(
        model,
        tools=[make_search_tool(reviews)],
        system_prompt=system,
        # 정해 둔 횟수를 넘는 검색은 실행되지 않는다
        middleware=[ToolCallLimitMiddleware(tool_name="find_reviews", run_limit=limit, exit_behavior="continue")],
        response_format=ToolStrategy(schema),
    )
    out = agent.invoke({"messages": [("user", user)]}, config={"callbacks": [usage], "recursion_limit": 60})
    calls = sum(1 for m in out["messages"]
                if m.type == "tool" and m.name == "find_reviews" and m.status != "error")
    return out["structured_response"], calls, count_tokens(usage)


def ask(model, schema, system, user):
    """도구 없이 한 번만 묻고 (답안지, 토큰) 을 돌려준다."""
    usage = UsageMetadataCallbackHandler()
    answer = model.with_structured_output(schema).invoke(
        [("system", system), ("user", user)], config={"callbacks": [usage]})
    return answer, count_tokens(usage)


def count_tokens(usage):
    return sum(u["total_tokens"] for u in usage.usage_metadata.values())


def as_lines(reviews):
    return "\n".join(f"{r['id']}: {r['text']}" for r in reviews)


# ── 코드로 하는 검사 ──
def _squash(text):
    return re.sub(r"\s+", " ", text).strip(" \"'“”‘’")


def quote_ok(ev, by_id):
    """근거 문장이 그 번호의 리뷰에 글자 그대로 있는지 본다."""
    quote = _squash(ev["quote"])
    return bool(quote) and quote in _squash(by_id.get(ev["review_id"], ""))


def rank_topics(topics, by_id):
    """가짜 번호와 확인 안 된 근거를 빼고, 건수 x 심각도로 순위를 매긴다."""
    rows = []
    for t in topics:
        ids = sorted({i for i in t["review_ids"] if i in by_id})
        if not ids:
            continue
        rows.append({**t, "review_ids": ids, "count": len(ids), "score": len(ids) * t["severity"],
                     "evidence": [e for e in t["evidence"] if quote_ok(e, by_id)],
                     "bad_quotes": sum(not quote_ok(e, by_id) for e in t["evidence"])})
    return sorted(rows, key=lambda r: (-r["score"], -r["count"], r["topic"]))


def missing_ids(topics, no_complaint, by_id):
    seen = set(no_complaint) | {i for t in topics for i in t["review_ids"]}
    return sorted(set(by_id) - seen)


def to_markdown(shop, rows, headline, first_action, closing):
    def cell(x):
        return str(x).replace("|", "/").replace("\n", " ")
    out = [f"# {shop}: 먼저 고칠 것 순위표", "", headline, ""]
    if rows:
        out += ["| 순위 | 불만 주제 | 건수 | 심각도 | 점수 | 해결책 |", "|---|---|---|---|---|---|"]
        out += [f"| {n} | {cell(r['topic'])} | {r['count']} | {r['severity']} | {r['score']} | {cell(r['solution'])} |"
                for n, r in enumerate(rows, 1)]
        out += ["", f"**가장 먼저 할 일:** {first_action}"]
        for n, r in enumerate(rows, 1):
            out += ["", f"## {n}. {r['topic']}", f"- 원인: {r['cause']}", f"- 해결책: {r['solution']}",
                    f"- 알 수 없는 점: {r['not_found']}", f"- 리뷰 번호: {', '.join(r['review_ids'])}"]
            out += [f"- 근거: \"{e['quote']}\" ({e['review_id']})" for e in r["evidence"]]
            if r["bad_quotes"]:
                out.append(f"- 주의: 원문에서 확인되지 않은 근거 {r['bad_quotes']}개를 뺐습니다")
    return "\n".join(out + ["", closing])
