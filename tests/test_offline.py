"""돈을 쓰지 않는 시험. 가짜 AI를 끼워 구조만 확인한다.  실행: python tests/test_offline.py"""
import json, sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
import common as c, graph, baseline, compare

ITEM = {}          # 지금 시험하는 가게
MODE = {}          # 일부러 낼 고장
LIVE = {"now": 0, "max": 0}
LOCK = threading.Lock()


class Fake(BaseChatModel):
    names: list = []
    @property
    def _llm_type(self): return "fake"
    def bind_tools(self, tools, **kw):
        return Fake(names=[getattr(t, "name", None) or t.get("name") or t["function"]["name"] for t in tools])
    def with_structured_output(self, schema, **kw):
        def answer(_):
            if schema is graph.Summary:
                return graph.Summary(headline="요약", first_action="할 일", closing="끝")
            h = ITEM["human_split"]
            drop = MODE.get("forget")
            ts = [graph.Task(topic=k, instruction=f"{k}만 분석", review_ids=[i for i in v if i != drop] + ["Z99"])
                  for k, v in h.items() if k != "불만 없음"]
            return graph.Plan(tasks=ts, no_complaint_ids=[i for i in h.get("불만 없음", []) if i != drop])
        return RunnableLambda(answer)
    def _generate(self, messages, stop=None, run_manager=None, **kw):
        with LOCK:
            LIVE["now"] += 1; LIVE["max"] = max(LIVE["max"], LIVE["now"])
        time.sleep(.05)
        with LOCK: LIVE["now"] -= 1
        user = next(m.content for m in messages if m.type == "human")
        by = {r["id"]: r["text"] for r in ITEM["reviews"]}
        searched = sum(m.type == "tool" for m in messages)
        use = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        if searched < MODE.get("search", 1):
            call = {"name": "find_reviews", "args": {"keyword": "맛"}, "id": f"s{searched}"}
        else:
            again = "다시 할 이유" in user
            if MODE.get("crash") and MODE["crash"] in user.split("\n")[0] and not again: raise RuntimeError("고장")
            if MODE.get("all_down") and "WorkerAnswer" in self.names: raise RuntimeError("고장")
            def finding(ids):
                lie = MODE.get("lie") and not again
                return dict(review_ids=ids, cause="원인", severity=2, solution="해결", not_found="없음",
                            evidence=[dict(review_id=ids[0], quote="지어낸 말" if lie else by[ids[0]][:8])] if ids else [])
            if "WorkerAnswer" in self.names:
                ids = [x.split(":")[0] for x in user.split("맡은 리뷰:\n")[1].splitlines()]
                args = {**finding(ids), "no_complaint_ids": []}
            else:
                h = ITEM["human_split"]
                args = dict(topics=[{**finding(v), "topic": k} for k, v in h.items() if k != "불만 없음"],
                            no_complaint_ids=h["불만 없음"], headline="요약", first_action="할 일", closing="끝")
            call = {"name": self.names[-1], "args": args, "id": "final"}
        return ChatResult(generations=[ChatGeneration(message=AIMessage("", tool_calls=[call], usage_metadata=use, response_metadata={"model_name": "fake"}))])


c.make_model = lambda role: Fake()


def team(item, **mode):
    MODE.clear(); MODE.update(mode); ITEM.clear(); ITEM.update(item); LIVE.update(now=0, max=0)
    return graph.run_team(item["shop"], item["reviews"])


def main():
    A, B, C = c.load_inputs()
    r = team(C)
    assert len(r["tasks"]) == 5 and LIVE["max"] > 1, "일꾼이 동시에 일하지 않음"
    assert not r["redo_log"] and not r["missing"] and compare.measure(r, C)["사람과 비슷하게 나눈 정도(%)"] == 100
    assert r["tokens"] == 5 * 2 * 15
    print("통과: 일꾼 5명이 동시에 일함, 최대", LIVE["max"], "명")
    r = team(B, search=9)
    assert all(x["calls"] == c.SEARCH_LIMIT for x in r["results"]); print("통과: 도구는 3번에서 멈춤")
    r = team(B, lie=True)
    assert len(r["redo_log"]) == 4 and len(r["results"]) == 8 and all(not x["bad_quotes"] for x in r["rows"])
    print("통과: 지어낸 근거를 찾아 한 번 다시 맡김")
    r = team(B, crash="환기")
    assert len(r["redo_log"]) == 1 and not r["missing"]; print("통과: 한 명이 실패해도 나머지를 살리고 다시 맡김")
    r = team(B, forget="B02")
    assert r["redo_log"] == ["빠진 리뷰: B02"]; print("통과: 빠진 리뷰를 찾음")
    try:
        team(B, all_down=True)
    except RuntimeError as e:
        assert "모두 실패" in str(e); print("통과: 모두 실패하면 '불만 없음'이라고 하지 않고 멈춤")
    else:
        raise AssertionError("모두 실패했는데 끝까지 감")
    nice = {**A, "reviews": [x for x in A["reviews"] if x["id"] in A["human_split"]["불만 없음"]],
            "human_split": {"불만 없음": A["human_split"]["불만 없음"]}}
    assert team(nice)["rows"] == []; print("통과: 불만이 없는 가게도 끝까지 감")
    for budget in (0, 2):
        MODE.clear(); MODE["search"] = 5; ITEM.clear(); ITEM.update(B)
        s = baseline.run_single(B["shop"], B["reviews"], budget)
        assert s["calls"] == budget and not s["missing"]
    print("통과: 혼자 하는 AI도 같은 횟수에서 멈춤")


if __name__ == "__main__":
    main()
