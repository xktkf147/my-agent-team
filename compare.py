"""팀과 혼자 하는 AI를 같은 조건으로 돌려 비교표를 만든다.  실행: python compare.py"""
import json
import os
import sys
from getpass import getpass

import openai

import common as c
from baseline import run_single
from graph import run_team

REPEAT = 2  # 같은 입력도 결과가 매번 달라서 두 번씩 돌린다

# 지표 이름과, 그 값을 보는 이유
METRICS = {
    "사람과 비슷하게 나눈 정도(%)": "주제를 제대로 나눴는지 보려고. 사람이 나눈 주제와 리뷰 번호가 얼마나 겹치는지 계산",
    "진짜 근거 비율(%)": "없는 말을 지어냈는지 보려고. 최종 결과의 근거가 원문에 글자 그대로 있는 비율",
    "빠진 리뷰 수": "손님 의견을 놓쳤는지 보려고. 적을수록 좋음",
    "토큰": "비용을 보려고. 적을수록 쌈. 단, 큰 모델과 작은 모델은 토큰 하나의 값이 다름",
    "걸린 시간(초)": "동시에 일한 효과가 있는지 보려고",
    "도구 사용 횟수": "조건이 같았는지 확인하려고",
}


def topic_match(rows, human):
    """사람이 나눈 주제마다 가장 비슷한 AI 주제를 찾아 겹친 비율(교집합/합집합)을 평균 낸다."""
    truth = [set(v) for k, v in human.items() if k != "불만 없음"]
    mine = [set(r["review_ids"]) for r in rows]
    if not truth:
        return 100.0 if not mine else 0.0
    return 100 * sum(max((len(t & m) / len(t | m) for m in mine), default=0) for t in truth) / len(truth)


def measure(run, item):
    good = sum(len(r["evidence"]) for r in run["rows"])
    total = good + sum(r["bad_quotes"] for r in run["rows"])
    return dict(zip(METRICS, [round(topic_match(run["rows"], item["human_split"]), 1),
                              round(100 * good / total, 1) if total else None,
                              len(run["missing"]), run["tokens"], round(run["seconds"], 1), run["calls"]]))


def mean(values):
    values = [v for v in values if v is not None]
    return f"{sum(values) / len(values):,.1f}" if values else "-"


def clean_key(text):
    """보이지 않는 글자를 빼고, 같은 키를 여러 번 붙여 넣었으면 하나만 남긴다."""
    key = "".join(ch for ch in text if ch.isascii() and ch.isprintable() and not ch.isspace())
    for n in range(key.count("sk-"), 1, -1):
        size = len(key) // n
        if key == key[:size] * n:
            return key[:size]
    return key


def key_works(key):
    """돈이 들지 않는 요청으로 키가 맞는지만 본다."""
    try:
        openai.OpenAI(api_key=key, timeout=30).models.list()
    except openai.AuthenticationError:
        return False
    except openai.PermissionDeniedError:
        pass  # 목록 보기만 막힌 키일 수 있으니 계속한다
    return True


def get_key():
    """키를 세 번까지 물어본다. 입력한 키는 화면에 보이지 않고 파일에도 남지 않는다."""
    key = clean_key(os.getenv("OPENAI_API_KEY", ""))
    for turn in range(4):
        if key:
            print(f"키 {len(key)}글자를 받았어요. 확인하는 중...", flush=True)
            if key_works(key):
                os.environ["OPENAI_API_KEY"] = key
                print("키가 맞아요. 비교를 시작합니다.\n", flush=True)
                return True
            print("키가 맞지 않아요. 키 전체를 다시 복사해 주세요.\n", flush=True)
        if turn == 3:
            break
        key = clean_key(getpass("OpenAI API 키를 한 번만 붙여 넣고 엔터 (글자는 안 보여요): "))
    print("키를 확인하지 못해서 멈췄어요.")
    return False


def main():
    if not get_key():
        return 1
    out = c.ROOT / "output"
    out.mkdir(exist_ok=True)
    records = []
    for item in c.load_inputs():
        for n in range(1, REPEAT + 1):
            print(f"[{item['shop']}] {n}번째: 팀 실행 중...", flush=True)
            team = run_team(item["shop"], item["reviews"])
            print(f"[{item['shop']}] {n}번째: 혼자 실행 중...", flush=True)
            single = run_single(item["shop"], item["reviews"], budget=team["calls"])
            for run in (team, single):
                records.append({"shop": item["shop"], "run": n, "kind": run["kind"],
                                "metrics": measure(run, item), "detail": run})
                (out / f"{item['input_id']}_{n}_{run['kind']}.md").write_text(run["report"], encoding="utf-8")
            # 중간에 멈춰도 여기까지의 결과는 남는다
            (out / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"조장과 혼자: {c.COORDINATOR_MODEL} / 일꾼: {c.WORKER_MODEL} / 입력마다 {REPEAT}번 평균", "",
             "| 가게 | 방식 | " + " | ".join(METRICS) + " |", "|" + "---|" * (len(METRICS) + 2)]
    for item in c.load_inputs():
        for kind in ("팀", "혼자"):
            got = [r["metrics"] for r in records if r["shop"] == item["shop"] and r["kind"] == kind]
            lines.append(f"| {item['shop']} | {kind} | " + " | ".join(mean([g[m] for g in got]) for m in METRICS) + " |")
    lines += ["", "**지표를 고른 이유**"] + [f"- {k}: {v}" for k, v in METRICS.items()]
    text = "\n".join(lines)
    (out / "compare.md").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except openai.APIError as e:
        sys.exit(f"\n실행이 멈췄어요. 이 화면을 캡처해 주세요.\n{type(e).__name__}: {str(e)[:300]}")
