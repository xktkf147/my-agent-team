"""데모 화면.  실행: python app.py"""
import os
from html import escape

import gradio as gr

import common as c
from graph import run_team

INPUTS = {i["shop"]: i for i in c.load_inputs()}
CSS = """
.tl{display:grid;grid-template-columns:minmax(90px,170px) 1fr 60px;gap:6px 10px;align-items:center;font-size:14px}
.tl .track{position:relative;height:18px;background:rgba(128,128,128,.15);border-radius:4px}
.tl .bar{position:absolute;top:0;height:18px;border-radius:4px;background:#2f6fdb}
.tl .bar.boss{background:#d9822b}.tl .bar.bad{background:#c0392b}
.box{border:1px solid rgba(128,128,128,.35);border-radius:8px;padding:12px 14px;margin:10px 0;font-size:14px;line-height:1.6}
.box hr{margin:8px 0;border:0;border-top:1px solid rgba(128,128,128,.35)}
.box pre{white-space:pre-wrap;font:inherit;margin:2px 0 8px}
"""


def timeline(run):
    items = [(s["name"], s["start"], s["end"], "boss") for s in run["steps"]]
    items += [(f"② {r['topic']}" + (" (다시)" if r["round"] else ""), r["start"], r["end"], "bad" if r["error"] else "")
              for r in run["results"]]
    total = max(run["seconds"], 0.01)
    html = ["<div class='tl'>"]
    for name, a, b, kind in sorted(items, key=lambda x: x[1]):
        html.append(f"<div>{escape(name)}</div><div class='track'><div class='bar {kind}' style='left:{100*a/total:.1f}%;"
                    f"width:{max(100*(b-a)/total, .6):.1f}%'></div></div><div>{b-a:.1f}초</div>")
    return "".join(html) + "</div><p>주황색은 조장, 파란색은 일꾼, 빨간색은 실패한 일꾼입니다.</p>"


def workers(run):
    html = []
    for r in run["results"]:
        e = lambda x: escape(str(x))
        got = (f"<b>실패:</b> {e(r['error'])}" if r["error"] else
               f"<b>찾은 리뷰:</b> {e(', '.join(r['review_ids']) or '없음')}<br><b>심각도:</b> {r['severity']}"
               f"<br><b>원인:</b> {e(r['cause'])}<br><b>해결책:</b> {e(r['solution'])}<br><b>알 수 없는 점:</b> {e(r['not_found'])}"
               f"<br><b>근거:</b> " + " / ".join(f"“{e(v['quote'])}” ({e(v['review_id'])})" for v in r["evidence"]))
        html.append(f"<div class='box'><b>일꾼 {e(r['task_id'])}: {e(r['topic'])}</b>{' (다시 맡김)' if r['round'] else ''}"
                    f"<br>도구 {r['calls']}번, 토큰 {r['tokens']:,}, {r['end']-r['start']:.1f}초<hr>"
                    f"<b>받은 지시</b><pre>{e(r['instruction'])}</pre><b>받은 리뷰:</b> {e(', '.join(r['assigned']))}"
                    f"<hr><b>돌려준 결과</b><br>{got}</div>")
    return "".join(html) or "<p>불만이 없어서 일꾼을 부르지 않았습니다.</p>"


def show_reviews(shop):
    return "\n".join(r["text"] for r in INPUTS[shop]["reviews"])


def go(name, text, key):
    lines = [x.strip() for x in (text or "").splitlines() if x.strip()]
    if not lines:
        raise gr.Error("리뷰를 한 줄에 하나씩 넣어 주세요.")
    if len(lines) > 200:
        raise gr.Error("리뷰는 200개까지 넣을 수 있어요.")
    if key and key.strip():
        os.environ["OPENAI_API_KEY"] = key.strip()  # 켜져 있는 동안만 기억하고 파일에 쓰지 않는다
    if not os.getenv("OPENAI_API_KEY"):
        raise gr.Error("OpenAI API 키를 넣어 주세요.")
    reviews = [{"id": f"R{n:02d}", "text": x} for n, x in enumerate(lines, 1)]
    try:
        run = run_team(name or "우리 가게", reviews)
    except Exception as e:
        raise gr.Error(f"실행하지 못했어요. 키와 모델 이름을 확인해 주세요. ({type(e).__name__}: {str(e)[:150]})") from e
    tasks = [[t["task_id"], t["topic"], len(t["review_ids"]), t["instruction"]] for t in run["tasks"]]
    redo = "\n".join(f"- {x}" for x in run["redo_log"]) or "다시 맡긴 일이 없습니다."
    info = (f"리뷰 {len(reviews)}개, 일꾼 {len(run['results'])}번 출동, 도구 {run['calls']}번, "
            f"토큰 {run['tokens']:,}, {run['seconds']:.1f}초, 빠진 리뷰 {len(run['missing'])}개")
    return info, run["report"], tasks, workers(run), redo, timeline(run)


with gr.Blocks(title="음식점 리뷰 분석 팀") as demo:
    gr.Markdown("# 음식점 리뷰 분석 팀\n리뷰를 넣으면 AI 팀이 나눠 읽고 **먼저 고칠 것 순위표**를 만듭니다.")
    first = list(INPUTS)[1]
    with gr.Row():
        with gr.Column():
            shop = gr.Dropdown(list(INPUTS), value=first, label="연습용 가게 고르기 (지어낸 리뷰)", allow_custom_value=False)
            name = gr.Textbox(first, label="가게 이름")
            key = gr.Textbox(label="OpenAI API 키 (이미 넣었다면 비워 두세요)", type="password")
        text = gr.Textbox(show_reviews(first), label="리뷰 (한 줄에 하나씩, 직접 바꿔도 됩니다)", lines=12, max_lines=12)
    button = gr.Button("분석 시작", variant="primary")
    info = gr.Markdown()
    with gr.Tab("결과"):
        report = gr.Markdown()
    with gr.Tab("조장이 나눈 일"):
        tasks = gr.Dataframe(headers=["번호", "주제", "리뷰 수", "지시"], wrap=True, interactive=False)
    with gr.Tab("일꾼이 한 일"):
        cards = gr.HTML()
    with gr.Tab("다시 맡긴 일"):
        redo = gr.Markdown()
    with gr.Tab("시간 막대"):
        bars = gr.HTML()
    shop.change(lambda s: (s, show_reviews(s)), shop, [name, text])
    button.click(go, [name, text, key], [info, report, tasks, cards, redo, bars])

if __name__ == "__main__":
    demo.launch(css=CSS)
