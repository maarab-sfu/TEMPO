"""A page for checking by eye whether the answers computed from the labels are right. Shows no method's answers.

    python scripts/make_label_check.py     # -> outputs/questions/check/index.html

Red: the marked image of the question. Green: where the labels say the person is around the right answer.
"""
from collections import defaultdict
import html
import json
import random

from eval_chirla import FPS, read_truth
from eval_questions import BENCH, OUT, clock, draw_people, marked, read_frame
from make_questions import MEVA, joined

SAMPLE = {"leave": 10, "return": 10, "same": 10, "what": 10, "who": 5}  # visits: nothing a few pictures could show
PAGE = """<!doctype html><meta charset=utf-8><title>Label check</title><style>
body{font:16px/1.45 system-ui;max-width:1240px;margin:24px auto;padding:0 16px;color:#1c1c1c;background:#fff}
section{border-top:1px solid #ccc;padding:18px 0}figure{display:inline-block;margin:0 8px 8px 0}figcaption{font-size:14px;color:#444}
img{width:392px;max-width:100%}label{margin-right:18px;cursor:pointer}b{color:#12703a}#bar{position:sticky;top:0;background:#fff;padding:10px 0}
button{font:inherit;padding:6px 14px}</style><h1>Are the answers right?</h1>
<p>Each block has a question and the answer computed from the dataset's labels. Red marks the person asked about. Green is where
the labels say that person is around the answer. Choose <i>wrong</i> if the pictures contradict the answer, <i>can't tell</i> if they don't show enough.
Your choices are kept in this browser. When done, press <i>Save</i> and tell Claude; the file goes to your Downloads folder.</p>
<div id=bar><span id=count></span> <button onclick=save()>Save</button></div>%s<script>
const key='label-check',got=JSON.parse(localStorage[key]||'{}'),all=document.querySelectorAll('section');
function show(){count.textContent=Object.keys(got).length+' of '+all.length+' checked'}
document.querySelectorAll('input').forEach(i=>{if(got[i.name]==i.value)i.checked=true;i.onchange=()=>{got[i.name]=i.value;localStorage[key]=JSON.stringify(got);show()}});show();
function save(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(got,null,1)]));a.download='label_check.json';a.click()}
</script>"""


def meva_boxes(camera):
    folder = next(f for f, c in MEVA["test"] if c == camera)
    samples = json.loads((folder / f"gt_people_{camera}.json").read_text(encoding="utf-8"))["samples"]
    same, out = joined(samples), defaultdict(dict)
    for t, rows in samples.items():
        for row in rows:
            out[same[row[0]]][float(t)] = row[1:5]
    return out


def seconds(option):
    return 60 * int(option.split(":")[0]) + int(option.split(":")[1]) if ":" in option else None


def main():
    rng, folder = random.Random(1), OUT / "check"
    folder.mkdir(parents=True, exist_ok=True)
    questions = json.loads((BENCH / "people_questions_test.json").read_text(encoding="utf-8"))
    blocks, known = [], {}
    for kind, count in SAMPLE.items():
        mine = [q for q in questions if q["kind"] == kind]
        for q in rng.sample(mine, min(count, len(mine))):
            right, pictures = q["options"][q["answer"]], marked(q)
            if q["dataset"] == "chirla":
                truth = known.setdefault(q["video"], read_truth(q["group"], q["video"][len(q["group"]) + 1:])[0])
                t = seconds(right)
                around = [] if kind == "same" else ([t - 3, t - 1, t + 2, t + 4] if t is not None else
                                                    [q["duration"] - s for s in (60, 30, 10, 2)])
                if t is not None and kind != "same":  # the option is cut to whole seconds: add the labels' exact moment
                    inside = [f for f in range(int(t * FPS) + 1, int((t + 1) * FPS) + 2)
                              if q["person"] in list(truth.get(f, ([],))[0])]
                    around = sorted(around + [((inside[0] if kind == "return" else inside[-1]) - 1) / FPS])
                for s in (s for s in around if 0 <= s < q["duration"] - 0.5):
                    frame = round(s * FPS) + 1
                    ids, boxes = truth.get(frame, ([], []))
                    here = [{"label": "", "box": b.tolist()} for i, b in zip(ids, boxes) if i == q["person"]]
                    pictures.append((clock(s) + (": labelled here" if here else ": not in view, say the labels"),
                                     draw_people(read_frame(q["path"], s, frame), here, (0, 170, 60))))
            else:
                boxes = known.setdefault(q["video"], meva_boxes(q["video"]))[q["person"]]
                start, end = q["window"]
                middle = (start + end) / 2
                for s in sorted({max(0, start - 1), middle, min(end + 1, q["duration"] - 1)}):
                    near = min(boxes, key=lambda b: abs(b - s))
                    here = [{"label": "", "box": boxes[near]}] if abs(near - s) <= 1 else []
                    pictures.append((clock(s) + ": the person of the labels",
                                     draw_people(read_frame(q["path"], s), here, (0, 170, 60))))
            figures = ""
            for k, (text, image) in enumerate(pictures):
                image.resize((960, round(960 * image.height / image.width))).save(folder / f"{q['id']}_{k}.jpg", quality=82)
                figures += (f"<figure><a href='{q['id']}_{k}.jpg' target=_blank><img src='{q['id']}_{k}.jpg' loading=lazy></a>"
                            f"<figcaption>{html.escape(text)}</figcaption></figure>")
            choices = "".join(f"<label><input type=radio name='{q['id']}' value='{v}'> {v}</label>"
                              for v in ("right", "wrong", "can&#39;t tell"))
            blocks.append(f"<section><p>{len(blocks) + 1}. {html.escape(q['question'])}<br>Answer: <b>{html.escape(right)}</b>"
                          f" <small>(other options: {html.escape(', '.join(o for o in q['options'] if o != right))})</small></p>"
                          f"{figures}<p>{choices}</p></section>")
    (folder / "index.html").write_text(PAGE.replace("%s", "".join(blocks)), encoding="utf-8")
    print(len(blocks), "questions ->", folder / "index.html")


if __name__ == "__main__":
    main()
