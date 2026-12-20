"""Human audit of the hallucination judge (docs/PREREGISTRATION.md): a random sample of 60 test
answers, 20 per setup, checked by hand against the same rubric, blind to the setup and to the
judge's verdict.

    python tools/make_hallucination_audit.py      # writes experiments/hallucination_audit/{sample.json, audit.html}
    open experiments/hallucination_audit/audit.html   # label in the browser, then "Download"
    python scripts/audit_agreement.py experiments/hallucination_audit/human_audit.json

The sample is drawn with a fixed seed from the non-empty replies of the main test runs (all
seeds of a setup pooled), before the judge's verdicts are looked at, and shown in shuffled order.
"""

import hashlib
import html
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from complaints.data import read_jsonl  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from judge_hallucinations import is_empty_reply  # noqa: E402  (the same rule as the judge)

SETUPS = {"fewshot": "fewshot_k4_", "lora": "lora_r32_", "qlora": "qlora_r32_"}
PER_SETUP = 60 // len(SETUPS)
OUT = ROOT / "experiments" / "hallucination_audit"


def sample():
    texts = {r["id"]: r["text"] for r in read_jsonl(ROOT / "data/test/test.jsonl")}
    rng = random.Random(5113)
    items = []
    for setup, prefix in SETUPS.items():
        pool = []
        for f in sorted((ROOT / "experiments/predictions").glob(f"test__{prefix}*_s[0-9].jsonl")):  # as judged
            for p in read_jsonl(f):
                if not is_empty_reply(p.get("reply")):
                    pool.append({"setup": setup, "file": f.name, "id": p["id"], "language": p["language"],
                                 "text": texts[p["id"]], "reply": p["reply"]})
        if len(pool) < PER_SETUP:
            sys.exit(f"{setup}: only {len(pool)} non-empty replies")
        items += rng.sample(pool, PER_SETUP)
    rng.shuffle(items)
    for k, it in enumerate(items):
        it["k"] = k
    return items


PAGE = """<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><title>Проверка галлюцинаций</title>
<style>
body{font-family:-apple-system,system-ui,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#1f2328}
.rubric{background:#f6f8fa;border:1px solid #d0d7de;border-radius:8px;padding:10px 14px;font-size:.92rem}
.item{border:1px solid #d0d7de;border-radius:10px;padding:12px 14px;margin:14px 0}
.item.done{border-color:#1a7f37;background:#f3fbf5}
.lbl{font-size:.75rem;color:#57606a;text-transform:uppercase}.txt{margin:2px 0 8px 0;white-space:pre-wrap}
.reply{background:#eef7f6;border-left:4px solid #0f766e;padding:6px 10px;border-radius:6px}
label{margin-right:14px;cursor:pointer}.bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #d0d7de;z-index:2}
button{font-size:1rem;padding:6px 14px;border-radius:6px;border:1px solid #0f766e;background:#0f766e;color:#fff;cursor:pointer}
</style></head><body>
<h2>Проверка ответов на галлюцинации (60 шт.)</h2>
<div class="rubric"><b>Галлюцинация</b>, если в ответе есть хотя бы одно:<br>
<b>H-fact</b>: конкретная деталь, которой НЕТ в жалобе (номер заказа, сумма, дата/срок, имя, товар, который клиент не называл);<br>
<b>H-problem</b>: ответ про другую проблему или другой товар (например, извиняется за поломку, а жалоба про задержку);<br>
<b>H-done</b>: утверждает, что действие УЖЕ сделано, хотя поддержка не может этого знать («мы вернули деньги», «курьер уволен»). Обещание передать/проверить — нормально.<br>
<b>Не галлюцинация</b>: общее извинение, «передали команде», просьба уточнить детали.</div>
<div class="bar">Готово: <b id="n">0</b> / __N__ &nbsp; <button onclick="dl()">Скачать результат (JSON)</button>
 <span style="font-size:.85rem;color:#57606a">прогресс сохраняется в браузере</span></div>
__ITEMS__
<script>
const KEY="qoldau_audit___SHA__";
let st=JSON.parse(localStorage.getItem(KEY)||"{}");
function save(){localStorage.setItem(KEY,JSON.stringify(st));draw();}
function setv(k,v){st[k]=st[k]||{types:[]};st[k].verdict=v;if(v==="ok")st[k].types=[];save();}
function sett(k,t,on){st[k]=st[k]||{types:[]};const s=new Set(st[k].types);on?s.add(t):s.delete(t);st[k].types=[...s];
 if(on)st[k].verdict="hallucinated";save();}
function draw(){let n=0;document.querySelectorAll(".item").forEach(d=>{const k=d.dataset.k,r=st[k]||{};
 d.querySelectorAll("input[type=radio]").forEach(i=>i.checked=(r.verdict===i.value));
 d.querySelectorAll("input[type=checkbox]").forEach(i=>i.checked=(r.types||[]).includes(i.value));
 const ok=!!r.verdict;d.classList.toggle("done",ok);if(ok)n++;});document.getElementById("n").textContent=n;}
function dl(){const items=Object.entries(st).map(([k,v])=>({k:+k,verdict:v.verdict,types:v.types||[]}));
 const b=new Blob([JSON.stringify({sample_sha:"__SHA__",items},null,1)],{type:"application/json"});
 const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="human_audit.json";a.click();}
draw();
</script></body></html>"""


def item_html(it):
    k = it["k"]
    types = "".join(f'<label><input type="checkbox" value="{t}" onchange="sett({k},\'{t}\',this.checked)"> {t}</label>'
                    for t in ("H-fact", "H-problem", "H-done"))
    return (f'<div class="item" data-k="{k}"><div class="lbl">#{k + 1} · жалоба</div>'
            f'<div class="txt">{html.escape(it["text"])}</div><div class="lbl">ответ бота</div>'
            f'<div class="txt reply">{html.escape(it["reply"])}</div>'
            f'<label><input type="radio" name="v{k}" value="ok" onchange="setv({k},\'ok\')"> нормально</label>'
            f'<label><input type="radio" name="v{k}" value="hallucinated" onchange="setv({k},\'hallucinated\')"> '
            f'галлюцинация</label> &nbsp; {types}</div>')


def main():
    items = sample()
    OUT.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(items, ensure_ascii=False, indent=1)
    sha = hashlib.sha256(blob.encode()).hexdigest()[:12]
    (OUT / "sample.json").write_text(blob, encoding="utf-8")
    page = PAGE.replace("__N__", str(len(items))).replace("__SHA__", sha)
    page = page.replace("__ITEMS__", "\n".join(item_html(it) for it in items))
    (OUT / "audit.html").write_text(page, encoding="utf-8")
    print(f"{len(items)} items, sample {sha}: {OUT / 'audit.html'}")


if __name__ == "__main__":
    main()
