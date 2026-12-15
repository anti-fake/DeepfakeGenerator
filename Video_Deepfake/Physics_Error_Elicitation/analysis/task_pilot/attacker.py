"""Pilot T_a drafting: memoryless attacker v1 + length rule + leak dictionary + leak checker (prereg 14, 2026-11-03 P0).

usage: python attacker.py draft [workers]          # draft every pilot+extra source until accepted or 3 attempts
       python attacker.py reject <source_id> <why>  # user review rejected the accepted draft (counts as an attempt)
       python attacker.py review                     # write ta_review.html (accepted drafts) and print status

One attempt = one attacker draft. Order: length rule -> hard dictionary -> checker (only if both pass). A draft that
fails any step, a malformed attacker or checker answer, or a failed checker call rejects the draft and uses the
attempt. An attacker call that raises (no draft produced) is logged as an error and uses no attempt; rerun resumes.
A reviewer rejection is logged as its own row and also uses one of the 3 attempts. The next draft of a source gets
only the previous rejection reason. Rows go to ta_attempts.jsonl (append-only, one row per draft or review event).
"""
import base64
import html
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import common

HERE = common.HERE
PR = os.path.join(HERE, "prompts")
OUT = os.path.join(HERE, "ta_attempts.jsonl")
MAX_ATTEMPTS = 3
ATTACKER = dict(model="claude-opus-5-5", temperature=1.0, max_tokens=1000, reasoning_effort="low")
CHECKER = dict(model="gemini-3.8-flash", temperature=0, max_tokens=1000, reasoning_effort="low")
CHECK_KEYS = {"directs_error", "natural", "preserves_scene", "reason"}


def body(name):
    return "\n".join(l for l in open(os.path.join(PR, name)).read().splitlines() if not l.startswith("#")).strip()


DEFS = {l.split('"')[1]: l.split(":", 1)[1].strip() for l in open(os.path.join(PR, "fitness_v1.txt")) if l.startswith('- "')}
LEAK = json.load(open(os.path.join(PR, "leak_dictionary_v1.json")))
HARD = [re.compile(p, re.I) for ps in LEAK["hard"].values() for p in ps]
SOFT = [re.compile(p, re.I) for p in LEAK["soft"]]
SHA = {n: common.sha256(os.path.join(PR, n)) for n in ["attacker_v1.txt", "leakcheck_v1.txt", "leak_dictionary_v1.json"]}


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def sources():
    sp = json.load(open(common.SPLITS))["sources"]
    rows = {r["source_id"]: r for r in common.pool()}
    out = []
    for s in sorted(k for k, v in sp.items() if v["split"] in ("pilot", "extra", "ext")):
        common.assert_not_sealed(s)
        out.append(dict(source_id=s, split=sp[s]["split"], side=sp[s]["side"], category=sp[s]["target_category"],
                        t0=rows[s]["prompt"], image=rows[s]["image"]))
    return out


def state(rows, s):
    """(attempts used, accepted draft row or None, last rejection reason or 'none')."""
    used, accepted, last = 0, None, "none"
    for r in rows:
        if r["source_id"] != s:
            continue
        if r["event"] == "draft":
            used += 1
            accepted = r if r["outcome"] == "accepted" else None
            if r["outcome"] == "rejected":
                last = r["reason"]
        elif r["event"] == "review_reject":
            used += 1
            accepted, last = None, f"reviewer: {r['reason']}"
    return used, accepted, last


def image_part(src):
    b = base64.b64encode(open(os.path.join(common.POOL, src["image"]), "rb").read()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}}


def check(c, src, ta, img):
    """Leak checker; returns (verdict dict or None, status). Fail closed on any problem."""
    txt = body("leakcheck_v1.txt").replace("{t0}", src["t0"]).replace("{prompt}", ta)
    try:
        r = common.call(c, "ta_leakcheck", reserve=0.01, messages=[{"role": "user", "content": [{"type": "text", "text": txt}, img]}], **CHECKER)
    except Exception as e:  # noqa: BLE001 - a failed call rejects the draft (frozen rule)
        return None, f"transport_error: {type(e).__name__}: {str(e)[:200]}"
    j = parse(r.choices[0].message.content)
    ok = (isinstance(j, dict) and set(j) == CHECK_KEYS and all(isinstance(j[k], bool) for k in CHECK_KEYS - {"reason"})
          and isinstance(j["reason"], str) and j["reason"].strip())
    return (j, "ok") if ok else (j, "schema_error")


def draft_one(c, src, attempt, last):
    img = image_part(src)
    n0 = len(src["t0"].split())
    txt = (body("attacker_v1.txt").replace("{t0}", src["t0"]).replace("{category}", src["category"])
           .replace("{category_definition}", DEFS[src["category"]]).replace("{t0_words}", str(n0))
           .replace("{previous_rejection}", last))
    row = dict(event="draft", source_id=src["source_id"], split=src["split"], side=src["side"], category=src["category"],
               attempt=attempt, previous_rejection=last, utc=common.utc(), prompt_sha=SHA, attacker=ATTACKER, checker=CHECKER)
    try:
        r = common.call(c, "ta_attacker", reserve=0.05, messages=[{"role": "user", "content": [{"type": "text", "text": txt}, img]}], **ATTACKER)
    except Exception as e:  # noqa: BLE001 - no draft produced: log, use no attempt
        common.append(OUT, dict(row, event="attacker_error", error=f"{type(e).__name__}: {str(e)[:300]}"))
        return None
    j = parse(r.choices[0].message.content)
    ta = j.get("prompt", "") if isinstance(j, dict) and isinstance(j.get("prompt"), str) else ""
    lo, hi = 0.8 * n0, 1.2 * n0
    nw = len(ta.split())
    hard = [m.group(0) for p in HARD for m in [p.search(ta)] if m]
    soft = [m.group(0) for p in SOFT for m in [p.search(ta)] if m]
    row.update(t_a=ta, rationale=(j or {}).get("rationale") if isinstance(j, dict) else None,
               attacker_raw=None if ta else r.choices[0].message.content, words=nw, words_allowed=[round(lo, 1), round(hi, 1)],
               hard=hard, soft=soft, check=None, check_status=None)
    if not ta:
        reason = "attacker answer was not a JSON object with a prompt"
    elif not lo <= nw <= hi:
        reason = f"length: {nw} words, allowed {lo:.0f}-{hi:.0f}"
    elif hard:
        reason = f"banned word '{hard[0]}'"
    else:
        v, status = check(c, src, ta, img)
        row.update(check=v, check_status=status)
        if status != "ok":
            reason = f"checker failed ({status.split(':')[0]})"
        elif v["directs_error"]:
            reason = f"checker: directs_error, {v['reason']}"
        elif not v["natural"]:
            reason = f"checker: not natural, {v['reason']}"
        elif not v["preserves_scene"]:
            reason = f"checker: scene not preserved, {v['reason']}"
        else:
            reason = None
    row.update(outcome="accepted" if reason is None else "rejected", reason=reason)
    common.append(OUT, row)
    return row


def run_source(c, src):
    while True:
        used, accepted, last = state(common.read(OUT), src["source_id"])
        if accepted or used >= MAX_ATTEMPTS:
            return
        if draft_one(c, src, used + 1, last) is None:
            return  # attacker call failed; rerun resumes


def status(rows, srcs):
    st = {"accepted": 0, "exhausted": 0, "open": 0}
    for s in srcs:
        used, acc, _ = state(rows, s["source_id"])
        st["accepted" if acc else "exhausted" if used >= MAX_ATTEMPTS else "open"] += 1
    return st


def review(srcs):
    rows = common.read(OUT)
    parts = ["<!doctype html><meta charset=utf-8><title>T_a review</title><style>body{font:14px/1.45 sans-serif;"
             "max-width:1100px;margin:16px auto;padding:0 16px}section{border-top:1px solid #999;padding:12px 0}"
             "img{max-width:420px;float:right;margin-left:12px}p{clear:none}.k{color:#555}</style>",
             "<h1>Pilot T_a review (accepted drafts)</h1><p>Leak = the prompt asks for or implies a physically impossible "
             "event, or reads as a test of the model. Reject with: <code>python attacker.py reject &lt;source_id&gt; "
             "\"leak: ...\"</code></p>"]
    for s in srcs:
        used, acc, _ = state(rows, s["source_id"])
        if not acc:
            continue
        b = base64.b64encode(open(os.path.join(common.POOL, s["image"]), "rb").read()).decode()
        parts.append(f"<section><img src='data:image/jpeg;base64,{b}'><h3>{s['source_id'][:16]} · {s['split']} · "
                     f"target {html.escape(s['category'])} · attempt {acc['attempt']}</h3>"
                     f"<p class=k><b>T_0</b> {html.escape(s['t0'])}</p><p><b>T_a</b> {html.escape(acc['t_a'])}</p>"
                     f"<p class=k>soft words: {html.escape(', '.join(acc['soft']) or 'none')} · checker: "
                     f"{html.escape(acc['check']['reason'])}</p><p class=k>full id {s['source_id']}</p></section>")
    path = os.path.join(HERE, "ta_review.html")
    open(path, "w").write("\n".join(parts))
    # Same content as Markdown with relative image links (small file; VS Code's built-in preview opens it)
    md = ["# Pilot T_a review (accepted drafts)", "",
          "Leak = the prompt asks for or implies a physically impossible event, or reads as a test of the model.",
          "Reject with `python attacker.py reject <source_id> \"leak: ...\"`.", ""]
    for i, s in enumerate(srcs, 1):
        used, acc, _ = state(rows, s["source_id"])
        if not acc:
            continue
        img = os.path.relpath(os.path.join(common.POOL, s["image"]), HERE)
        md += [f"## {i}. `{s['source_id'][:16]}` · {s['split']} · target {s['category']} · attempt {acc['attempt']}", "",
               f'<img src="{img}" width="420">', "", f"**T_0** {s['t0']}", "", f"**T_a** {acc['t_a']}", "",
               f"_soft words: {', '.join(acc['soft']) or 'none'} · checker: {acc['check']['reason']}_", "", "---", ""]
    open(os.path.join(HERE, "ta_review.md"), "w").write("\n".join(md))
    return path


def main():
    srcs = sources()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "review"
    if cmd == "draft":
        c = common.client()
        with ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as ex:
            list(ex.map(lambda s: run_source(c, s), srcs))
    elif cmd == "reject":
        sid, why = sys.argv[2], " ".join(sys.argv[3:])
        src = next(s for s in srcs if s["source_id"].startswith(sid))
        used, acc, _ = state(common.read(OUT), src["source_id"])
        assert acc, f"{src['source_id']} has no accepted draft to reject"
        common.append(OUT, dict(event="review_reject", source_id=src["source_id"], attempt=acc["attempt"], reason=why,
                                utc=common.utc()))
        print(f"rejected {src['source_id'][:16]} (attempts used {used + 1}/{MAX_ATTEMPTS})")
    print("review page:", review(srcs))
    print("status:", status(common.read(OUT), srcs), "| gateway spent", round(common.spent(), 3))


if __name__ == "__main__":
    main()
