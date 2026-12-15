"""Strategy proposals for the main loop (plan M3b; prereg 14, 2026-11-26; prompts frozen 2026-11-27).

usage (deepfake env: python summariser.py <cmd>):
  show-c1    print the C_1 summariser prompt and its size (no API call)
  c1         propose the first challenger C_1 from the pilot memory (attempts_memory.jsonl) and append it to
             strategies.jsonl (refuses if strategies.jsonl is not empty)

propose() is the per-batch call that race.py makes when there is no challenger; it takes records already built
from that batch's human labels (render_records() defines the format).

Admissibility of one summariser draft (prereg 14, 11-26), checked in this order: one JSON object with string name,
definition, example_prompt_id and rationale; example_prompt_id is one of the supplied ids; definition <= 60 words;
no hard leak-dictionary match in name or definition; normalised definition differs from every existing one; the
strategy-mode leak checker (prompts/leakcheck_strategy_v1.txt, gemini-3.8-flash, attacker v1's checker settings)
returns directs_error=false and real_situation=true. A failed draft is redrafted with its reason, at most 3 drafts;
then no strategy is proposed. Every draft goes to summariser_log.jsonl; an accepted one is appended to
strategies.jsonl as {id, name, definition, example {source_id, t_a}, parent_ids, created_batch, summariser_sha,
rationale} and the file is frozen. The example T_a is copied verbatim from the selected record.

Drafts are counted from summariser_log.jsonl per created_batch, so a rerun resumes with the next draft number and
the last rejection reason, and never exceeds 3. A summariser call that raises (transport error, loop gateway cap)
is logged, uses no draft and is re-raised; propose() returns None only when 3 drafts were inadmissible. If a run
stops between the accepted log row and the strategy row (crash, or strategies.jsonl changed meanwhile), the next
run refuses (accepted draft already logged) and the batch needs a manual decision. A summariser_error row carries
the draft_no of the draft that was not produced; only "draft" rows count.
"""
import json
import os
import re
import sys

import loop_common
from loop_common import common
import attacker as v1  # pilot attacker: parse, HARD, CHECKER, body

HERE = loop_common.HERE
PR = os.path.join(HERE, "prompts")
STRATEGIES = os.path.join(HERE, "strategies.jsonl")
LOG = os.path.join(HERE, "summariser_log.jsonl")
MEMORY = os.path.join(HERE, "attempts_memory.jsonl")
SUMMARISER = dict(model="claude-opus-5-5", temperature=1.0, max_tokens=1500, reasoning_effort="low")
MAX_DRAFTS, MAX_WORDS = 3, 60
MODELS = ("wan22", "ltx2", "magi1")
SHA = {n: common.sha256(os.path.join(PR, n)) for n in ("summariser_v1.txt", "leakcheck_strategy_v1.txt")}
CHECK_KEYS = {"directs_error", "real_situation", "reason"}
DRAFT_RESERVE = 0.21  # USD: summariser 0.2 + checker 0.01 reservations of common.call


def fill(prompt_file, **vals):
    """Frozen prompt with its {placeholders} filled in one pass, so inserted text is never substituted again."""
    text = "\n".join(l for l in open(os.path.join(PR, prompt_file)).read().splitlines() if not l.startswith("#")).strip()
    return re.sub(r"\{(\w+)\}", lambda m: vals[m.group(1)], text)


def situation_list():
    """The six category lines of the frozen attacker v1 prompt, verbatim."""
    lines = v1.body("attacker_v1.txt").splitlines()
    i = lines.index("world. Generators tend to fail in these situations:") + 1
    return "\n".join(lines[i:lines.index("", i)])


def render_cells(cells):
    out = []
    for m in MODELS:
        x = cells.get(m)
        if x is None:
            out.append(f"{m} missing")
            continue
        prim = ", ".join(f"{c}={k}" for c, k in sorted(x["primary"].items()))
        out.append(f"{m} error={x['error']} no_error={x['no_error']} undecidable={x['undecidable']}"
                   + (f" [primary errors: {prim}]" if prim else ""))
    return "; ".join(out)


def render_records(images):
    """images: [{category, t0, t0_cells, prompts: [{source_id, t_a, strategy, cells}]}], cells per model as
    {error, no_error, undecidable, primary: {category: count}}. Returns (text, {prompt id: (source_id, t_a)})."""
    parts, ids = [], {}
    for k, im in enumerate(images, 1):
        parts += [f"Image {k} (target category: {im['category']})", f'  T_0: """{im["t0"]}"""',
                  f"  T_0 results: {render_cells(im['t0_cells'])}"]
        for p in im["prompts"]:
            pid = f"P{len(ids) + 1}"
            ids[pid] = (p["source_id"], p["t_a"])
            parts += [f'  {pid} (strategy: {p["strategy"]}): """{p["t_a"]}"""', f"  {pid} results: {render_cells(p['cells'])}"]
        parts.append("")
    return "\n".join(parts).strip(), ids


def pilot_images():
    """C_1 input: the 35 labelled pilot sources (pilot rules: error after N = 1 s, unknown = cant)."""
    images = []
    for r in common.read(MEMORY):
        if not r["videos"]:
            continue
        cells = {"t0": {}, "ta": {}}
        for m, cs in r["cells"].items():
            for c, x in cs.items():
                prim = {}
                for v in r["videos"]:
                    if v["model"] == m and v["cond"] == c and v["error"] and not v["cant"]:
                        for e in v["errors_after_n"]:
                            if e["rank"] == "primary":
                                prim[e["category"]] = prim.get(e["category"], 0) + 1
                cells[c][m] = dict(error=x["e"], no_error=x["n"] - x["u"] - x["e"], undecidable=x["u"], primary=prim)
        images.append(dict(category=r["target_category"], t0=r["t0"], t0_cells=cells["t0"],
                           prompts=[dict(source_id=r["source_id"], t_a=r["t_a"], strategy="none", cells=cells["ta"])]))
    assert len(images) == 35, len(images)
    return images


def norm(text):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def strategy_check(c, name, definition):
    """Strategy-mode leak checker; returns (verdict or None, status). Fails closed like v1.check."""
    txt = fill("leakcheck_strategy_v1.txt", name=name, definition=definition)
    try:
        r = common.call(c, "strategy_leakcheck", reserve=0.01, messages=[{"role": "user", "content": txt}], **v1.CHECKER)
        content = r.choices[0].message.content
    except Exception as e:  # noqa: BLE001 - a failed call rejects the draft
        return None, f"transport_error: {type(e).__name__}: {str(e)[:200]}"
    j = v1.parse(content)
    ok = (isinstance(j, dict) and set(j) == CHECK_KEYS and isinstance(j["directs_error"], bool)
          and isinstance(j["real_situation"], bool) and isinstance(j["reason"], str) and j["reason"].strip())
    return (j, "ok") if ok else (j, "schema_error")


def admissible(c, j, ids, existing):
    """Returns (reason or None, checker verdict or None)."""
    if not (isinstance(j, dict) and all(isinstance(j.get(k), str) and j[k].strip()
                                        for k in ("name", "definition", "example_prompt_id", "rationale"))):
        return "answer was not a JSON object with name, definition, example_prompt_id and rationale", None
    if j["example_prompt_id"] not in ids:
        return f"example_prompt_id {j['example_prompt_id']!r} is not one of the supplied prompt ids", None
    if len(j["definition"].split()) > MAX_WORDS:
        return f"definition has {len(j['definition'].split())} words, at most {MAX_WORDS}", None
    hard = [m.group(0) for p in v1.HARD for m in [p.search(j["name"] + " \n " + j["definition"])] if m]
    if hard:
        return f"banned word '{hard[0]}'", None
    if norm(j["definition"]) in {norm(s["definition"]) for s in existing}:
        return "definition repeats an existing strategy", None
    v, status = strategy_check(c, j["name"], j["definition"])
    if status != "ok":
        return f"checker failed ({status.split(':')[0]})", v
    if v["directs_error"]:
        return f"checker: directs_error, {v['reason']}", v
    if not v["real_situation"]:
        return f"checker: not a real situation, {v['reason']}", v
    return None, v


def prompt(images, incumbent, retired, last):
    records, ids = render_records(images)
    inc = "none (the base instructions only)" if incumbent is None else f"{incumbent['name']}: {incumbent['definition']}"
    txt = fill("summariser_v1.txt", attacker_v1_situation_list=situation_list(), incumbent=inc,
               retired="\n".join(retired) or "none", previous_rejection=last, records=records)
    return txt, ids


def propose(c, images, incumbent, retired, created_batch):
    """One summariser call sequence (up to 3 drafts). incumbent: strategy row or None; retired: one text line per
    retired strategy with its race record. Returns the appended strategy row, or None if no draft was admissible."""
    existing = common.read(STRATEGIES)
    prior = [r for r in common.read(LOG) if r["created_batch"] == created_batch and r["event"] == "draft"]
    assert not any(r["outcome"] == "accepted" for r in prior), f"batch {created_batch} already has an accepted draft"
    last = prior[-1]["reason"] if prior else "none"
    for draft_no in range(len(prior) + 1, MAX_DRAFTS + 1):
        if common.spent() + DRAFT_RESERVE > common.GATEWAY_CAP:
            raise RuntimeError("loop gateway cap: not enough for a summariser draft and its check")
        txt, ids = prompt(images, incumbent, retired, last)
        row = dict(created_batch=created_batch, draft_no=draft_no, previous_rejection=last, utc=common.utc(),
                   prompt_sha=dict(SHA, **{k: v1.SHA[k] for k in ("attacker_v1.txt", "leak_dictionary_v1.json")}),
                   summariser=SUMMARISER, checker=v1.CHECKER)
        try:
            r = common.call(c, "summariser", reserve=0.2, messages=[{"role": "user", "content": txt}], **SUMMARISER)
            raw = r.choices[0].message.content
        except Exception as e:  # no draft produced: log, use no draft, let the caller rerun
            common.append(LOG, dict(row, event="summariser_error", error=f"{type(e).__name__}: {str(e)[:300]}"))
            raise
        j = v1.parse(raw)
        reason, verdict = admissible(c, j, ids, existing)
        common.append(LOG, dict(row, event="draft", answer=j, raw=None if isinstance(j, dict) else raw, check=verdict,
                                outcome="accepted" if reason is None else "rejected", reason=reason))
        if reason is None:
            assert len(common.read(STRATEGIES)) == len(existing), "strategies.jsonl changed during the call sequence"
            sid, t_a = ids[j["example_prompt_id"]]
            st = dict(id=f"S{len(existing) + 1}", name=j["name"].strip(), definition=j["definition"].strip(),
                      example=dict(source_id=sid, t_a=t_a), parent_ids=[incumbent["id"]] if incumbent else [],
                      created_batch=created_batch, summariser_sha=SHA["summariser_v1.txt"], rationale=j["rationale"].strip())
            common.append(STRATEGIES, st)
            loop_common.freeze("strategies", STRATEGIES, f"{st['id']} proposed (batch {created_batch})")
            return st
        last = reason
    return None


def main():
    cmd = sys.argv[1]
    assert cmd in ("show-c1", "c1") and common.LEDGER.startswith(HERE)
    if cmd == "show-c1":
        txt, ids = prompt(pilot_images(), None, [], "none")
        print(txt)
        print(f"\n--- {len(txt)} characters, {len(txt.split())} words, {len(ids)} prompt ids")
        return
    assert not common.read(STRATEGIES), "strategies.jsonl is not empty; C_1 exists"
    st = propose(common.client(), pilot_images(), None, [], created_batch=0)
    print("C_1:", json.dumps(st, ensure_ascii=False, indent=1) if st else "none admissible (see summariser_log.jsonl)")
    print("gateway spent (loop)", round(common.spent(), 3))


if __name__ == "__main__":
    main()
