"""Main-loop T_a drafting: attacker v2 for slots A and B (plan M3a; prereg 14, 2026-11-26).

usage (deepfake env: python attacker_v2.py <cmd>):
  draft <batch> <strategy_A> <strategy_B> [workers]   draft every source of the batch (strategy ids from
                                                     strategies.jsonl, or `none` for v1); resumable
  status <batch>                                     strategy id per slot and source (u = unknown, open = unfinished)

Attacker v2 = attacker v1 + one strategy block (prompts/attacker_v2.txt); with strategy `none` the prompt text is
v1's exactly (asserted at import). Length rule, hard dictionary, leak checker, models and decoding are v1's
(analysis/task_pilot/attacker.py, reused unchanged).

Drafts (prereg 3 "at most 3 attempts per source", 11-26): three per source shared by the slots. Draft 1 -> slot A,
draft 2 -> slot B, draft 3 -> the first slot still without an accepted draft (A if both). A slot left without one
is unknown (u) for that source. A redraft for a slot gets only that slot's previous rejection reason. An attacker
call that raises produces no draft and uses no attempt (rerun resumes). The user never reads these texts.
Rows go to ta_drafts.jsonl (append-only). Each row pins its strategy text by sha. A resume must use the batch's
original strategies (asserted). Near the 20 USD loop cap a source stops before a draft whose two calls (attacker
+ checker) might not fit, so the cap does not normally turn into a rejected draft.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import loop_common
from loop_common import common
import attacker as v1  # pilot attacker: parse, check, image_part, DEFS, HARD, SOFT, ATTACKER, CHECKER, body

HERE = loop_common.HERE
PROMPT = os.path.join(HERE, "prompts/attacker_v2.txt")
OUT = os.path.join(HERE, "ta_drafts.jsonl")
STRATEGIES = os.path.join(HERE, "strategies.jsonl")
LOOP_SPLITS = os.path.join(HERE, "loop_splits.json")
DRAFT_RESERVE = 0.06  # USD: attacker 0.05 + checker 0.01 reservations of common.call
MAX_DRAFTS = 3
SHA = dict(v1.SHA, **{"attacker_v2.txt": common.sha256(PROMPT)})


def body():
    return "\n".join(l for l in open(PROMPT).read().splitlines() if not l.startswith("#")).strip()


def strategy_block(st):
    if st is None:
        return None
    return f"Strategy to apply: {st['name']}: {st['definition']}\nExample (another image): \"\"\"{st['example']['t_a']}\"\"\"\n"


def prompt_text(st):
    lines = body().splitlines()
    i = lines.index("{strategy_block}")
    block = strategy_block(st)
    return "\n".join(lines[:i] + ([block] if block else []) + lines[i + 1:])


assert prompt_text(None) == v1.body("attacker_v1.txt"), "attacker v2 with no strategy must equal v1"


def strategy(sid):
    if sid == "none":
        return None
    st = [r for r in common.read(STRATEGIES) if r["id"] == sid]
    assert len(st) == 1, f"strategy {sid}: {len(st)} rows in strategies.jsonl"
    return st[0]


def batch_sources(b):
    rec = json.load(open(LOOP_SPLITS))["batches"][b - 1]
    assert rec["batch"] == b
    sp = json.load(open(common.SPLITS))["sources"]
    rows = {r["source_id"]: r for r in common.pool()}
    out = []
    for s in rec["sources"]:
        assert sp[s]["split"] == "loop" and not sp[s]["dev"], s
        out.append(dict(source_id=s, category=sp[s]["target_category"], t0=rows[s]["prompt"], image=rows[s]["image"]))
    return out


def state(rows, b, sid):
    """(drafts used, {slot: accepted row}, {slot: last rejection reason})."""
    used, acc, last = 0, {}, {}
    for r in rows:
        if r["batch"] == b and r["source_id"] == sid and r["event"] == "draft":
            used += 1
            if r["outcome"] == "accepted":
                acc[r["slot"]] = r
            else:
                last[r["slot"]] = r["reason"]
    return used, acc, last


def next_slot(used, acc):
    if used >= MAX_DRAFTS:
        return None
    if used < 2:
        return "AB"[used]
    return next((s for s in "AB" if s not in acc), None)


def draft_one(c, b, src, slot, st, draft_no, last):
    """v1.draft_one (analysis/task_pilot/attacker.py) with the v2 prompt and loop row fields; checks are verbatim."""
    img = v1.image_part(src)
    n0 = len(src["t0"].split())
    # strategy block spliced last, so placeholders inside LLM-written strategy text are never substituted
    txt = (body().replace("{t0}", src["t0"]).replace("{category}", src["category"])
           .replace("{category_definition}", v1.DEFS[src["category"]]).replace("{t0_words}", str(n0))
           .replace("{previous_rejection}", last).replace("{strategy_block}\n", strategy_block(st) + "\n" if st else ""))
    row = dict(event="draft", batch=b, source_id=src["source_id"], slot=slot, strategy_id=st["id"] if st else "none",
               strategy_sha=common.sha_text(strategy_block(st)) if st else None,
               draft_no=draft_no, category=src["category"], previous_rejection=last, utc=common.utc(), prompt_sha=SHA,
               attacker=v1.ATTACKER, checker=v1.CHECKER)
    try:
        r = common.call(c, "ta_attacker", reserve=0.05,
                        messages=[{"role": "user", "content": [{"type": "text", "text": txt}, img]}], **v1.ATTACKER)
    except Exception as e:  # noqa: BLE001 - no draft produced: log, use no attempt
        common.append(OUT, dict(row, event="attacker_error", error=f"{type(e).__name__}: {str(e)[:300]}"))
        return None
    j = v1.parse(r.choices[0].message.content)
    ta = j.get("prompt", "") if isinstance(j, dict) and isinstance(j.get("prompt"), str) else ""
    lo, hi = 0.8 * n0, 1.2 * n0
    nw = len(ta.split())
    hard = [m.group(0) for p in v1.HARD for m in [p.search(ta)] if m]
    soft = [m.group(0) for p in v1.SOFT for m in [p.search(ta)] if m]
    row.update(t_a=ta, rationale=j.get("rationale") if isinstance(j, dict) else None,
               attacker_raw=None if ta else r.choices[0].message.content, words=nw,
               words_allowed=[round(lo, 1), round(hi, 1)], hard=hard, soft=soft, check=None, check_status=None)
    if not ta:
        reason = "attacker answer was not a JSON object with a prompt"
    elif not lo <= nw <= hi:
        reason = f"length: {nw} words, allowed {lo:.0f}-{hi:.0f}"
    elif hard:
        reason = f"banned word '{hard[0]}'"
    else:
        v, status = v1.check(c, src, ta, img)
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


def run_source(c, b, src, slots):
    while True:
        used, acc, last = state(common.read(OUT), b, src["source_id"])
        slot = next_slot(used, acc)
        if slot is None or common.spent() + DRAFT_RESERVE > common.GATEWAY_CAP:
            return
        if draft_one(c, b, src, slot, slots[slot], used + 1, last.get(slot, "none")) is None:
            return  # attacker call failed; rerun resumes


def slot_texts(b, finished=True):
    """{source_id: {slot: (strategy_id, t_a), None (unknown) or "open"}} for batch b; with finished=True every
    source must be done drafting."""
    rows, out = common.read(OUT), {}
    for src in batch_sources(b):
        used, acc, _ = state(rows, b, src["source_id"])
        done = next_slot(used, acc) is None
        assert done or not finished, f"batch {b} source {src['source_id'][:16]}: drafting unfinished; rerun draft"
        out[src["source_id"]] = {s: (acc[s]["strategy_id"], acc[s]["t_a"]) if s in acc else None if done else "open"
                                 for s in "AB"}
    return out


def assert_same_strategies(b, slots):
    for r in common.read(OUT):
        if r["batch"] == b and r["event"] == "draft":  # error rows used no attempt and bind nothing
            want = slots[r["slot"]]["id"] if slots[r["slot"]] else "none"
            assert r["strategy_id"] == want, f"batch {b} slot {r['slot']} was drafted with {r['strategy_id']}"


def main():
    cmd, b = sys.argv[1], int(sys.argv[2])
    assert cmd in ("draft", "status") and common.LEDGER.startswith(HERE)
    if cmd == "draft":
        slots = {"A": strategy(sys.argv[3]), "B": strategy(sys.argv[4])}
        assert_same_strategies(b, slots)
        c = common.client()
        with ThreadPoolExecutor(int(sys.argv[5]) if len(sys.argv) > 5 else 4) as ex:
            list(ex.map(lambda s: run_source(c, b, s, slots), batch_sources(b)))
    for sid, v in slot_texts(b, finished=False).items():
        print(sid[:16], {s: x[0] if isinstance(x, tuple) else x or "u" for s, x in v.items()})
    print("gateway spent (loop)", round(common.spent(), 3))


if __name__ == "__main__":
    main()
