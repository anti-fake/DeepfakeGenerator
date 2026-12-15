"""Rewards, race, strategy states, replicated lift, freeze, tallies and stop checks (plan M8; prereg 14, 11-23 to 11-29;
protocol: refine-logs/main-loop/FINAL_PROPOSAL.md).

usage (deepfake env: python reward.py <cmd>):
  slots <b>    strategy ids for slots A and B of batch b (pass them to attacker_v2.py draft b A B)
  close <b>    after review.py import b: cells, race outcome, state, tallies, stop checks -> race_log.jsonl; when no
               challenger remains and the loop goes on, the summariser proposes the next one (gateway, up to 3 drafts of
               about 0.05-0.12 USD each)
  report       state, R_j with full-panel bounds per identity, tallies, stop checks; no writes
  propose <b>  retry the summariser after batch b (when close's call failed; summariser.py resumes its drafts)
  freeze [1]   at stop: freeze the argmax-R_j policy into freeze_log.jsonl (refuses unless a stop condition holds;
               a gateway-only stop needs the user's go: freeze 1); once frozen, slots and close refuse
  selftest     synthetic traces of the state machine, race and R_j (no files)

Per video (main label only; re-judges never count): unknown u when the slot had no accepted draft (no job), generation
ended unknown, the reviewer chose "can't judge" or ticked "whole-video collapse", or layer 0 dropped it (a drop counts
only when its blind label has an error and collapse is unticked, 11-29). Otherwise error e iff the label has an error
(the page hides the first 5 frames, so every label time is after N, 11-25). Cell (b, s, m, cond) has n = K = 2.

Race (slot B is a challenger): L = e/2, U = (e + u)/2 per (s, m); d_lo = mean_s mean_m (L_B - U_A), d_hi = mean_s mean_m
(U_B - L_A) over all 10 sources x 3 models; WIN iff d_lo > 0, LOSS iff d_hi < 0, else TIE. States replayed from the
race log: start INCUMBENT none, CHALLENGER C_1; WIN twice -> challenger becomes incumbent, old incumbent retired; LOSS ->
challenger retired; TIE -> nothing. With no challenger the summariser proposes one after the batch (created_batch = b);
if none is admissible, slot B runs the incumbent and there is no race.

R_j (prereg 11-23 reward, available case): B_j = batches where j ran minus its first; cell (b, s, m) pools j's clips
(n = 4 when both slots were j); defined iff j and T_0 both have n - u > 0; c_{b,s} = mean over defined m of
e/(n-u)_j - e/(n-u)_T0; R_j = mean over (b, s) with >= 1 defined m. Full-panel bounds over all (b, s, m) of B_j with
fixed weights: [L_j - U_T0, U_j - L_T0]. Eligible iff |B_j| >= 1 and R_j defined. Freeze argmax R_j; ties: more (b, s)
pairs, then earlier created_batch (none = v1 is earliest). No eligible identity: freeze the incumbent, "unreplicated".

Tally (11-23): unique blind-confirmed T_a error videos (ta_a, ta_b) count toward 200/400; T_0 errors do not.
Human time (11-25): per review item, the sum of its saves' elapsed_s capped at 600 s, over all items of all batches.
Stop, checked between batches only: 400 confirmed, 60 h human time, a full batch no longer fits under the 3,500 credit
cap (ledger + max(393.6, costliest batch so far) > 3,500), or the 20 USD gateway cap would be passed by another batch
(spent + 1.2 > 20; prereg 11-23 says to ask the user then). The judge v1 batch-1 test (per source x model cell, the
slot with the higher mean S_e vs a random pick, ties scored as the random pick) is logged only: review.py always
shuffles at random, so a pass would need a review.py change and a prereg entry before it changes anything.
"""
import json
import os
import sys

import loop_common
from loop_common import common
import generate

HERE = loop_common.HERE
RACE_LOG = os.path.join(HERE, "race_log.jsonl")
MODELS = ("wan22", "ltx2", "magi1")
SLOT_COND = {"A": "ta_a", "B": "ta_b"}
K, CONFIRMED_GOAL, HUMAN_H, CREDIT_CAP, GATEWAY_CAP = 2, 400, 60.0, 3500.0, 20.0
BATCH_CREDIT, BATCH_USD, ITEM_CAP_S = 393.6, 1.2, 600.0


# ---------------------------------------------------------------- pure core

def race(cells, sources):
    """cells[(s, m, cond)] = (n, e, u). Returns (outcome, d_lo, d_hi)."""
    lo = hi = 0.0
    for s in sources:
        for m in MODELS:
            nA, eA, uA = cells[(s, m, "ta_a")]
            nB, eB, uB = cells[(s, m, "ta_b")]
            lo += eB / nB - (eA + uA) / nA
            hi += (eB + uB) / nB - eA / nA
    k = len(sources) * len(MODELS)
    lo, hi = lo / k, hi / k
    return ("WIN" if lo > 0 else "LOSS" if hi < 0 else "TIE"), lo, hi


def replay(rows, strategies):
    """State after the batches in rows (rows: batch, A, B, outcome or None). strategies: rows of strategies.jsonl.
    Returns dict(incumbent, challenger, wins, retired [(id, batch, reason)], history)."""
    by_batch = {}
    for st in strategies:
        by_batch.setdefault(st["created_batch"], []).append(st["id"])
    assert all(len(v) == 1 for v in by_batch.values()), "more than one strategy created after one batch"
    state = dict(incumbent="none", challenger=by_batch.get(0, [None])[0], wins=0, retired=[], history=[])
    for r in sorted(rows, key=lambda r: r["batch"]):
        b = r["batch"]
        assert r["A"] == state["incumbent"] and r["B"] == (state["challenger"] or state["incumbent"]), f"batch {b} slots"
        if state["challenger"] is not None:
            o = r["outcome"]
            if o == "WIN":
                state["wins"] += 1
                if state["wins"] == 2:
                    state["retired"].append((state["incumbent"], b, "replaced"))
                    state["incumbent"], state["challenger"], state["wins"] = state["challenger"], None, 0
            elif o == "LOSS":
                state["retired"].append((state["challenger"], b, "LOSS"))
                state["challenger"], state["wins"] = None, 0
        else:
            assert r["outcome"] is None, f"batch {b}: no challenger, no race"
        state["history"].append((b, r["A"], r["B"], r["outcome"]))
        if b in by_batch:
            assert state["challenger"] is None, f"strategy created after batch {b} while a challenger was active"
            state["challenger"] = by_batch[b][0]
    assert all(cb == 0 or cb in {r["batch"] for r in rows} for cb in by_batch if cb <= max([0] + [r["batch"] for r in rows])), \
        "a strategy was created after a batch that is not in the race log"
    return state


def slot_cells(cells, b, s, m, j, slots):
    """Pooled (n, e, u) of identity j at (b, s, m) over the slots it ran in."""
    n = e = u = 0
    for slot, ident in slots.items():
        if ident == j:
            x = cells[(b, s, m, SLOT_COND[slot])]
            n, e, u = n + x[0], e + x[1], u + x[2]
    return n, e, u


def replicated(cells, batches, j):
    """batches: {b: dict(slots={A: id, B: id}, sources=[...])}. Returns dict(R, pairs, excluded, lo, hi, B_j)."""
    ran = sorted(b for b, x in batches.items() if j in x["slots"].values())
    bj = ran[1:]
    cs, excluded, lo, hi, k = [], 0, 0.0, 0.0, 0
    for b in bj:
        for s in batches[b]["sources"]:
            d = []
            for m in MODELS:
                n, e, u = slot_cells(cells, b, s, m, j, batches[b]["slots"])
                n0, e0, u0 = cells[(b, s, m, "t0")]
                lo += e / n - (e0 + u0) / n0
                hi += (e + u) / n - e0 / n0
                k += 1
                if n - u > 0 and n0 - u0 > 0:
                    d.append(e / (n - u) - e0 / (n0 - u0))
                else:
                    excluded += 1
            if d:
                cs.append(sum(d) / len(d))
    return dict(R=sum(cs) / len(cs) if cs else None, pairs=len(cs), excluded=excluded, B_j=bj,
                lo=lo / k if k else None, hi=hi / k if k else None)


def choose(cells, batches, strategies, state):
    """Freeze decision: (identity, dict(label: replicated | unreplicated, bounds_separated: bool, or None when fewer
    than two identities are eligible), per-identity results). Retired identities stay eligible (the protocol freezes
    the argmax over every identity with replicated batches)."""
    created = {"none": -1, **{st["id"]: st["created_batch"] for st in strategies}}
    ids = sorted({j for x in batches.values() for j in x["slots"].values()})
    res = {j: replicated(cells, batches, j) for j in ids}
    elig = [j for j in ids if res[j]["B_j"] and res[j]["R"] is not None]
    if not elig:
        return state["incumbent"], dict(label="unreplicated", bounds_separated=None), res
    best = max(elig, key=lambda j: (res[j]["R"], res[j]["pairs"], -created[j]))
    sep = all(res[best]["lo"] > res[j]["hi"] for j in elig if j != best) if len(elig) > 1 else None
    return best, dict(label="replicated", bounds_separated=sep), res


# ---------------------------------------------------------------- data

def outcomes(b):
    """{video_id: 'e' | 'ok' | 'u'} for every job of batch b (main labels only) and the labels."""
    js = generate.jobs(b)
    st = generate.state(b, js)[0]
    labels = json.load(open(os.path.join(HERE, "review", f"labels_b{b}.json")))
    main = {r["video_id"]: r for r in labels if r["kind"] == "main"}
    assert "pending" not in st.values(), f"batch {b}: a video is pending or its file is gone"
    assert set(main) == {v for v, x in st.items() if x == "done"}, f"batch {b}: labels do not cover the generated videos"
    return {j["video_id"]: outcome(main.get(j["video_id"])) for j in js}, labels


def outcome(r):
    """'e' | 'ok' | 'u' for one main label row (None = no video)."""
    if r is None:
        return "u"
    err = bool(r["errors"])
    if r["layer0_drop"]:
        return "e" if err and not r["collapse"] else "u"
    return "u" if r["cant"] or r["collapse"] else "e" if err else "ok"


def batch_cells(b):
    """cells[(b, s, m, cond)] = (n, e, u) over the intended panel (a slot without a draft is all u)."""
    import attacker_v2
    out, _ = outcomes(b)
    cells = {}
    for src in attacker_v2.batch_sources(b):
        s = src["source_id"]
        for m in MODELS:
            for cond in ("t0", "ta_a", "ta_b"):
                vs = [out.get(f"{s[:16]}_{m}_{cond}_k{k}", "u") for k in range(K)]
                cells[(b, s, m, cond)] = (K, vs.count("e"), vs.count("u"))
    return cells


def race_log():
    return common.read(RACE_LOG)


def frozen():
    return [r for r in common.read(loop_common.FREEZE_LOG) if r["item"] == "frozen_policy"]


def slots(b, starting=True):
    import summariser
    prev = [r for r in race_log() if r["batch"] < b]
    assert len(prev) == b - 1, f"close batches 1..{b - 1} first"
    assert not frozen(), "the policy is frozen; the loop has ended"
    assert not starting or b == 1 or not tallies()[1], "a stop condition holds; run reward.py freeze"
    state = replay(prev, common.read(os.path.join(HERE, "strategies.jsonl")))
    if state["challenger"] is None and b > 1:  # no challenger only after 3 inadmissible drafts
        drafts = [r for r in common.read(summariser.LOG) if r["created_batch"] == b - 1 and r["event"] == "draft"]
        assert len(drafts) == summariser.MAX_DRAFTS and all(r["outcome"] == "rejected" for r in drafts), \
            f"proposal after batch {b - 1} unfinished; run reward.py propose {b - 1}"
    return dict(A=state["incumbent"], B=state["challenger"] or state["incumbent"]), state


def tallies():
    confirmed, secs = set(), 0.0
    for r in race_log():
        out, labels = outcomes(r["batch"])
        confirmed |= {x["video_id"] for x in labels if x["kind"] == "main" and x["condition"] in ("ta_a", "ta_b")
                      and out[x["video_id"]] == "e"}
        secs += sum(min(sum(x["elapsed_s"]), ITEM_CAP_S) for x in labels)
    credit, usd = generate.ledger_total(), common.spent()
    per = {}
    for x in common.read(generate.LEDGER):
        if x["event"] == "launch":
            per.setdefault(x["id"], x["batch"])
    costs = {}
    for x in common.read(generate.LEDGER):
        if x["event"] == "close" and x["id"] in per:
            costs[per[x["id"]]] = costs.get(per[x["id"]], 0.0) + x["credit"]
    need = max([BATCH_CREDIT] + list(costs.values()))  # the costliest batch so far (infra relaunches are charged)
    stop = [why for why, hit in (("400 confirmed", len(confirmed) >= CONFIRMED_GOAL),
                                 ("60 h human time", secs / 3600 >= HUMAN_H),
                                 ("credit: a full batch no longer fits", credit + need > CREDIT_CAP),
                                 ("gateway: another batch would pass 20 USD (ask the user)",
                                  usd + BATCH_USD > GATEWAY_CAP)) if hit]
    return dict(confirmed=len(confirmed), human_h=round(secs / 3600, 2), credit=round(credit, 1), usd=round(usd, 3)), stop


def judge_test(b, cells_b):
    """Batch-1 test (11-23): per (s, m) with S_e on both slots, the slot with the higher mean S_e vs a random pick."""
    import attacker_v2
    path = os.path.join(HERE, f"judge_b{b}.jsonl")
    se = {r["video_id"]: r["s_e"] for r in generate.read_rows(path)}
    top, rnd = [], []
    for src in attacker_v2.batch_sources(b):
        s = src["source_id"]
        for m in MODELS:
            rate, score = {}, {}
            for slot, cond in SLOT_COND.items():
                n, e, u = cells_b[(b, s, m, cond)]
                xs = [se.get(f"{s[:16]}_{m}_{cond}_k{k}") for k in range(K)]
                xs = [x for x in xs if x is not None]
                if n - u > 0 and xs:
                    rate[slot], score[slot] = e / (n - u), sum(xs) / len(xs)
            if len(rate) == 2:
                rnd.append((rate["A"] + rate["B"]) / 2)
                top.append(rnd[-1] if score["A"] == score["B"] else rate[max(score, key=score.get)])
    if not top:
        return dict(cells=0, passed=False)
    t, r = sum(top) / len(top), sum(rnd) / len(rnd)
    return dict(cells=len(top), top_rate=round(t, 4), random_rate=round(r, 4), passed=t > r)


# ---------------------------------------------------------------- commands

def close(b):
    assert b not in {r["batch"] for r in race_log()}, f"batch {b} already closed"
    assert not frozen(), "the policy is frozen; the loop has ended"
    sl, state = slots(b, starting=False)  # closing the batch that triggered a stop is allowed
    import attacker_v2
    srcs = [x["source_id"] for x in attacker_v2.batch_sources(b)]
    for r in common.read(attacker_v2.OUT):
        if r["batch"] == b and r["event"] == "draft":
            assert r["strategy_id"] == sl[r["slot"]], f"batch {b} slot {r['slot']} drafted with {r['strategy_id']}"
    cells = batch_cells(b)
    flat = {(s, m, c): v for (bb, s, m, c), v in cells.items()}
    o, lo, hi = race(flat, srcs) if state["challenger"] is not None else (None, None, None)
    row = dict(batch=b, A=sl["A"], B=sl["B"], outcome=o, d_lo=lo, d_hi=hi, utc=common.utc(),
               cells={f"{s}|{m}|{c}": v for (bb, s, m, c), v in cells.items()})
    if b == 1:
        row["judge_test"] = judge_test(b, cells)
    common.append(RACE_LOG, row)
    loop_common.freeze("race_log", RACE_LOG, f"batch {b} closed: {o}")
    new = replay(race_log(), common.read(os.path.join(HERE, "strategies.jsonl")))
    t, stop = tallies()
    print(f"batch {b}: A {sl['A']} B {sl['B']} -> {o} (d_lo {lo}, d_hi {hi}); incumbent {new['incumbent']}, "
          f"challenger {new['challenger']} (wins {new['wins']}); {t}; stop {stop or 'no'}")
    if new["challenger"] is None and not stop:
        propose(b, new)


def propose(b, state=None):
    """Summariser call for the next challenger from the last <= 2 batches (summariser.propose). Also a command, to
    retry after a failed call: batch b must be closed, with no challenger and no stop condition."""
    if state is None:
        assert b == max(r["batch"] for r in race_log()), f"batch {b} is not the last closed batch"
        state = replay(race_log(), common.read(os.path.join(HERE, "strategies.jsonl")))
        assert state["challenger"] is None and not tallies()[1], "a challenger exists or the loop has stopped"
    import attacker_v2
    import summariser
    strategies = {st["id"]: st for st in common.read(os.path.join(HERE, "strategies.jsonl"))}
    name = lambda j: "none" if j == "none" else strategies[j]["name"]  # noqa: E731
    images = []
    for r in [x for x in race_log() if x["batch"] in (b - 1, b)]:
        bb = r["batch"]
        cells = batch_cells(bb)
        out, labels = outcomes(bb)
        prim = {}
        for x in labels:
            if x["kind"] == "main" and out[x["video_id"]] == "e":
                cat = next(e["category"] for e in x["errors"] if e["rank"] == "primary")
                prim[x["video_id"]] = cat
        texts = attacker_v2.slot_texts(bb)

        def cellmap(s, cond):
            res = {}
            for m in MODELS:
                n, e, u = cells[(bb, s, m, cond)]
                p = {}
                for k in range(K):
                    c = prim.get(f"{s[:16]}_{m}_{cond}_k{k}")
                    if c:
                        p[c] = p.get(c, 0) + 1
                res[m] = dict(error=e, no_error=n - u - e, undecidable=u, primary=p)
            return res

        for src in attacker_v2.batch_sources(bb):
            s = src["source_id"]
            prompts = [dict(source_id=s, t_a=texts[s][slot][1], strategy=name(texts[s][slot][0]),
                            cells=cellmap(s, cond)) for slot, cond in SLOT_COND.items() if texts[s][slot]]
            images.append(dict(category=src["category"], t0=src["t0"], t0_cells=cellmap(s, "t0"),
                               prompts=prompts))

    def record(j):
        rs = [x for x in race_log() if j in (x["A"], x["B"])]
        return "; ".join(f"batch {x['batch']} as {'challenger' if x['B'] == j != x['A'] else 'incumbent'}: "
                         f"{'challenger ' + x['outcome'] if x['outcome'] else 'no race'}" + (f" (d {x['d_lo']:.3f} to {x['d_hi']:.3f})" if x["outcome"] else "")
                         for x in rs)
    retired = [f"{strategies[j]['name']}: {strategies[j]['definition']} (retired after batch {rb}: {why}; {record(j)})"
               for j, rb, why in state["retired"] if j != "none"]
    inc = None if state["incumbent"] == "none" else strategies[state["incumbent"]]
    print(f"summariser after batch {b}: up to {summariser.MAX_DRAFTS} claude-opus-5-5 drafts, about 0.05-0.12 USD each "
          f"(reserve up to {summariser.MAX_DRAFTS * summariser.DRAFT_RESERVE:.2f}); loop gateway {common.spent():.3f}", flush=True)
    st = summariser.propose(common.client(), images, inc, retired, created_batch=b)
    print(f"proposal after batch {b}: {st['id'] if st else 'none admissible (slot B runs the incumbent next batch)'}")


def report():
    strategies = common.read(os.path.join(HERE, "strategies.jsonl"))
    state = replay(race_log(), strategies)
    import attacker_v2
    cells, batches = {}, {}
    for r in race_log():
        cells.update(batch_cells(r["batch"]))
        batches[r["batch"]] = dict(slots=dict(A=r["A"], B=r["B"]),
                                   sources=[x["source_id"] for x in attacker_v2.batch_sources(r["batch"])])
    best, decision, res = choose(cells, batches, strategies, state) if batches else \
        (state["incumbent"], dict(label="unreplicated", bounds_separated=None), {})
    for r in race_log():  # recomputed cells must equal the ones logged at close
        assert {f"{s}|{m}|{c}": list(v) for (bb, s, m, c), v in cells.items() if bb == r["batch"]} == \
            {k: list(v) for k, v in r["cells"].items()}, f"batch {r['batch']}: cells changed since close"
    t, stop = tallies()
    print(json.dumps(dict(state={k: state[k] for k in ("incumbent", "challenger", "wins", "retired")},
                          history=state["history"], R=res, freeze=dict(policy=best, **decision), tallies=t, stop=stop),
                     indent=1))
    return best, decision, res, state, stop


def freeze_policy(gateway_only_ok=0):
    """Freeze at a stop. A gateway-only stop needs the user's explicit go (freeze 1), as prereg 11-23 says to ask."""
    assert not frozen(), "the policy is already frozen"
    best, decision, res, state, stop = report()
    assert stop, "no stop condition holds yet"
    assert gateway_only_ok or any(not w.startswith("gateway") for w in stop), "gateway stop only: ask the user, then freeze 1"
    import attacker_v2
    strategy = None if best == "none" else attacker_v2.strategy(best)
    block = attacker_v2.strategy_block(strategy) if strategy else None
    row = dict(item="frozen_policy", policy=best, **decision, R=res.get(best), R_all=res, pending=state["challenger"],
               strategy_sha=common.sha_text(block) if block else None,
               attacker=attacker_v2.v1.ATTACKER, checker=attacker_v2.v1.CHECKER, prompt_sha=attacker_v2.SHA,
               code_sha={n: common.sha256(p) for n, p in (("attacker_v2.py", attacker_v2.__file__),
                                                          ("attacker.py", attacker_v2.v1.__file__))},
               draft_procedure="attacker_v2.py, 3 drafts per source (single slot on the sealed set)", stop=stop,
               tallies=tallies()[0], race_log_sha=common.sha256(RACE_LOG), utc=common.utc(), head=common.head())
    common.append(loop_common.FREEZE_LOG, row)
    print("frozen:", best, decision, "- commit freeze_log.jsonl before opening the sealed set")


def selftest():
    S, M = ["s1", "s2"], MODELS
    full = lambda eA, eB, uA=0, uB=0: {(s, m, c): (2, e, u) for s in S for m in M  # noqa: E731
                                       for c, e, u in (("ta_a", eA, uA), ("ta_b", eB, uB))}
    assert race(full(0, 2), S)[0] == "WIN" and race(full(2, 0), S)[0] == "LOSS" and race(full(1, 1), S)[0] == "TIE"
    assert race(full(0, 1, uA=1), S)[0] == "TIE"  # unknowns delay: L_B - U_A = 0.5 - 0.5
    assert race(full(0, 2, uA=2), S)[0] == "TIE" and race(full(0, 0, uB=2), S)[0] == "TIE"  # never flip
    strat = [dict(id="S1", created_batch=0), dict(id="S2", created_batch=3), dict(id="S3", created_batch=4)]
    rows = lambda seq: [dict(batch=i + 1, A=a, B=b_, outcome=o) for i, (a, b_, o) in enumerate(seq)]  # noqa: E731
    st = replay(rows([("none", "S1", "WIN"), ("none", "S1", "TIE"), ("none", "S1", "WIN")]), strat)  # WIN-TIE-WIN
    assert st["incumbent"] == "S1" and st["challenger"] == "S2" and st["retired"] == [("none", 3, "replaced")]
    st = replay(rows([("none", "S1", "WIN"), ("none", "S1", "TIE"), ("none", "S1", "WIN"), ("S1", "S2", "LOSS")]), strat)
    assert st["challenger"] == "S3" and ("S2", 4, "LOSS") in st["retired"]  # LOSS retires, next proposal takes over
    st = replay(rows([("none", "S1", "LOSS"), ("none", "none", None)]), [dict(id="S1", created_batch=0)])
    assert st["incumbent"] == "none" and st["challenger"] is None  # no admissible proposal: both slots incumbent
    st = replay(rows([("none", "S1", "WIN")]), strat)
    assert st["challenger"] == "S1" and st["wins"] == 1  # stop here -> S1 is PENDING, still eligible
    try:
        replay(rows([("none", "S2", "WIN")]), strat)
        raise SystemExit("wrong slot not caught")
    except AssertionError:
        pass
    # R_j: identity j ran in batches 1-3 (B_j = 2, 3); both slots j in batch 3 pools n = 4; a failed prompt slot is u
    cells, batches = {}, {}
    for b, sl in ((1, dict(A="none", B="S1")), (2, dict(A="none", B="S1")), (3, dict(A="S1", B="S1"))):
        batches[b] = dict(slots=sl, sources=S)
        for s in S:
            for m in M:
                cells[(b, s, m, "t0")] = (2, 0, 0)
                cells[(b, s, m, "ta_a")] = (2, 1, 0)
                cells[(b, s, m, "ta_b")] = (2, 2, 0) if not (b == 2 and s == "s2") else (2, 0, 2)  # failed prompt
    r1 = replicated(cells, batches, "S1")
    assert r1["B_j"] == [2, 3] and r1["excluded"] == 3 and r1["pairs"] == 3
    assert abs(r1["R"] - (1 + 0.75 + 0.75) / 3) < 1e-12, r1  # batch 3 pools 3 errors of 4
    rn = replicated(cells, batches, "none")
    assert rn["B_j"] == [2] and abs(rn["R"] - 0.5) < 1e-12
    # full-panel bounds by hand: batch 2 s1 (L=U=1 for S1 vs T0 0), s2 all u (L=0, U=1); batch 3 pooled 3/4 both
    assert abs(r1["lo"] - (1 + 0 + 0.75 + 0.75) / 4) < 1e-12 and abs(r1["hi"] - (1 + 1 + 0.75 + 0.75) / 4) < 1e-12, r1
    best, decision, _ = choose(cells, batches, strat[:1], dict(incumbent="S1"))
    assert best == "S1" and decision == dict(label="replicated", bounds_separated=True), decision  # S1 lo .625 > none hi .5
    assert choose({}, {1: dict(slots=dict(A="none", B="S1"), sources=S)}, strat[:1], dict(incumbent="none"))[:2] == \
        ("none", dict(label="unreplicated", bounds_separated=None))  # E1
    one = {b: x for b, x in batches.items() if b in (1, 2)}
    one[2] = dict(slots=dict(A="S1", B="S1"), sources=S)  # only S1 has a replicated batch
    assert choose(cells, one, strat[:1], dict(incumbent="S1"))[1]["bounds_separated"] is None
    # tie-breaks: equal R -> more (b, s) pairs; equal R and pairs -> earlier created_batch
    tie = {(b, s, m, c): (2, 1 if c != "t0" else 0, 0) for b in (1, 2) for s in S for m in M for c in ("t0", "ta_a", "ta_b")}
    tb = {1: dict(slots=dict(A="S1", B="S2"), sources=S), 2: dict(slots=dict(A="S1", B="S2"), sources=S)}
    two = [dict(id="S1", created_batch=0), dict(id="S2", created_batch=1)]
    assert choose(tie, tb, two, dict(incumbent="S1"))[0] == "S1"  # same R and pairs, S1 created earlier
    tie2 = {**tie, **{(2, "s2", m, "ta_a"): (2, 0, 2) for m in M}}  # S1 loses a pair, R unchanged
    assert choose(tie2, tb, two, dict(incumbent="S1"))[0] == "S2"
    # per-video outcome rule (11-24 / 11-29)
    lab = lambda **k: dict(dict(errors=[], cant=False, collapse=False, layer0_drop=False), **k)  # noqa: E731
    E = [dict(category="Solidity", rank="primary", intervals=[], points=[1.0])]
    assert [outcome(x) for x in (None, lab(), lab(errors=E), lab(cant=True), lab(errors=E, collapse=True),
                                 lab(layer0_drop=True), lab(layer0_drop=True, errors=E),
                                 lab(layer0_drop=True, errors=E, collapse=True))] == \
        ["u", "ok", "e", "u", "u", "u", "e", "u"]
    print("selftest ok: race (win / loss / tie / unknowns delay, never flip), WIN-TIE-WIN, LOSS, no proposal, pending, "
          "wrong slot, R_j with pooling / failed prompt / first batch excluded, bounds by hand, argmax, tie-breaks, "
          "bounds flag, E1, per-video outcomes")


if __name__ == "__main__":
    cmds = {"slots": slots, "close": close, "propose": propose, "report": report, "freeze": freeze_policy,
            "selftest": selftest}
    assert len(sys.argv) >= 2 and sys.argv[1] in cmds, f"usage: reward.py {'|'.join(cmds)} [batch]"
    res = cmds[sys.argv[1]](*map(int, sys.argv[2:]))
    if sys.argv[1] == "slots":
        print(res[0]["A"], res[0]["B"])
