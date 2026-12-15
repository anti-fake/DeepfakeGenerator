"""End-to-end smoke run of the main loop on one source (plan P-c; user decision 2026-11-29).

Every loop module runs unchanged with its output paths bound to analysis/task_loop/smoke/ (bind()); nothing is
written to the loop's own splits, drafts, manifest, credit ledger, layer-0 / judge / review files, race log or
freeze log. Gateway calls are charged to the loop gateway ledger (user decision 11-29); GPU credit goes to
smoke/loop_ledger.jsonl, outside the loop's 3,500 cap. Smoke labels never enter 200/400 or rewards.

Source: the first (sorted) source with split "loop", not dev, whose top fitness score is below 2. Such a source is
outside the 776-source draw pool (draw.py), so no batch can ever draw it. Slot A = none (v1), slot B = S1 (C_1).
The smoke batch is numbered 1 inside smoke/.

usage, in order (env in brackets; python smoke.py <step>):
  setup [deepfake]   smoke/loop_splits.json with the one source
  draft [deepfake]   attacker_v2 drafts (about 0.04 USD)
  generate [deepfake]  generate.run(1) on stable free GPUs (about 40-45 credit, smoke ledger)
  layer0 [judge]     loop_layer0.run(1) on CPU
  objects [deepfake] / layer2 [judge] / vlm [deepfake] / score [deepfake]   judge v1 (about 0.2 USD)
  review [deepfake]  review.build(1) -> smoke/review/review_b1.ipynb; the user labels it, then
  import [deepfake]  review.import_labels(1)
  reward [deepfake]  reward.close(1) with the summariser call skipped (its input assembly still runs); report
  report [deepfake]  reward.report() again
GPU credit in smoke has its own cap of 100. The generate step also holds the real loop's host lock, so smoke and a
real generate.py run never share GPUs. smoke/ is not committed (.gitignore).
"""
import glob
import json
import os
import shutil
import sys

import loop_common
from loop_common import common

SMOKE = os.path.join(loop_common.HERE, "smoke")


def source():
    sp = json.load(open(common.SPLITS))["sources"]
    fit = {r["source_id"]: r for r in common.read(os.path.join(loop_common.PILOT, "fitness.jsonl"))}
    cand = sorted(s for s, v in sp.items() if v["split"] == "loop" and not v["dev"]
                  and fit[s]["scores"][fit[s]["top_category"]] < 2)
    import draw
    assert cand[0] not in draw.loop_pool()
    return cand[0]


def bind():
    """Point every loop module's output paths at smoke/ (reads of frozen inputs stay where they are)."""
    import attacker_v2, generate, loop_layer0, loop_judge, review, reward, summariser
    loop_common.FREEZE_LOG = os.path.join(SMOKE, "freeze_log.jsonl")
    attacker_v2.OUT, attacker_v2.LOOP_SPLITS = os.path.join(SMOKE, "ta_drafts.jsonl"), os.path.join(SMOKE, "loop_splits.json")
    attacker_v2.STRATEGIES = os.path.join(SMOKE, "strategies.jsonl")
    generate.HERE, generate.MANIFEST = SMOKE, os.path.join(SMOKE, "manifest")
    generate.LEDGER, generate.STATUS = os.path.join(SMOKE, "loop_ledger.jsonl"), os.path.join(SMOKE, "gen_status.md")
    generate.CREDIT_CAP = 100.0  # smoke's own cap, about twice the 40-45 estimate (infra relaunches are unlimited)
    loop_layer0.HERE = loop_judge.HERE = SMOKE
    review.HERE = os.path.join(SMOKE, "review")
    real_ids = review.used_blind_ids  # smoke ids must not collide with the real review/ maps either
    review.used_blind_ids = lambda: real_ids() | {b for p in glob.glob(os.path.join(loop_common.HERE, "review", "blind_map_b*.json"))
                                                  for b in json.load(open(p))["map"]}
    reward.HERE, reward.RACE_LOG = SMOKE, os.path.join(SMOKE, "race_log.jsonl")
    summariser.STRATEGIES, summariser.LOG = os.path.join(SMOKE, "strategies.jsonl"), os.path.join(SMOKE, "summariser_log.jsonl")
    assert common.LEDGER == os.path.join(loop_common.HERE, "gateway_ledger.jsonl")  # gateway: the loop ledger


def setup():
    assert not os.path.exists(SMOKE), "smoke/ exists"
    s = source()
    os.makedirs(SMOKE)
    common.write_json(os.path.join(SMOKE, "loop_splits.json"), dict(smoke=True, batches=[
        dict(batch=1, sources=[s], categories=[json.load(open(common.SPLITS))["sources"][s]["target_category"]])]))
    shutil.copy(os.path.join(loop_common.HERE, "strategies.jsonl"), os.path.join(SMOKE, "strategies.jsonl"))
    print("smoke source", s[:16])


def main():
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "setup":
        return setup()
    bind()
    import attacker_v2, generate, loop_layer0, loop_judge, review, reward
    if step == "draft":
        ids = reward.slots(1)[0]
        assert ids == {"A": "none", "B": "S1"}, ids
        slots = {k: attacker_v2.strategy(v) for k, v in ids.items()}
        attacker_v2.assert_same_strategies(1, slots)
        c = common.client()
        for src in attacker_v2.batch_sources(1):
            attacker_v2.run_source(c, 1, src, slots)
        print({s[:16]: {k: (x[0] if isinstance(x, tuple) else x or "u") for k, x in v.items()}
               for s, v in attacker_v2.slot_texts(1, finished=False).items()}, "| loop gateway", round(common.spent(), 3))
    elif step == "generate":
        import fcntl
        from worker_common import HOST
        real = open(os.path.join(loop_common.HERE, f".generate_{HOST}.lock"), "w")
        fcntl.flock(real, fcntl.LOCK_EX | fcntl.LOCK_NB)  # no real generate.py run on this host meanwhile
        generate.run(1)
    elif step == "layer0":
        loop_layer0.run(1)
    elif step in ("objects", "layer2", "vlm", "score"):
        dict(objects=loop_judge.run_objects, layer2=loop_judge.run_layer2, vlm=loop_judge.run_vlm,
             score=loop_judge.run_score)[step](1)
    elif step == "review":
        review.build(1)
        print("open", os.path.join(review.HERE, "review_b1.ipynb"))
    elif step == "import":
        review.import_labels(1)
    elif step == "reward":
        import summariser
        summariser.propose = lambda *a, **k: print("smoke: summariser call skipped") or None  # assembly still runs
        reward.close(1)
        reward.report()
    elif step == "report":
        reward.report()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
