"""Score the VLM judge screen (rules frozen in criteria.json).

usage: python score_screen.py            # responses.jsonl -> results.json
       python score_screen.py selftest   # synthetic checks of AUC, CI, localization null
"""
import collections
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = dict(bootstrap=3, loc_null=0)
N_BOOT = N_PERM = 10000
TOL = 0.5
AUC_MARGIN = 0.03


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def auc_ci(pos, neg, seed):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    b = [auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(N_BOOT)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def overlap(pred, human):
    return any(max(c - b, a - d) <= TOL for a, b in pred for c, d in human)


def loc_test(preds, humans, seed):
    """preds[i]: list (one per rep) of interval lists; humans[i]: human intervals of video i."""
    def rate(perm):
        return float(np.mean([np.mean([overlap(p, humans[j]) for p in preds[i]]) for i, j in enumerate(perm)]))
    obs = rate(range(len(preds)))
    rng = np.random.default_rng(seed)
    null = np.array([rate(rng.permutation(len(preds))) for _ in range(N_PERM)])
    return dict(hit_rate=obs, null_mean=float(null.mean()), perm_p=float((1 + (null >= obs).sum()) / (N_PERM + 1)))


def condition_stats(recs, vids):
    by_file = collections.defaultdict(list)
    for r in recs:
        by_file[r["file"]].append(r)
    pos, neg, preds, humans, cat_hits, agree, sdiff = [], [], [], [], [], [], []
    for v in vids:
        rs = sorted(by_file[v["file"]], key=lambda r: r["rep"])
        if not rs:
            continue
        # a failed call (unparsed or video dropped) counts as wrong: glitch -> 0, clean -> 10
        sc = [float(r["parsed"]["score"]) if r["parsed"] and not r["video_dropped"] else (0.0 if v["label"] else 10.0)
              for r in rs]
        (pos if v["label"] else neg).append(float(np.mean(sc)))
        ok = [r for r in rs if r["parsed"] and not r["video_dropped"]]
        if len(ok) == 2:
            agree.append(ok[0]["parsed"]["implausible"] == ok[1]["parsed"]["implausible"])
            sdiff.append(abs(float(ok[0]["parsed"]["score"]) - float(ok[1]["parsed"]["score"])))
        if v["label"]:
            preds.append([r["parsed"]["intervals"] if r in ok and r["parsed"]["implausible"] else [] for r in rs])
            humans.append(v["times"])
            human_cat = v["category"] if isinstance(v["category"], list) else [v["category"]]
            cat_hits += [bool(r in ok and r["parsed"]["category"] in human_cat) for r in rs]
    calls = [a for r in recs for a in r["attempts"]]
    return dict(n_glitch=len(pos), n_clean=len(neg), auc=auc(pos, neg), auc_ci95=auc_ci(pos, neg, SEEDS["bootstrap"]),
                localization=loc_test(preds, humans, SEEDS["loc_null"]),
                rep_agreement=float(np.mean(agree)) if agree else None,
                mean_abs_score_diff=float(np.mean(sdiff)) if sdiff else None,
                category_match=float(np.mean(cat_hits)) if cat_hits else None,
                cost_per_video_rep=float(np.mean([r["cost"] for r in recs])),
                mean_latency_s=float(np.mean([a["latency"] for a in calls])),
                failed_records=int(sum(1 for r in recs if not r["parsed"] or r["video_dropped"])),
                video_dropped_attempts=int(sum(1 for a in calls if a.get("video_dropped"))),
                n_records=len(recs))


def select(stats):
    best = max(stats, key=lambda k: stats[k]["auc"])
    near = [k for k in stats if stats[k]["auc"] >= stats[best]["auc"] - AUC_MARGIN]
    pick = min(near, key=lambda k: stats[k]["cost_per_video_rep"])
    return dict(best_auc=best, within_margin=near, selected=pick,
                selected_ci_lower_above_half=stats[pick]["auc_ci95"][0] > 0.5)


def selftest():
    rng = np.random.default_rng(0)
    a_rand = auc(rng.uniform(0, 10, 60), rng.uniform(0, 10, 60))
    assert 0.35 < a_rand < 0.65, a_rand
    assert auc([9] * 60, [1] * 60) == 1.0 and auc([5] * 60, [5] * 60) == 0.5
    lo, hi = auc_ci(rng.uniform(0, 10, 60), rng.uniform(0, 10, 60), 3)
    assert lo < 0.5 < hi, (lo, hi)
    humans = [[[t, t]] for t in rng.uniform(0, 4.8, 60)]
    exact = loc_test([[[[h[0][0], h[0][0]]]] * 2 for h in humans], humans, 0)
    assert exact["hit_rate"] == 1.0 and exact["perm_p"] < 0.01, exact
    shuffled = loc_test([[[[h[0][0], h[0][0]]]] * 2 for h in humans[::-1]], humans, 0)
    assert shuffled["perm_p"] > 0.05 or shuffled["hit_rate"] < 0.5, shuffled
    print("selftest ok: random AUC %.3f, CI %.3f-%.3f, exact-loc p %.4f" % (a_rand, lo, hi, exact["perm_p"]))


def main():
    vids = json.load(open(os.path.join(HERE, "set.json")))["videos"]
    recs = [json.loads(l) for l in open(os.path.join(HERE, "responses.jsonl"))]
    groups = collections.defaultdict(list)
    for r in recs:
        groups[f"{r['model']}|{r['mode']}"].append(r)
    stats = {k: condition_stats(v, vids) for k, v in sorted(groups.items())}
    res = dict(criteria_sha256=hashlib.sha256(open(os.path.join(HERE, "criteria.json"), "rb").read()).hexdigest(),
               total_cost=float(sum(r["cost"] for r in recs)), conditions=stats, selection=select(stats))
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    for k, s in stats.items():
        print(f"{k:30s} AUC {s['auc']:.3f} [{s['auc_ci95'][0]:.3f},{s['auc_ci95'][1]:.3f}] "
              f"loc {s['localization']['hit_rate']:.3f} (null {s['localization']['null_mean']:.3f}, p {s['localization']['perm_p']:.3f}) "
              f"agree {s['rep_agreement']} cost {s['cost_per_video_rep']:.4f} fail {s['failed_records']}")
    print(json.dumps(res["selection"]), "total cost %.2f" % res["total_cost"])


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main()
