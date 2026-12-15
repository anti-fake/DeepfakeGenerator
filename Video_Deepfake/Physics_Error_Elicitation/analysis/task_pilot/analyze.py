"""Pilot analysis (plan S5 5d, S6; prereg 5, 6, 14 decisions of 2026-11-03 P0 and 2026-11-09 A-I).

usage (deepfake env: python analyze.py <cmd>):
  check-freeze   last freeze entry per path vs the file now; P0/P3 items before label_import
  counts         rule 14(a) calibration counts, 14(b) held-out proxy (judge only)
  selftest       synthetic checks of the label rule, interval hit, Wilson/n_eff, AUC, Holm and the locks
  calibrate      ONCE (calibrate_used.lock): pre-tests, S_e fit, threshold -> calibrate.json
  flags-heldout  rule 14(c): held-out flags under the frozen S_e, judge outputs only (no labels)
  heldout        ONCE (heldout_used.lock): held-out precision, Wilson lower bound, base rate -> heldout.json

Held-out guard: labels/labels_heldout*.json are parsed only inside `heldout`; check-freeze only hashes their bytes.
calibrate and heldout refuse to run unless analyze.py equals its last freeze_log entry (item analyze_code).

Rules (prereg 14 11-09):
- label y: error after N (N = 1 s) = some error with an interval ending after N or a point at/after N (15.4, D);
  'cant' -> missing (B); layer-0 drop -> excluded. Errors entirely before N are dropped.
- pre-test (P0 6, E, I): within-model pooled AUC, source bootstrap 9,999 (seed 20261109), one-sided
  p = (1 + #{AUC_b <= 0.5}) / (B + 1), Holm over the two layers at alpha' (alpha_cal.json row for the number of
  calibration sources). Layer 2 uses non-missing videos; VLM uses non-ABSTAIN videos.
- S_e (F, 15.3): model A = [layer-2 flag, VLM score/10] for videos with layer 2 present and VLM category != Causal;
  model B = [VLM score/10] otherwise. Failed layers are dropped from the features. A model left with no feature
  makes no flag (S_e null). VLM ABSTAIN -> hybrid ABSTAIN (S_e null). Both layers fail -> flag off.
- correct flag (6, G, H): judge category == category of the human primary error, and the union of judge intervals
  after N covers >= 70% of one human interval after N or overlaps one human point after N within +-0.5 s.
  A primary error with nothing after N cannot be matched (counted not correct).
- Wilson lower bound with n_eff = n^2 / sum_s m_s^2 (ICC = 1, P0), z = 1.96.
- threshold (15.3, G): candidates = unique calibration S_e; pick max recall among LB >= 0.5 and LB > T_0 base rate,
  else max LB. Recall = correct flags / labelled errors after N (layer-0 pass, not cant; ABSTAIN errors stay in the denominator).
- T_0 base rate (B): T_0 errors after N / T_0 not cant, over ALL T_0 videos incl. layer-0 drops (prereg 4.4 'T_0 전부');
  sensitivity counts cant as error. Sensitivity runs recompute it on their reduced rows.
- A logistic model whose training rows have one outcome class is not fit; its videos get no flag (recorded).
- Guards (11-09 code review): before the lock, check_freeze must show 0 changed files, the calibration labels must
  cover exactly the calibration sources of splits.json (pilot + ext) with one label per scored video, and the alpha'
  row must exist; heldout also requires calibrate.json to equal its freeze entry and a non-null threshold. An
  exception after the lock is written into the lock file.
"""
import collections
import json
import math
import os
import sys

import numpy as np

import common

HERE = common.HERE
REPO = common.REPO
SCORES = os.path.join(HERE, "judge/scores.jsonl")
LAB = os.path.join(HERE, "labels")
POWER = os.path.join(HERE, "power_table.json")
ALPHA_CAL = os.path.join(HERE, "alpha_cal.json")
CAL_OUT = os.path.join(HERE, "calibrate.json")
HO_OUT = os.path.join(HERE, "heldout.json")
OUTPUT_ONLY = {"analysis/task_pilot/label/label.ipynb"}  # handoff 7: VS Code outputs / cell ids only
N_SEC, COVER, POINT_TOL, Z = 1.0, 0.70, 0.5, 1.96
B_BOOT, BOOT_SEED, ALPHA = 9999, 20261109, 0.025
D_VIDEO = "3debc85f5347d18f_ltx2_ta_k0"


# ---------------------------------------------------------------- freeze and counts

def check_freeze():
    rows = common.read(os.path.join(HERE, "freeze_log.jsonl"))
    last = {}
    for i, r in enumerate(rows):
        last[r["path"]] = (i, r)
    bad = 0
    for path, (i, r) in sorted(last.items(), key=lambda x: x[1][0]):
        full = os.path.normpath(os.path.join(REPO, path))
        if "obsidian" in path:
            status = "vault (check by commit)"
        elif not os.path.exists(full):
            status, bad = "MISSING", bad + 1
        elif common.sha256(full) == r["sha256"]:
            status = "ok"
        elif path in OUTPUT_ONLY:
            status = "differs (output-only notebook; compare code cells with git HEAD)"
        else:
            status, bad = "CHANGED", bad + 1
        print(f"{i:3d} {r['utc'][:16]} {r['item']:24s} {status:10s} {path}")
    order = {r["item"]: i for i, r in enumerate(rows)}
    first_import = min(i for i, r in enumerate(rows) if r["item"] == "label_import")
    for item in ("prereg14_p0", "splits", "layer0_thresholds", "judge_l2", "n_measure"):
        assert order[item] < first_import, f"{item} is not before label_import"
    print(f"order ok: P0/P3 items precede the first label_import (entry {first_import}); changed/missing: {bad}")
    return bad == 0


def _labels(side):
    """Calibration labels only (original + extension). Held-out labels go through _heldout_labels()."""
    assert side == "cal"
    out = []
    for name in ("labels_cal.json", "labels_cal_ext.json"):
        p = os.path.join(LAB, name)
        if os.path.exists(p):
            out += json.load(open(p))
    return out


def counts():
    cal = _labels("cal")
    lab = [r for r in cal if not r["cant"]]
    err = sum(y_after_n(r) for r in lab)
    t0 = [r for r in lab if r["cond"] == "t0"]
    print(f"14(a) calibration: {len(cal)} videos, {len({r['source_id'] for r in cal})} sources, cant {len(cal) - len(lab)}, "
          f"error after N {err} / normal {len(lab) - err} (rate {err / len(lab):.3f}); "
          f"T_0 error {sum(y_after_n(r) for r in t0)}/{len(t0)}")
    obs = os.path.join(HERE, "power_observed.json")
    if os.path.exists(obs):
        print(f"   power_observed.json: required scenes {json.load(open(obs))['required_scenes']}")
    sc = [r for r in common.read(SCORES) if r["side"] == "heldout"]
    proxy = sum((not r["layer0"]["drop"]) and r["vlm_status"] == "ok" and r["vlm_implausible"] for r in sc)
    print(f"14(b) held-out proxy (judge only): {len(sc)} videos (need >= 50), layer-0 pass & VLM implausible {proxy} (need >= 20)"
          f" -> {'no extension' if len(sc) >= 50 and proxy >= 20 else 'EXTEND'}")


# ---------------------------------------------------------------- label and interval rules

def after_n(e):
    """Intervals clipped to [N, end) and points >= N of one human error."""
    iv = [(max(a, N_SEC), b) for a, b in (sorted(x) for x in e["intervals"]) if b > N_SEC and b > a]
    pts = [p for p in e["points"] if p >= N_SEC] + [a for a, b in (sorted(x) for x in e["intervals"]) if a == b >= N_SEC]
    return iv, pts


def y_after_n(r, d_as_error=False, flip_context=False):
    """flip_context (prereg 14, 11-10 item 5): videos whose note carries [맥락:오류] / [맥락:정상] get the other label."""
    if d_as_error and r["video_id"] == D_VIDEO:
        return 1
    y = int(any(any(after_n(e)) for e in r["errors"]))
    if flip_context and ("[맥락:오류]" in r.get("note", "") or "[맥락:정상]" in r.get("note", "")):
        y = 1 - y
    return y


def union(intervals):
    out = []
    for a, b in sorted((min(x), max(x)) for x in intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def hit(judge_iv, iv, pts):
    """H: union of judge intervals covers >= 70% of one human interval, or overlaps one human point +- 0.5 s."""
    u = union(judge_iv)
    for a, b in iv:
        if b > a and sum(max(0.0, min(b, y) - max(a, x)) for x, y in u) >= COVER * (b - a) - 1e-9:
            return True
    return any(x <= p + POINT_TOL and y >= p - POINT_TOL for p in pts for x, y in u)


def correct(score_row, label_row, secondary_ok=False):
    cat, jiv = score_row["vlm_category"], score_row["vlm_intervals_after_N"]
    for e in label_row["errors"]:
        if e["rank"] == "primary" or secondary_ok:
            if e["category"] == cat and hit(jiv, *after_n(e)):
                return 1
    return 0


# ---------------------------------------------------------------- statistics

def wilson_lb(x, n, n_eff):
    if n == 0:
        return 0.0
    p, m = x / n, n_eff
    return (p + Z * Z / (2 * m) - Z * math.sqrt(p * (1 - p) / m + Z * Z / (4 * m * m))) / (1 + Z * Z / m)


def n_eff(sources):
    m = collections.Counter(sources)
    return len(sources) ** 2 / sum(v * v for v in m.values()) if sources else 0.0


def boot_auc_p(y, x, src_ids, model, B=B_BOOT, seed=BOOT_SEED):
    from power_sim import boot_weights, within_model_auc
    u = sorted(set(src_ids))
    src = np.array([u.index(s) for s in src_ids])
    y, x, model = np.asarray(y, bool), np.asarray(x, float), np.asarray(model)
    auc = float(within_model_auc(y, x, src, model))
    auc = None if math.isnan(auc) else auc
    aucs = within_model_auc(y, x, src, model, boot_weights(np.random.default_rng(seed), len(u), B))
    aucs = np.where(np.isnan(aucs), 0.0, aucs)
    return auc, float((1 + np.sum(aucs <= 0.5)) / (B + 1)), len(u)


def holm(ps, alpha):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej = [False] * len(ps)
    for k, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - k):
            rej[i] = True
        else:
            break
    return rej


def alpha_prime(n_sources):
    rows = json.load(open(ALPHA_CAL))["by_scenes"]
    hit_ = [v["alpha_prime"] for v in rows.values() if v["cal_sources"] == n_sources]
    assert hit_, f"no alpha_cal row for {n_sources} calibration sources"
    return hit_[0]


# ---------------------------------------------------------------- data assembly

def joined(labels):
    sc = {r["video_id"]: r for r in common.read(SCORES)}
    out = []
    for lr in labels:
        s = sc[lr["video_id"]]
        out.append(dict(s=s, l=lr, drop=s["layer0"]["drop"], cant=lr["cant"], abstain=s["vlm_status"] != "ok",
                        l2_missing=s["layer2_score"] is None, collapse=lr["collapse"]))
    return out


def pretest(rows, d_as_error=False, exclude=lambda r: False, flip_context=False):
    use = [r for r in rows if not r["drop"] and not r["cant"] and not exclude(r)]
    res = {}
    for layer, ok, val in [("layer2", lambda r: not r["l2_missing"], lambda r: r["s"]["layer2_score"]),
                           ("vlm", lambda r: not r["abstain"], lambda r: r["s"]["vlm_score"])]:
        g = [r for r in use if ok(r)]
        auc, p, ns = boot_auc_p([y_after_n(r["l"], d_as_error, flip_context) for r in g], [val(r) for r in g],
                                [r["s"]["source_id"] for r in g], [r["s"]["model"] for r in g])
        res[layer] = dict(auc=auc, p=p, n=len(g), n_err=sum(y_after_n(r["l"], d_as_error, flip_context) for r in g),
                          sources=ns)
    return res


def route(s):
    return "A" if s["layer2_score"] is not None and s["vlm_category"] != "Causal" else "B"


def features(s, model, passed):
    f = []
    if model == "A" and passed["layer2"]:
        f.append(float(s["layer2_score"]))
    if passed["vlm"]:
        f.append(s["vlm_score"] / 10)
    return f


def fit(rows, passed, d_as_error=False, exclude=lambda r: False, flip_context=False):
    from sklearn.linear_model import LogisticRegression
    use = [r for r in rows if not r["drop"] and not r["cant"] and not r["abstain"] and not exclude(r)]
    models = {}
    for m in ("A", "B"):
        g = [r for r in use if route(r["s"]) == m]
        X = [features(r["s"], m, passed) for r in g]
        y = [y_after_n(r["l"], d_as_error, flip_context) for r in g]
        if not g or not X[0] or len(set(y)) < 2:
            models[m] = None
            models[f"{m}_not_fit"] = ("no rows" if not g else "no feature" if not X[0] else "one outcome class") + f" (n={len(g)})"
            continue
        lr = LogisticRegression(C=1.0, penalty="l2", fit_intercept=True).fit(np.array(X), np.array(y))
        models[m] = dict(coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]), n=len(g), n_err=sum(y))
    return models


def s_e(s, models, passed):
    if s["layer0"]["drop"] or s["vlm_status"] != "ok" or not (passed["layer2"] or passed["vlm"]):
        return None
    m = models[route(s)]
    if m is None:
        return None
    z = m["intercept"] + sum(c * v for c, v in zip(m["coef"], features(s, route(s), passed)))
    return 1 / (1 + math.exp(-z))


def precision_at(rows, t, secondary_ok=False):
    fl = [r for r in rows if r["se"] is not None and r["se"] >= t]
    x = sum(correct(r["s"], r["l"], secondary_ok) for r in fl)
    srcs = [r["s"]["source_id"] for r in fl]
    return dict(t=t, n_flag=len(fl), correct=x, precision=x / len(fl) if fl else None,
                n_eff=n_eff(srcs), lb=wilson_lb(x, len(fl), n_eff(srcs)))


def base_rate(rows, cant_as_error=False):
    t0 = [r for r in rows if r["s"]["cond"] == "t0"]
    if cant_as_error:
        return sum(r["cant"] or y_after_n(r["l"]) for r in t0) / len(t0)
    t0 = [r for r in t0 if not r["cant"]]
    return sum(y_after_n(r["l"]) for r in t0) / len(t0)


def choose_threshold(rows, base):
    ev = [r for r in rows if not r["drop"] and not r["cant"]]
    denom = sum(y_after_n(r["l"]) for r in ev)
    cands = sorted({r["se"] for r in ev if r["se"] is not None})
    table = []
    for t in cands:
        p = precision_at(ev, t)
        p["recall"] = p["correct"] / denom if denom else None
        table.append(p)
    ok = [p for p in table if p["lb"] >= 0.5 and p["lb"] > base]
    best = max(ok, key=lambda p: (p["recall"], p["t"])) if ok else (max(table, key=lambda p: p["lb"]) if table else None)
    return best, bool(ok), table, denom


# ---------------------------------------------------------------- once-only commands

def _last_freeze_ok(relpath):
    rows = [r for r in common.read(os.path.join(HERE, "freeze_log.jsonl")) if r["path"] == relpath]
    return bool(rows) and rows[-1]["sha256"] == common.sha256(os.path.join(REPO, relpath))


def _guard(lock):
    assert _last_freeze_ok("analysis/task_pilot/analyze.py"), "freeze analyze.py (item analyze_code) first"
    assert check_freeze(), "a frozen file changed; fix before the single run"
    fd = os.open(os.path.join(HERE, lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # raises if it exists: run once
    os.write(fd, common.utc().encode())
    os.close(fd)


def _preflight_cal():
    labels = _labels("cal")
    ids = [r["video_id"] for r in labels]
    assert len(ids) == len(set(ids)), "duplicate calibration labels"
    sp = json.load(open(common.SPLITS))["sources"]
    want = {s for s, v in sp.items() if v["split"] in ("pilot", "ext") and v["side"] == "cal"}
    assert {r["source_id"] for r in labels} == want, "calibration labels do not cover pilot + ext calibration sources"
    scored = {r["video_id"] for r in common.read(SCORES) if r["side"] == "cal"}
    assert scored == set(ids), f"scored vs labelled calibration videos differ: {len(scored ^ set(ids))}"
    return labels, alpha_prime(len(want))


def _run_locked(lock, fn):
    _guard(lock)
    try:
        fn()
    except BaseException as ex:
        with open(os.path.join(HERE, lock), "a") as f:
            f.write(f"\nFAILED after lock: {ex!r}")
        raise


def calibrate():
    labels, ap = _preflight_cal()
    _run_locked("calibrate_used.lock", lambda: _calibrate(labels, ap))


def _calibrate(labels, ap):
    rows = joined(labels)
    n_src = len({r["s"]["source_id"] for r in rows})
    pt = pretest(rows)
    rej = holm([pt["layer2"]["p"], pt["vlm"]["p"]], ap)
    passed = dict(layer2=rej[0], vlm=rej[1])
    out = dict(utc=common.utc(), head=common.head(), n_videos=len(rows), n_sources=n_src, alpha_prime=ap,
               pretest=pt, passed=passed, flag_on=any(passed.values()))
    base = base_rate(rows)
    out["t0_base_rate"] = dict(main=base, cant_as_error=base_rate(rows, True))
    if out["flag_on"]:
        models = fit(rows, passed)
        for r in rows:
            r["se"] = s_e(r["s"], models, passed)
        best, met, table, denom = choose_threshold(rows, base)
        if best is None:  # no calibration video can be flagged (e.g. models not fit): flag off
            out.update(flag_on=False, models=models, note="no S_e on any calibration video: flag off")
        out.update(models=models, threshold=best["t"] if best else None, threshold_meets_criteria=met, chosen=best,
                   recall_denominator=best and denom, threshold_table=table,
                   sensitivity_primary_or_secondary=best and precision_at(
                       [r for r in rows if not r["drop"] and not r["cant"]], best["t"], secondary_ok=True))
    else:
        out["note"] = "both layers failed: flag off, no automatic loop; round 2 with new sources (prereg 5)"
    # sensitivity analyses (report only; never change the main result)
    sens = {}
    for name, kw in [("D_as_error", dict(d_as_error=True)),
                     ("D_excluded", dict(exclude=lambda r: r["s"]["video_id"] == D_VIDEO)),
                     ("collapse_excluded", dict(exclude=lambda r: r["collapse"])),
                     ("context_flipped", dict(flip_context=True))]:
        p2 = pretest(rows, **kw)
        r2 = holm([p2["layer2"]["p"], p2["vlm"]["p"]], ap)
        ps2 = dict(layer2=r2[0], vlm=r2[1])
        item = dict(pretest=p2, passed=ps2,
                    t0_base_rate=base_rate([r for r in rows if not kw.get("exclude", lambda r: False)(r)]))
        if any(ps2.values()):
            m2 = fit(rows, ps2, **kw)
            rr = [dict(r) for r in rows if not kw.get("exclude", lambda r: False)(r)]
            for r in rr:
                r["se"] = s_e(r["s"], m2, ps2)
            b2, met2, _, _ = choose_threshold(rr, base_rate(rr))  # D as error changes the pre-test and fit; flags are scored as in main
            item.update(models=m2, threshold=b2 and b2["t"], meets=met2, chosen=b2)
        sens[name] = item
    out["sensitivity"] = sens
    out["n_label_only_before_N"] = sum(1 for r in rows if r["l"]["errors"] and not y_after_n(r["l"]))
    out["n_context_tagged"] = {t: sum(t in r["l"].get("note", "") for r in rows) for t in ("[맥락:오류]", "[맥락:정상]", "[프롬프트:기억]")}
    common.write_json(CAL_OUT, out)
    common.freeze("calibrate", CAL_OUT, "calibrate run once")
    print(json.dumps({k: out[k] for k in ("n_videos", "n_sources", "alpha_prime", "pretest", "passed", "flag_on",
                                          "t0_base_rate")}, indent=1))
    if out["flag_on"]:
        print("threshold", out["threshold"], "meets", out["threshold_meets_criteria"], out["chosen"])


def _frozen_models():
    c = json.load(open(CAL_OUT))
    return c, c.get("models"), c["passed"]


def flags_heldout():
    c, models, passed = _frozen_models()
    sc = [r for r in common.read(SCORES) if r["side"] == "heldout"]
    if not c["flag_on"] or c.get("threshold") is None:
        print("flag off")
        return
    se = [s_e(r, models, passed) for r in sc]
    n = sum(v is not None and v >= c["threshold"] for v in se)
    print(f"14(c) held-out flags under frozen S_e: {n} of {len(sc)} videos (need >= 20) -> {'ok' if n >= 20 else 'ADD BLOCKS'}")


def heldout():
    c, models, passed = _frozen_models()
    assert c["flag_on"] and c.get("threshold") is not None, "flag off: no held-out precision to evaluate"
    assert _last_freeze_ok("analysis/task_pilot/calibrate.json"), "calibrate.json differs from its freeze entry"
    sp = json.load(open(common.SPLITS))["sources"]
    want = {s for s, v in sp.items() if v["split"] in ("pilot", "ext") and v["side"] == "heldout"}
    scored = [r for r in common.read(SCORES) if r["side"] == "heldout"]
    assert {r["source_id"] for r in scored} == want, "scored held-out videos do not cover pilot + ext held-out sources"
    for name in ("labels_heldout.json", "labels_heldout_ext.json"):  # existence only; parsed after the lock
        assert os.path.exists(os.path.join(LAB, name)), f"{name} missing"
    _run_locked("heldout_used.lock", lambda: _heldout(c, models, passed))


def _heldout(c, models, passed):
    labels = []
    for name in ("labels_heldout.json", "labels_heldout_ext.json"):
        p = os.path.join(LAB, name)
        if os.path.exists(p):
            labels += json.load(open(p))
    ids = [r["video_id"] for r in labels]
    scored = {r["video_id"] for r in common.read(SCORES) if r["side"] == "heldout"}
    assert len(ids) == len(set(ids)) and set(ids) == scored, "held-out labels do not match scored held-out videos"
    rows = joined(labels)
    for r in rows:
        r["se"] = s_e(r["s"], models, passed)
    ev = [r for r in rows if not r["drop"] and not r["cant"]]
    main = precision_at(ev, c["threshold"])
    base = base_rate(rows)
    out = dict(utc=common.utc(), n_videos=len(rows), n_sources=len({r["s"]["source_id"] for r in rows}),
               threshold=c["threshold"], main=main, t0_base_rate=dict(main=base, cant_as_error=base_rate(rows, True)),
               passed=bool(main["n_flag"]) and main["lb"] >= 0.5 and main["lb"] > base,
               primary_or_secondary=precision_at(ev, c["threshold"], secondary_ok=True))
    denom = sum(y_after_n(r["l"]) for r in ev)
    out["recall"] = dict(correct=main["correct"], errors_after_N=denom, recall=main["correct"] / denom if denom else None)
    # source bootstrap of precision (sensitivity, prereg 6)
    fl = [r for r in ev if r["se"] is not None and r["se"] >= c["threshold"]]
    srcs = sorted({r["s"]["source_id"] for r in ev})
    rng = np.random.default_rng(BOOT_SEED)
    bs, n_zero = [], 0
    for _ in range(B_BOOT):
        w = collections.Counter(srcs[i] for i in rng.integers(0, len(srcs), len(srcs)))
        n = sum(w[r["s"]["source_id"]] for r in fl)
        n_zero += n == 0
        if n:
            bs.append(sum(w[r["s"]["source_id"]] * correct(r["s"], r["l"]) for r in fl) / n)
    out["precision_bootstrap_95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None
    out["bootstrap_resamples_without_flags"] = n_zero  # dropped: interval is conditional on >= 1 flag
    ab = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        k = f"{r['s']['model']}_{r['s']['cond']}"
        ab[k][0] += r["abstain"]
        ab[k][1] += 1
    out["abstain_by_model_cond"] = {k: dict(abstain=a, n=n) for k, (a, n) in ab.items()}
    out["judge_interval_lengths"] = sorted(sum(b - a for a, b in union(r["s"]["vlm_intervals_after_N"])) for r in fl)
    out["n_label_only_before_N"] = sum(1 for r in rows if r["l"]["errors"] and not y_after_n(r["l"]))
    common.write_json(HO_OUT, out)
    common.freeze("heldout", HO_OUT, "held-out run once")
    print(json.dumps({k: out[k] for k in ("n_videos", "threshold", "main", "t0_base_rate", "passed", "recall",
                                          "precision_bootstrap_95")}, indent=1))


# ---------------------------------------------------------------- selftest (synthetic only)

def selftest():
    e = lambda iv, pts=(): dict(category="Solidity", rank="primary", intervals=[list(x) for x in iv], points=list(pts))
    assert y_after_n(dict(video_id="x", errors=[e([(0.1, 0.96)])])) == 0          # D: entirely before N
    assert y_after_n(dict(video_id=D_VIDEO, errors=[e([(0.1, 0.96)])]), d_as_error=True) == 1
    assert y_after_n(dict(video_id="x", errors=[e([(0.5, 1.5)])])) == 1           # crosses N
    assert y_after_n(dict(video_id="x", errors=[e([], [0.9])])) == 0 and y_after_n(dict(video_id="x", errors=[e([], [1.2])])) == 1
    assert after_n(e([(0.5, 2.0)]))[0] == [(1.0, 2.0)]
    assert y_after_n(dict(video_id="x", errors=[], note="[맥락:정상] 공장"), flip_context=True) == 1
    assert y_after_n(dict(video_id="x", errors=[e([(1.5, 2.5)])], note="[맥락:오류]"), flip_context=True) == 0
    assert y_after_n(dict(video_id="x", errors=[e([(1.5, 2.5)])], note="[맥락:오류]")) == 1
    assert hit([[1.0, 1.8]], [(1.0, 2.0)], []) and not hit([[1.0, 1.6]], [(1.0, 2.0)], [])  # 80% vs 60% cover
    assert hit([[1.0, 1.4], [1.4, 1.8]], [(1.0, 2.0)], [])                                   # union
    assert hit([[2.0, 3.0]], [], [3.4]) and not hit([[2.0, 3.0]], [], [3.6])                  # point +- 0.5
    s = dict(vlm_category="Solidity", vlm_intervals_after_N=[[1.0, 2.0]])
    assert correct(s, dict(errors=[e([(1.2, 1.8)])])) == 1
    assert correct(dict(s, vlm_category="Causal"), dict(errors=[e([(1.2, 1.8)])])) == 0
    sec = dict(e([(1.2, 1.8)]), rank="secondary")
    assert correct(s, dict(errors=[dict(e([(3, 4)]), category="Causal"), sec])) == 0
    assert correct(s, dict(errors=[dict(e([(3, 4)]), category="Causal"), sec]), secondary_ok=True) == 1
    # Wilson: n_eff = n gives the textbook value (8/10 -> 0.4902); one source holding all flags -> n_eff 1
    assert abs(wilson_lb(8, 10, 10) - 0.4902) < 1e-3, wilson_lb(8, 10, 10)
    assert n_eff(list("aabbccdd")) == 4.0 and n_eff(list("aaaa")) == 1.0
    # AUC: perfect separation within each model -> 1 with p small; Holm
    y = [1, 0] * 20
    x = [1.0, 0.0] * 20
    src = [f"s{i // 2}" for i in range(40)]
    auc, p, _ = boot_auc_p(y, x, src, ["m"] * 40, B=999)
    assert auc == 1.0 and p == 1 / 1000
    assert holm([0.001, 0.02], 0.018) == [True, False] and holm([0.008, 0.017], 0.018) == [True, True]
    # threshold rule picks max recall among qualifying thresholds
    mk = lambda se, ok, src: dict(s=dict(source_id=src, vlm_category="Solidity" if ok else "Causal",
                                         vlm_intervals_after_N=[[1.0, 2.0]], cond="ta"),
                                  l=dict(video_id="v", errors=[e([(1.1, 1.9)])]), se=se, drop=False, cant=False, abstain=False)
    rows = [mk(0.9, True, f"a{i}") for i in range(12)] + [mk(0.5, False, f"b{i}") for i in range(12)]
    best, met, _, denom = choose_threshold(rows, 0.1)
    assert met and best["t"] == 0.9 and denom == 24
    # locks refuse a second run
    lock = "selftest_tmp.lock"
    fd = os.open(os.path.join(HERE, lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        os.open(os.path.join(HERE, lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        raise AssertionError("lock did not refuse")
    except FileExistsError:
        pass
    finally:
        os.remove(os.path.join(HERE, lock))
    print("selftest ok")


if __name__ == "__main__":
    cmd = sys.argv[1]
    fn = {"check-freeze": lambda: sys.exit(0 if check_freeze() else 1), "counts": counts, "selftest": selftest,
          "calibrate": calibrate, "flags-heldout": flags_heldout, "heldout": heldout}
    fn[cmd]()
