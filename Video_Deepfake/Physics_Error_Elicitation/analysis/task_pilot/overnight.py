"""Unattended T_0 run for the baseline pilot (user decision 2026-11-02: smoke, then all pilot T_0 if smoke passes).

Order: wait for fitness.jsonl (1,169 rows) -> split.py draw + verify (sealed before any generation) -> per model:
smoke on extras -> automated gates -> pilot T_0 (Wan 25x2, LTX 25x2, MAGI-10 x2). Each model advances on its own;
a failed gate or a worker that fails the same video twice stops that model only.
GPU rule: a GPU is free only with no compute process and < 1 GB used, seen free at every poll (about once a minute)
for the last GPU_STABLE_S (10 min; our own released GPUs and an nvidia-smi timeout restart the wait too) and
re-checked right before every launch. At most
MAX_GPUS GPUs in use; MAGI needs 2 at once. Credit cap: estimated spend (GPU-hours x PRICE list price) over the
night <= CREDIT_CAP; no launch past it, running workers are terminated at it. the cluster credit balance is logged when a `davian` CLI is on PATH.
T_0 = the Physion-Eval caption (prompts.csv). Seed = rows.clip_seed(base_k, source_id), base_k in splits noise_base,
shared later by T_a. Status: overnight_status.md (append-only, lines tagged [host]), logs/.
Two hosts share this directory (2026-11-03): each runner only runs the models host_policy.json gives its host, so
the same command is safe on both hosts. GPU size picks the settings: >100 GB (H200) runs every model fully on
GPU and MAGI on 2 GPUs (config_f96.json); smaller (A6000) offloads and runs MAGI on 4 GPUs (config_f96_pp2.json).
Optional env: T0_MODELS=wan22,ltx2 limits this runner to those models (still within host_policy.json);
T0_OUT_TAG=h200 writes videos/<run>_h200/<model>/ (and tags job and log files) so a rerun on other hardware never
mixes with the first output (2026-11-03: Wan/LTX redone on H200 while the A6000 run continues as a backup).
PILOT_COND=ta generates the T_a condition: prompt = the user-reviewed T_a in ta_final.json, same seeds, same output
folder, video ids <src16>_<model>_ta_k<k>, and job/log file names tagged _ta (2026-11-03).
PILOT_EXT=1 runs the rule-14(a) extension blocks (split "ext" in splits.json): Wan + LTX only, straight to the
pilot stage (no smoke; the pipeline is unchanged), job/log names tagged _ext (2026-11-09).
MAGI_REST=1 runs MAGI-1 on the 15 pilot sources without a MAGI-1 slot (splits.json magi false; prereg: credit, N and
confirmed-count only, never calibration / held-out / refit): MAGI-1 only, straight to the pilot stage, output
videos/magi_rest/magi1/, job/log names tagged _magirest (2026-11-25). Run once with PILOT_COND=t0 and once with ta,
one after the other. Any future manifest merge must filter on run (these rows say split "pilot", run "magi_rest")
and on status "ok" (failed attempts leave status "error" rows).
Interpreters (env): PY_WAN and PY_LTX for the Wan2.2 / LTX-2 workers (default analysis/task_comparison/envmatch/
.venv-wan and .venv-ltx2), TORCHRUN for MAGI-1 (default: torchrun on PATH), PY_MAIN for split.py (default: this
interpreter).
usage: python overnight.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

from common import HERE, POOL, REPO, SPLITS, pool, read, utc
from worker_common import HOST, host_allowed

sys.path.insert(0, os.path.join(REPO, "analysis/task_comparison"))
from rows import clip_seed  # noqa: E402

def _gpu0(field):
    out = subprocess.run(["nvidia-smi", "-i", "0", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    return out


BIG = float(_gpu0("memory.total")) > 100000  # MiB; H200 141 GB vs A6000 48 GB
ARCH = _gpu0("compute_cap")  # 9.0 H200, 8.6 A6000; MAGI's flashinfer JIT needs the right one
MAX_GPUS, CREDIT_CAP, PRICE = 6, 500.0, (25.0 if BIG else 9.0)  # list prices 2026-10-28 (H200 25, A6000 9)
# a GPU must be seen free for this long before a launch: another user's restart frees it for a minute or two
# (2026-11-25: MAGI launched into a vLLM restart window on GPU 3-4 and hit OOM)
GPU_STABLE_S = 600
VENV = os.path.join(REPO, "analysis/task_comparison/envmatch")
CMD = {"wan22": [os.environ.get("PY_WAN", f"{VENV}/.venv-wan/bin/python"), "-u", os.path.join(HERE, "worker_wan.py")],
       "ltx2": [os.environ.get("PY_LTX", f"{VENV}/.venv-ltx2/bin/python"), "-u", os.path.join(HERE, "worker_ltx.py")],
       "magi1": [os.environ.get("TORCHRUN") or shutil.which("torchrun") or "torchrun", f"--nproc_per_node={2 if BIG else 4}",
                 "--rdzv-backend=c10d", None, os.path.join(HERE, "magi/worker_magi.py")]}
NGPU = {"wan22": 1, "ltx2": 1, "magi1": 2 if BIG else 4}  # 48 GB GPUs: MAGI pp 2 x cp 2
NSHARD = {"wan22": 2, "ltx2": 2, "magi1": 2 if BIG else 1}  # max workers per model; worker i of n takes jobs[i::n]
MAGI_CONFIG = "config_f96.json" if BIG else "config_f96_pp2.json"
ONLY = [m for m in os.environ.get("T0_MODELS", "").split(",") if m]
TAG = os.environ.get("T0_OUT_TAG", "")
SFX = f"_{TAG}" if TAG else ""  # output folder tag
COND = os.environ.get("PILOT_COND", "t0")
assert COND in ("t0", "ta"), COND
TA = json.load(open(os.path.join(HERE, "ta_final.json"))) if COND == "ta" else {}
EXT = os.environ.get("PILOT_EXT") == "1"  # 14(a) extension blocks (2026-11-09): split "ext" sources, no smoke stage
REST = os.environ.get("MAGI_REST") == "1"  # MAGI-1 on the pilot sources without a MAGI-1 slot (2026-11-25), no smoke
assert not (EXT and REST), "PILOT_EXT and MAGI_REST are separate runs"
NSFX = SFX + ("" if COND == "t0" else f"_{COND}") + ("_ext" if EXT else "") + ("_magirest" if REST else "")
SPEC = {"wan22": (24, 121, (720, 1280)), "ltx2": (24, 121, (704, 1280)), "magi1": (24, 120, (480, 832))}
STATUS = os.path.join(HERE, "overnight_status.md")
LTX_READY = os.path.join(HERE, "logs/ltx2_download.log")


def say(msg):
    line = f"- {utc()} [{HOST}] {msg}"
    print(line, flush=True)
    with open(STATUS, "a") as f:
        f.write(line + "\n")


def balance():
    if not shutil.which("davian"):  # lab cluster credit CLI; absent elsewhere
        return None
    out = re.sub(r"\x1b\[[0-9;]*m", "", subprocess.run(["davian", "credit"], capture_output=True, text=True).stdout)
    m = re.search(r"소유 Credit\s*:\s*([\d.]+)", out)
    return float(m.group(1)) if m else None


def free_gpus(busy):
    try:  # a hung driver must not hang the runner (2026-11-02)
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=60).stdout.split()
        rows = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
    except subprocess.TimeoutExpired:
        say("nvidia-smi timed out; treating all GPUs as busy")
        return []
    out = []
    for r in rows:
        i, uuid, mem = [x.strip() for x in r.split(",")]
        if int(i) not in busy and uuid not in apps and int(mem) < 1000:
            out.append(int(i))
    return out


def jobs(run, model):
    assert not REST or model == "magi1"
    if REST:  # never smoke; own run name so manifest rows and the output folder stay apart from the pilot
        run = "magi_rest"
    sp = json.load(open(SPLITS))
    src, base = sp["sources"], sp["seeds"]["noise_base"]
    rows = {r["source_id"]: r for r in pool()}
    extras = sorted(s for s, v in src.items() if v["split"] == "extra")
    if run == "smoke":
        plan = [(extras[0], 0), (extras[1], 0)] + ([(extras[0], 1)] if model == "magi1" else [])
    else:
        ids = sorted(s for s, v in src.items() if v["split"] == ("ext" if EXT else "pilot")
                     and (model != "magi1" or v["magi"] == (not REST)))
        plan = [(s, k) for s in ids for k in (0, 1)]
    out = []
    for s, k in plan:
        assert src[s]["split"] != "sealed"
        vid = f"{s[:16]}_{model}_{COND}_k{k}"
        out.append(dict(video_id=vid, source_id=s, split=src[s]["split"], side=src[s]["side"], run=run, model=model,
                        condition=COND, k=k, seed=clip_seed(base[k], s),
                        prompt=rows[s]["prompt"] if COND == "t0" else TA[s]["t_a"],
                        image=os.path.join(POOL, rows[s]["image"]),
                        out_path=os.path.join(HERE, "videos", run + SFX, model, vid + ".mp4")))
    if run == "smoke" and model == "wan22":  # determinism probe: same job, second file
        d = dict(out[0], video_id=out[0]["video_id"] + "_dup")
        d["out_path"] = out[0]["out_path"].replace(".mp4", "_dup.mp4")
        out.append(d)
    path = os.path.join(HERE, "logs", f"jobs_{run}_{model}_{HOST}{NSFX}.json")
    json.dump(out, open(path, "w"), indent=1)
    return path, out


def read_video(p):
    c, fr = cv2.VideoCapture(p), []
    fps = c.get(cv2.CAP_PROP_FPS)
    while True:
        ok, f = c.read()
        if not ok:
            return fps, np.stack(fr) if fr else None
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))


def gate(run, model, js):
    fps0, n0, hw = SPEC[model]
    ok, notes, vids = True, [], {}
    for j in js:
        if not os.path.exists(j["out_path"]):
            return False, [f"missing {j['video_id']}"]
        fps, v = read_video(j["out_path"])
        vids[j["video_id"]] = v
        dur = len(v) / fps if fps else 0
        good = abs(fps - fps0) < 0.01 and len(v) >= n0 and dur >= 5.0 - 1e-6 and v.shape[1:] == hw
        ok &= good
        notes.append(f"{j['video_id']}: fps {fps:.2f}, frames {len(v)}, {dur:.2f}s, {v.shape[2]}x{v.shape[1]}, "
                     f"mean frame diff {np.abs(np.diff(v.astype(np.float32), axis=0)).mean():.2f}"
                     + ("" if good else " FAIL"))
    if run == "smoke" and model == "wan22":
        a, b = vids[js[0]["video_id"]].astype(np.float32), vids[js[0]["video_id"] + "_dup"].astype(np.float32)
        notes.append(f"determinism (same seed twice, report only): mean abs diff {np.abs(a - b).mean():.3f}, "
                     f"max {np.abs(a - b).max():.0f} (gray, 0-255)")
    if run == "smoke" and model == "magi1":
        a = vids[[j["video_id"] for j in js if j["k"] == 0][0]].astype(np.float32)
        b = vids[[j["video_id"] for j in js if j["k"] == 1][0]].astype(np.float32)
        d = np.abs(a[1:] - b[1:]).mean()
        ok &= d > 2.0
        notes.append(f"seed check k0 vs k1 same source: mean abs diff {d:.2f} (gate > 2)" + ("" if d > 2.0 else " FAIL"))
    return ok, notes


def main():
    say("overnight start")
    py = os.environ.get("PY_MAIN", sys.executable)
    tries = 0
    while len(read(os.path.join(HERE, "fitness.jsonl"))) < 1169:
        if subprocess.run(["pgrep", "-f", "split.py fitness"], capture_output=True).returncode:  # not running
            tries += 1
            if tries > 3:
                say("STOP: fitness incomplete after 3 restarts")
                return
            subprocess.Popen([py, "split.py", "fitness"], cwd=HERE, stdout=open(os.path.join(HERE, "logs/fitness.log"), "a"),
                             stderr=subprocess.STDOUT)
            say(f"fitness (re)started, rows so far {len(read(os.path.join(HERE, 'fitness.jsonl')))}")
        time.sleep(60)
    if not os.path.exists(SPLITS):
        for step in ("draw", "verify"):
            r = subprocess.run([py, "split.py", step], cwd=HERE, capture_output=True, text=True)
            say(f"split.py {step}: rc {r.returncode}\n```\n{r.stdout[-1500:]}{r.stderr[-1500:]}\n```")
            if r.returncode:
                say("STOP: split failed, no generation")
                return
    b0 = balance()
    say(f"credit balance at start {b0}")
    stage = {m: ("pilot" if EXT or REST else "smoke") if host_allowed(m) and (not ONLY or m in ONLY)
             and not (EXT and m == "magi1") and not (REST and m != "magi1")
             else "other-host" for m in CMD}  # smoke -> pilot -> done | stopped
    mode = "magi_rest" if REST else "ext" if EXT else "pilot"
    say(f"models on this host: {[m for m, s in stage.items() if s in ('smoke', 'pilot')]} (mode {mode}, "
        f"GPU arch {ARCH}, price {PRICE}/h, "
        f"output videos/<run>{SFX}/, condition {COND})")
    running, used, gpu_secs, started, free_since = {}, set(), 0.0, {}, {}
    while any(s in ("smoke", "pilot") for s in stage.values()) or running:
        for (m, i), (p, gpus, t0, run, js) in list(running.items()):
            if p.poll() is None:
                continue
            gpu_secs += (time.time() - t0) * len(gpus)
            used -= set(gpus)
            del running[(m, i)]
            if p.returncode:
                if stage[m] != "stopped":
                    say(f"STOP {m} {run}: worker shard {i} exit {p.returncode} (logs/{m}_{run}_{HOST}{NSFX}_s{i}.log)")
                stage[m] = "stopped"
                for (m2, _), (p2, *_r) in running.items():
                    if m2 == m:
                        p2.terminate()
                continue
            if stage[m] == "stopped" or any(k[0] == m for k in running):
                continue  # other shards of this model still running
            ok, notes = gate(run, m, js)
            say(f"{m} {run} finished ({(time.time() - started[m]) / 60:.1f} min wall), gate {'PASS' if ok else 'FAIL'}\n"
                + "\n".join(f"  - {n}" for n in notes))
            stage[m] = ("pilot" if ok else "stopped") if run == "smoke" else ("done" if ok else "stopped")
        live = gpu_secs + sum((time.time() - t0) * len(g) for _, g, t0, _, _ in running.values())
        est = live * PRICE / 3600
        if est >= CREDIT_CAP:
            for (m, _), (p, *_r) in running.items():
                p.terminate()
                say(f"STOP {m}: credit cap {CREDIT_CAP} reached (estimate {est:.0f})")
            stage = {m: ("stopped" if s in ("smoke", "pilot") else s) for m, s in stage.items()}
            time.sleep(30)
            continue
        now = time.time()  # one poll every iteration, so a stamp never outlives a busy spell nobody looked at
        free_since = {g: free_since.get(g, now) for g in free_gpus(used)}
        for m in CMD:
            if any(k[0] == m for k in running) or stage[m] not in ("smoke", "pilot"):
                continue
            if m == "ltx2" and "LTX2_PATH" not in open(LTX_READY).read():
                continue
            if len(used) + NGPU[m] > MAX_GPUS:
                continue
            free = [g for g in free_gpus(used) if g in free_since and now - free_since[g] >= GPU_STABLE_S]  # re-check
            n = min(NSHARD[m], len(free) // NGPU[m], (MAX_GPUS - len(used)) // NGPU[m])
            if n < 1:
                continue
            path, js = jobs(stage[m], m)
            started[m] = time.time()
            for i in range(n):
                gpus = free[i * NGPU[m]:(i + 1) * NGPU[m]]
                cmd = list(CMD[m])
                if m == "magi1":
                    cmd[3] = f"--rdzv-endpoint=localhost:{29500 + gpus[0]}"
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)), PYTHONNOUSERSITE="1",
                           HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
                           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", CUDA_DEVICE_MAX_CONNECTIONS="1",
                           NCCL_ALGO="^NVLS", OFFLOAD_T5_CACHE="true", OFFLOAD_VAE_CACHE="true",
                           WORKER_SHARD=f"{i}/{n}", MAGI_CONFIG=MAGI_CONFIG, TORCH_CUDA_ARCH_LIST=ARCH,
                           PATH=os.path.dirname(cmd[0]) + ":" + os.environ["PATH"])  # MAGI's save calls the env's ffmpeg
                log = open(os.path.join(HERE, "logs", f"{m}_{stage[m]}_{HOST}{NSFX}_s{i}.log"), "a")
                p = subprocess.Popen(cmd + [path], env=env, stdout=log, stderr=subprocess.STDOUT,
                                     cwd=REPO if m == "magi1" else HERE)
                running[(m, i)] = (p, gpus, time.time(), stage[m], js)
                used |= set(gpus)
                say(f"launch {m} {stage[m]} shard {i}/{n} on GPU {gpus}: {len(js[i::n])} of {len(js)} jobs "
                    f"(credit est so far {est:.1f}, balance {balance()})")
        time.sleep(60)
    say(f"overnight end: stages {stage}; estimated GPU credit {gpu_secs * PRICE / 3600:.1f}; "
        f"balance {b0} -> {balance()}")


if __name__ == "__main__":
    main()
