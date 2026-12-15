"""Main-loop video generation for one batch (plan M4; prereg 14, 11-23 / 11-24 / 11-26).

usage (deepfake env: python generate.py <cmd> <batch>):
  jobs <b>     print the batch's job counts per model and condition (no GPU, no launch, no file)
  run <b>      generate every job not yet done or unknown, launching the pilot workers on free GPUs; resumable
  status <b>   done / unknown / pending per model and condition, and the credit ledger total

Jobs: every source of batch b x condition (t0; ta_a and ta_b when that slot has an accepted draft, attacker_v2) x
model x k in {0, 1}; seed = clip_seed(noise_base[k], source_id) with splits.json noise_base (pilot's [0, 1]);
video_id = <src16>_<model>_<cond>_k<k>; output videos/loop_b<b>/<model>/. The pilot workers write manifest rows
to manifest/ here (MANIFEST_DIR) with run "loop_b<b>". Downstream must select videos with state(), not by file.

Failures (prereg 14, 11-26): an error row whose exception type or traceback tail matches INFRA (OOM, NCCL, CUDA
init, killed) is an infrastructure failure: not counted, relaunched after the GPU-stability wait, without limit
(a note is written when one video has INFRA_WARN of them). Any other error row counts; a video with 2 counted
failures is unknown (u), even if a later attempt produced a file (rule 6: one retry with the same seed). A launch
round of a model (all its shards) that adds no manifest row counts as no progress; after MAX_SILENT rounds in a row
the model is stopped and the user is told. A model whose workers add no row for HANG_S is terminated (hang).

Credit (prereg 14, 11-24 / 11-26): loop_ledger.jsonl gets a launch row {id, batch, model, shard, gpus, host, pid,
start} at every launch and a close row {id, end, gpu_secs, credit = gpu_secs x PRICE / 3600, exit} when the worker is
reaped (measured at reap, so up to one poll high). No launch when closed credit + running estimate >= CREDIT_CAP
(3,500); running workers are then terminated (SIGTERM to the process group, SIGKILL after KILL_AFTER) and closed.
A driver that exits (also on SIGTERM) stops and closes its workers; launches left open by a dead driver on this
host are stopped and charged up to now at the next start (one already gone is charged up to its log's last write). One driver per host (lock file).

GPU rule and launch: overnight.py's (free = no compute process and < 1 GB used, seen free for GPU_STABLE_S, at
most MAX_GPUS, NSHARD workers per model, same env and commands).
"""
import collections
import fcntl
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time

import loop_common
from loop_common import common, PILOT
import attacker_v2
from worker_common import HOST, host_allowed

sys.path.insert(0, os.path.join(loop_common.REPO, "analysis/task_comparison"))
from rows import clip_seed  # noqa: E402

HERE = loop_common.HERE
MANIFEST = os.path.join(HERE, "manifest")
LEDGER = os.path.join(HERE, "loop_ledger.jsonl")
STATUS = os.path.join(HERE, "gen_status.md")
MODELS = ("wan22", "ltx2", "magi1")
CONDS = {"t0": None, "ta_a": "A", "ta_b": "B"}
CREDIT_CAP = 3500.0
INFRA = re.compile(r"OutOfMemoryError|CUDA out of memory|NCCL|CUDA-capable device|cudaErrorInitializationError"
                   r"|CUDA error: (out of memory|unknown error|initialization error)|CUDA unknown error|Killed")
INFRA_WARN, MAX_SILENT, HANG_S, KILL_AFTER = 5, 3, 2400, 120


def say(msg):
    line = f"- {common.utc()} [{HOST}] {msg}"
    print(line, flush=True)
    with open(STATUS, "a") as f:
        f.write(line + "\n")


def jobs(b):
    texts = attacker_v2.slot_texts(b)  # asserts drafting is finished
    rows = {r["source_id"]: r for r in common.pool()}
    base = json.load(open(common.SPLITS))["seeds"]["noise_base"]
    out = []
    for src in attacker_v2.batch_sources(b):
        s = src["source_id"]
        for cond, slot in CONDS.items():
            if slot is None:
                prompt, strategy = rows[s]["prompt"], None
            elif texts[s][slot] is None:
                continue  # slot without an accepted draft: unknown for this source, nothing to generate
            else:
                strategy, prompt = texts[s][slot]
            for m in MODELS:
                for k in (0, 1):
                    vid = f"{s[:16]}_{m}_{cond}_k{k}"
                    out.append(dict(video_id=vid, source_id=s, batch=b, run=f"loop_b{b}", model=m, condition=cond,
                                    slot=slot, strategy_id=strategy, k=k, seed=clip_seed(base[k], s),
                                    prompt=prompt, image=os.path.join(common.POOL, rows[s]["image"]),
                                    out_path=os.path.join(HERE, "videos", f"loop_b{b}", m, vid + ".mp4")))
    return out


def read_rows(path):
    """JSONL rows; a line being written by a worker right now (undecodable) is skipped."""
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def manifest(b):
    return [r for p in glob.glob(os.path.join(MANIFEST, "*.jsonl")) for r in read_rows(p) if r["run"] == f"loop_b{b}"]


def is_infra(r):
    """Exception type plus the traceback's last two lines (not source lines or chained exceptions above them)."""
    return bool(INFRA.search(r.get("etype", "") + "\n" + "\n".join(r["error"].strip().splitlines()[-2:])))


def state(b, js):
    """({video_id: 'done' | 'u' | 'pending'}, counted failures, infra failures) per video."""
    rows = manifest(b)
    ok = {r["video_id"] for r in rows if r["status"] == "ok" and os.path.exists(r["out_path"])}
    errs = [r for r in rows if r["status"] == "error"]
    fails = collections.Counter(r["video_id"] for r in errs if not is_infra(r))
    infra = collections.Counter(r["video_id"] for r in errs if is_infra(r))
    return {j["video_id"]: "u" if fails[j["video_id"]] >= 2 else "done" if j["video_id"] in ok else "pending"
            for j in js}, fails, infra


def ledger_total():
    return sum(r["credit"] for r in common.read(LEDGER) if r["event"] == "close")


def status(b):
    js = jobs(b)
    st = state(b, js)[0]
    c = collections.Counter((j["model"], j["condition"], st[j["video_id"]]) for j in js)
    for m in MODELS:
        print(m, {cond: {s: c[(m, cond, s)] for s in ("done", "u", "pending")} for cond in CONDS})
    print(f"{len(js)} jobs; loop credit ledger {ledger_total():.1f} / {CREDIT_CAP}")


def kill_group(pid, sig):
    """Signal a worker's process group; SIGKILL also goes to its direct children (torchrun starts each rank in a
    session of its own, so the group kill alone would leave MAGI ranks running)."""
    try:
        if sig == signal.SIGKILL:
            subprocess.run(["pkill", "-KILL", "-P", str(pid)], capture_output=True)
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def close(lid, start, gpus, price, exit_code, end=None):
    end = time.time() if end is None else end
    secs = (end - start) * len(gpus)
    common.append(LEDGER, dict(event="close", id=lid, end=end, gpu_secs=round(secs, 1),
                               credit=round(secs * price / 3600, 3), exit=exit_code))


def recover_orphans(price):
    """Stop and charge launches left open by a dead driver on this host."""
    rows = common.read(LEDGER)
    closed = {r["id"] for r in rows if r["event"] == "close"}
    for r in rows:
        if r["event"] != "launch" or r["id"] in closed:
            continue
        if r["host"] != HOST:
            say(f"WARNING: open launch {r['id']} on host {r['host']}; not charged from here")
            continue
        log = os.path.join(HERE, "logs", f"loop_b{r['batch']}_{r['model']}_{HOST}_s{r['shard']}.log")
        try:
            ours = f"jobs_loop_b{r['batch']}_" in open(f"/proc/{r['pid']}/cmdline").read()  # pid not reused
        except OSError:
            ours = False
        if ours:
            kill_group(r["pid"], signal.SIGTERM)
            for _ in range(KILL_AFTER):
                if not os.path.exists(f"/proc/{r['pid']}"):
                    break
                time.sleep(1)
            kill_group(r["pid"], signal.SIGKILL)
            end = None
        else:  # already gone: it last wrote its log
            end = os.path.getmtime(log) if os.path.exists(log) else r["start"]
        close(r["id"], r["start"], r["gpus"], price, "orphan", end)
        say(f"closed orphan launch {r['id']} ({r['model']} shard {r['shard']}, GPU {r['gpus']}, "
            f"{'stopped now' if ours else 'already gone'}) and charged it")


def run(b):
    import overnight as ov  # pilot driver: GPU probe at import, free_gpus, CMD, NGPU, NSHARD, PRICE, GPU_STABLE_S
    ov.say = say  # its nvidia-smi timeout note goes to the loop status
    lock = open(os.path.join(HERE, f".generate_{HOST}.lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # raises if another driver runs on this host
    for sig in (signal.SIGTERM, signal.SIGHUP):  # closed terminal too -> finally below
        signal.signal(sig, lambda *_: sys.exit(1))
    os.makedirs(MANIFEST, exist_ok=True)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    recover_orphans(ov.PRICE)
    models = [m for m in MODELS if host_allowed(m)]
    js = jobs(b)
    say(f"generate batch {b}: {len(js)} jobs, models {models}, ledger {ledger_total():.1f} / {CREDIT_CAP}, "
        f"price {ov.PRICE}/h")
    running = {}  # (model, shard) -> dict(p, gpus, t0, lid, term)
    rounds, silent, progress, stopped, warned, free_since = {}, collections.Counter(), {}, set(), set(), {}
    used = set()

    def terminate(keys):
        for k in keys:
            if running[k]["term"] is None:
                kill_group(running[k]["p"].pid, signal.SIGTERM)
                running[k]["term"] = time.time()

    try:
        while True:
            now = time.time()
            n_rows = collections.Counter(r["model"] for r in manifest(b))
            for (m, i), w in list(running.items()):  # reap
                if w["p"].poll() is None:
                    if w["term"] is not None and now - w["term"] > KILL_AFTER:
                        kill_group(w["p"].pid, signal.SIGKILL)
                    continue
                close(w["lid"], w["t0"], w["gpus"], ov.PRICE, w["p"].returncode)
                used -= set(w["gpus"])
                del running[(m, i)]
                if w["p"].returncode:
                    say(f"{m} shard {i} exit {w['p'].returncode} (logs/loop_b{b}_{m}_{HOST}_s{i}.log)")
                if not any(k[0] == m for k in running):  # launch round of m finished
                    silent[m] = silent[m] + 1 if n_rows[m] == rounds[m] else 0
                    if silent[m] >= MAX_SILENT:
                        stopped.add(m)
                        say(f"STOP {m}: {MAX_SILENT} launch rounds in a row added no manifest row; check logs, rerun")
            for m in {k[0] for k in running}:  # hang watchdog
                if n_rows[m] != progress[m][0]:
                    progress[m] = (n_rows[m], now)
                elif now - progress[m][1] > HANG_S and any(w["term"] is None for k, w in running.items() if k[0] == m):
                    say(f"{m}: no manifest row for {HANG_S} s; terminating its workers (hang)")
                    terminate([k for k in running if k[0] == m])
            st, fails, infra = state(b, js)
            for v, n in infra.items():
                if n >= INFRA_WARN and v not in warned:
                    warned.add(v)
                    say(f"note: {v} has {n} infrastructure failures (retried without limit)")
            pending = {m: [j for j in js if j["model"] == m and st[j["video_id"]] == "pending"] for m in models}
            live = sum((now - w["t0"]) * len(w["gpus"]) for w in running.values()) * ov.PRICE / 3600
            if ledger_total() + live >= CREDIT_CAP:
                if not running:
                    say(f"STOP: loop credit cap {CREDIT_CAP} reached (ledger {ledger_total():.1f})")
                    return
                if any(w["term"] is None for w in running.values()):
                    say(f"credit cap {CREDIT_CAP} reached (ledger {ledger_total():.1f} + running {live:.1f}); "
                        f"terminating {len(running)} workers")
                terminate(list(running))
                time.sleep(30)
                continue
            if not running and not any(pending[m] for m in models if m not in stopped):
                c = collections.Counter(st.values())
                say(f"batch {b} generation end: done {c['done']}, unknown {c['u']}, pending {c['pending']}; "
                    f"stopped {sorted(stopped) or 'none'}; ledger {ledger_total():.1f}")
                return
            free_since = {g: free_since.get(g, now) for g in ov.free_gpus(used)}
            for m in models:
                if m in stopped or not pending[m] or any(k[0] == m for k in running) or len(used) + ov.NGPU[m] > ov.MAX_GPUS:
                    continue
                free = [g for g in ov.free_gpus(used) if g in free_since and now - free_since[g] >= ov.GPU_STABLE_S]
                n = min(ov.NSHARD[m], len(free) // ov.NGPU[m], (ov.MAX_GPUS - len(used)) // ov.NGPU[m], len(pending[m]))
                if n < 1:
                    continue
                for j in pending[m]:  # a file without an ok row (worker killed between rename and row) is redone
                    if os.path.exists(j["out_path"]):
                        os.remove(j["out_path"])
                path = os.path.join(HERE, "logs", f"jobs_loop_b{b}_{m}_{HOST}.json")
                with open(path, "w") as f:
                    json.dump(pending[m], f, indent=1)
                rounds[m], progress[m] = n_rows[m], (n_rows[m], now)
                for i in range(n):
                    gpus = free[i * ov.NGPU[m]:(i + 1) * ov.NGPU[m]]
                    cmd = list(ov.CMD[m])
                    if m == "magi1":
                        cmd[3] = f"--rdzv-endpoint=localhost:{29500 + gpus[0]}"
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)), PYTHONNOUSERSITE="1",
                               HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
                               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", CUDA_DEVICE_MAX_CONNECTIONS="1",
                               NCCL_ALGO="^NVLS", OFFLOAD_T5_CACHE="true", OFFLOAD_VAE_CACHE="true",
                               WORKER_SHARD=f"{i}/{n}", MAGI_CONFIG=ov.MAGI_CONFIG, TORCH_CUDA_ARCH_LIST=ov.ARCH,
                               MANIFEST_DIR=MANIFEST, PATH=os.path.dirname(cmd[0]) + ":" + os.environ["PATH"])
                    with open(os.path.join(HERE, "logs", f"loop_b{b}_{m}_{HOST}_s{i}.log"), "a") as log:
                        p = subprocess.Popen(cmd + [path], env=env, stdout=log, stderr=subprocess.STDOUT,
                                             cwd=loop_common.REPO if m == "magi1" else PILOT, start_new_session=True)
                    lid = f"b{b}_{m}_s{i}_{int(time.time())}_{p.pid}"
                    common.append(LEDGER, dict(event="launch", id=lid, batch=b, model=m, shard=i, gpus=gpus, host=HOST,
                                               pid=p.pid, start=time.time()))
                    running[(m, i)] = dict(p=p, gpus=gpus, t0=time.time(), lid=lid, term=None)
                    used |= set(gpus)
                    say(f"launch {m} shard {i}/{n} on GPU {gpus}: {len(pending[m][i::n])} of {len(pending[m])} pending "
                        f"(counted failures so far {sum(fails[j['video_id']] for j in pending[m])})")
            time.sleep(60)
    finally:
        for sig in (signal.SIGTERM, signal.SIGHUP):  # a second signal must not cut the cleanup short
            signal.signal(sig, signal.SIG_IGN)
        terminate(list(running))
        for w in running.values():
            try:
                w["p"].wait(KILL_AFTER)
            except subprocess.TimeoutExpired:
                kill_group(w["p"].pid, signal.SIGKILL)
                w["p"].wait()
            close(w["lid"], w["t0"], w["gpus"], ov.PRICE, w["p"].returncode)
        if running:
            say(f"driver exit: stopped and charged {len(running)} running workers")


def main():
    cmd, b = sys.argv[1], int(sys.argv[2])
    assert cmd in ("jobs", "run", "status")
    if cmd == "jobs":
        js = jobs(b)
        print(json.dumps(collections.Counter((j["model"], j["condition"]) for j in js).most_common()), len(js), "jobs")
    elif cmd == "status":
        status(b)
    else:
        run(b)


if __name__ == "__main__":
    main()
