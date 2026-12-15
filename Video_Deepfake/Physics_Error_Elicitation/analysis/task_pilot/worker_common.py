"""Stdlib-only job loop shared by the generation workers (each worker runs in its own env).

A job file is a JSON list of {video_id, source_id, model, condition, k, seed, prompt, image, out_path}.
For each job whose out_path is missing: generate to <out_path>.part.mp4, rename, append one manifest row to
<MANIFEST_DIR or manifest/>/<model>_<host>_<pid>.jsonl (error rows carry the exception type and the traceback's
last 2,000 characters). A failing video is retried once with the same seed; a second failure stops
the worker with exit code 3 so the driver stops that model only.

Several servers may share this directory over NFS. host_policy.json says which host may run which
model; a worker on any other host exits 0 at once. Before generating, a worker takes <out_path>.claim with O_EXCL
(atomic on NFSv4), so two workers never make the same video. A claim left by a dead process on this host is taken
over; a claim held by another host is always respected.
"""
import json
import os
import socket
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
HOST = socket.gethostname()


def host_allowed(model):
    """False when host_policy.json lists this model for other hosts only."""
    path = os.path.join(HERE, "host_policy.json")
    hosts = json.load(open(path)).get(model) if os.path.exists(path) else None
    return hosts is None or HOST in hosts


def exit_if_not_allowed(model):
    if not host_allowed(model):
        print(f"[host] {model} is not assigned to {HOST} (host_policy.json); exiting without work", flush=True)
        sys.exit(0)


def claim(out_path):
    """Take <out_path>.claim atomically. Returns True when this process owns it."""
    path = out_path + ".claim"
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                host, pid = open(path).read().split()[:2]
            except (OSError, ValueError):
                return False
            if host == HOST and not os.path.exists(f"/proc/{pid}"):  # dead owner on this host: take over
                os.remove(path)
                continue
            print(f"[skip] {os.path.basename(out_path)} claimed by {host} pid {pid}", flush=True)
            return False
        os.write(fd, f"{HOST} {os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n".encode())
        os.close(fd)
        return True
    return False


def release(out_path):
    try:
        os.remove(out_path + ".claim")
    except FileNotFoundError:
        pass


def run_jobs(job_file, model, generate, rank0=True, extra=None, decide=None):
    """decide: for multi-rank workers, a function that broadcasts rank 0's claim result to every rank."""
    jobs = json.load(open(job_file))
    i, n = map(int, os.environ.get("WORKER_SHARD", "0/1").split("/"))  # shard i of n takes jobs[i::n]
    jobs = jobs[i::n][::-1] if os.environ.get("WORKER_REVERSE") else jobs[i::n]  # reverse: helpers start from the end
    mdir = os.environ.get("MANIFEST_DIR", os.path.join(HERE, "manifest"))  # the main loop keeps its rows apart
    shard = os.path.join(mdir, f"{model}_{HOST}_{os.getpid()}.jsonl")
    for j in jobs:
        if os.path.exists(j["out_path"]):
            continue
        os.makedirs(os.path.dirname(j["out_path"]), exist_ok=True)
        mine = claim(j["out_path"]) if rank0 else None
        if decide:
            mine = decide(mine)
        if not mine or os.path.exists(j["out_path"]):  # claimed elsewhere, or finished between check and claim
            if mine and rank0:
                release(j["out_path"])
            continue
        for attempt in (1, 2):
            t0 = time.time()
            try:
                info = generate(j, j["out_path"] + ".part.mp4") or {}
                if rank0:
                    os.replace(j["out_path"] + ".part.mp4", j["out_path"])
                    row = dict(j, status="ok", gen_secs=round(time.time() - t0, 1), attempt_gen=attempt, host=HOST,
                               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **info, **(extra or {}))
                    with open(shard, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(f"[done] {j['video_id']} {row['gen_secs']}s", flush=True)
                    release(j["out_path"])
                break
            except Exception as e:
                traceback.print_exc()
                if rank0:
                    with open(shard, "a") as f:
                        f.write(json.dumps(dict(j, status="error", attempt_gen=attempt, host=HOST, etype=type(e).__name__,
                                                error=traceback.format_exc()[-2000:])) + "\n")
                if attempt == 2:
                    if rank0:
                        release(j["out_path"])
                    print(f"[fail] {j['video_id']} twice; stopping {model}", flush=True)
                    sys.exit(3)
