"""Shared helpers for the baseline pilot.

JSONL appends, sha256, freeze log, gateway client with a spending ledger and cap, and the sealed-source guard that
every stage calls before touching a source.
"""
import datetime
import hashlib
import json
import os
import subprocess
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
POOL = os.path.join(REPO, "data_share/physion_eval_gen_request_2026-09-28")
SPLITS = os.path.join(HERE, "splits.json")
LEDGER = os.path.join(HERE, "gateway_ledger.jsonl")
GATEWAY_CAP = 15.0  # USD for the whole pilot
CATEGORIES = ["Object Permanence", "Solidity", "Shape/Volume", "Causal", "Contact", "Force & Motion"]  # priority order
_lock = threading.Lock()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def head():
    return subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def append(path, row):
    with _lock, open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def read(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def write_json(path, obj):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def freeze(item, path, note=""):
    append(os.path.join(HERE, "freeze_log.jsonl"),
           dict(item=item, path=os.path.relpath(path, REPO), sha256=sha256(path), utc=utc(), head=head(), note=note))


def pool():
    import csv
    return list(csv.DictReader(open(os.path.join(POOL, "prompts.csv"))))


def assert_not_sealed(source_id):
    sources = json.load(open(SPLITS))["sources"]
    assert sources[source_id]["split"] != "sealed", f"sealed source {source_id} must not be used before the loop ends"


BASE_URL = os.environ.get("LETSUR_BASE_URL", "https://gw.letsur.ai/v1")  # any OpenAI-compatible gateway


def api_key():
    """LETSUR_API_KEY from the environment, else from the LETSUR_API_KEY= line of <REPO>/.env."""
    if os.environ.get("LETSUR_API_KEY"):
        return os.environ["LETSUR_API_KEY"]
    for line in open(os.path.join(REPO, ".env")):
        if line.startswith("LETSUR_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("set LETSUR_API_KEY in the environment or in .env")


def client():
    from openai import OpenAI
    return OpenAI(api_key=api_key(), base_url=BASE_URL, max_retries=2, timeout=300)


def spent():
    return sum(r["cost"] for r in read(LEDGER))


_reserved = [0.0]  # USD held by calls in flight (P0 decision 9: reserve before dispatch)


def call(c, stage, reserve=0.05, **kw):
    """One gateway chat call, logged to the ledger. Refuses to start if spent + in-flight reservations + this call's
    reservation would exceed the pilot cap, so concurrent calls cannot overshoot it by more than an underestimate."""
    with _lock:
        if spent() + _reserved[0] + reserve > GATEWAY_CAP:
            raise RuntimeError(f"gateway cap {GATEWAY_CAP} USD reached (spent {spent():.3f}, reserved {_reserved[0]:.3f})")
        _reserved[0] += reserve
    try:
        r = c.chat.completions.create(**kw)
    finally:
        with _lock:
            _reserved[0] -= reserve
    d = r.model_dump()
    u = d.get("usage") or {}
    append(LEDGER, dict(ts=utc(), stage=stage, model=kw["model"], tokens_in=u.get("prompt_tokens"),
                        tokens_out=u.get("completion_tokens"),
                        cost=float((d.get("estimated_cost") or {}).get("amount") or 0.0)))
    return r
