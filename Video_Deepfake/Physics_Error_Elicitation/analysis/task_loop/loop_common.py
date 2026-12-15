"""Shared paths and the freeze log for the main loop (prereg 14, 2026-11-26).

Pilot files are read from analysis/task_pilot and never written; loop outputs live here.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(os.path.dirname(HERE), "task_pilot")
sys.path.append(PILOT)
import common  # noqa: E402  (pilot helpers: sha256, utc, head, append, read)

REPO = common.REPO
FREEZE_LOG = os.path.join(HERE, "freeze_log.jsonl")
# Gateway calls made through common.call() in a loop process are charged to the loop's own ledger and cap
# (prereg 14, 11-23: 20 USD, separate from the pilot's 15 USD). common.call/spent read these globals at call time.
common.LEDGER = os.path.join(HERE, "gateway_ledger.jsonl")
common.GATEWAY_CAP = 20.0


def freeze(item, path, note=""):
    common.append(FREEZE_LOG, dict(item=item, path=os.path.relpath(path, REPO), sha256=common.sha256(path),
                                   utc=common.utc(), head=common.head(), note=note))
