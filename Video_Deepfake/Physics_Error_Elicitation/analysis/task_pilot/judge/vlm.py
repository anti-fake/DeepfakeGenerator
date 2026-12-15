"""Layer-3 VLM judge on the 240 pilot videos with the frozen prompts/judge_vlm_v1.txt (P0 decision 11, prereg 4.4).

gemini-4-argon via the Letsur gateway; the video goes in as a `file` part (data:video/mp4;base64, filename clip.mp4; the
pilot mp4s have no audio stream, checked 2026-11-04). reasoning_effort low, temperature 0, max_tokens 4000,
media_resolution HIGH, SDK max_retries 0, timeout 300 s, at most 3 attempts 30 s apart. Usable answer = JSON with
exactly the five keys and allowed values AND prompt_tokens >= 1000; the first usable answer is final; none -> ABSTAIN.
The judge sees only the video (no prompt, model or condition). Every call goes through common.call (ledger, 15 USD cap);
hitting the cap stops the run without writing a row, so a rerun resumes.
usage: python judge/vlm.py [limit] [workers]   -> judge/vlm.jsonl (resumable)
"""
import base64
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common  # noqa: E402

J = os.path.join(HERE, "judge")
OUT = os.path.join(J, "vlm.jsonl")
PROMPT_FILE = os.path.join(HERE, "prompts", "judge_vlm_v1.txt")
PROMPT = "\n".join(l for l in open(PROMPT_FILE).read().splitlines() if not l.startswith("#")).strip()
SET = dict(model="gemini-4-argon", reasoning_effort="low", temperature=0, max_tokens=4000,
           extra_body={"media_resolution": "MEDIA_RESOLUTION_HIGH"})
ATTEMPTS, GAP_SEC, MIN_TOKENS, ORDER_SEED = 3, 30, 1000, 20261104
CATS = set(common.CATEGORIES)
STOP = threading.Event()


def client():
    from openai import OpenAI
    return OpenAI(api_key=common.api_key(), base_url=common.BASE_URL, max_retries=0, timeout=300)


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)  # noqa: E731
    ok = (isinstance(d, dict) and set(d) == {"implausible", "score", "category", "intervals", "evidence"}
          and isinstance(d["implausible"], bool)
          and isinstance(d["score"], int) and not isinstance(d["score"], bool) and 0 <= d["score"] <= 10
          and (d["category"] is None or d["category"] in CATS)
          and isinstance(d["intervals"], list) and all(isinstance(x, list) and len(x) == 2 and all(map(num, x)) for x in d["intervals"])
          and isinstance(d["evidence"], str))
    return d if ok else None


def judge(c, v, lock):
    if STOP.is_set():
        return
    du = "data:video/mp4;base64," + base64.b64encode(open(os.path.join(HERE, v["path"]), "rb").read()).decode()
    msg = [{"role": "user", "content": [{"type": "text", "text": PROMPT},
                                        {"type": "file", "file": {"file_data": du, "filename": "clip.mp4"}}]}]
    rec = {k: v[k] for k in ["video_id", "model", "cond", "k", "source_id", "side"]}
    rec.update(prompt_sha=common.sha256(PROMPT_FILE), settings=SET, attempts=[])
    final = None
    for i in range(ATTEMPTS):
        if i:
            time.sleep(GAP_SEC)
        t0 = time.time()
        try:
            r = common.call(c, "judge_vlm", reserve=0.03, messages=msg, **SET)
            a = dict(ok=True, latency=time.time() - t0, prompt_tokens=r.usage.prompt_tokens,
                     completion_tokens=r.usage.completion_tokens, text=r.choices[0].message.content)
        except RuntimeError as e:
            if "gateway cap" in str(e):
                STOP.set()
                print("STOP:", e, flush=True)
                return
            a = dict(ok=False, latency=time.time() - t0, error=f"RuntimeError: {str(e)[:300]}")
        except Exception as e:  # noqa: BLE001 - a failed call uses an attempt
            a = dict(ok=False, latency=time.time() - t0, error=f"{type(e).__name__}: {str(e)[:300]}")
        a["parsed"] = parse(a.get("text")) if a["ok"] else None
        a["low_tokens"] = bool(a["ok"] and (a["prompt_tokens"] or 0) < MIN_TOKENS)
        rec["attempts"].append(a)
        if a["parsed"] is not None and not a["low_tokens"]:
            final = a["parsed"]
            break
    rec.update(status="ok" if final else "abstain", verdict=final, n_attempts=len(rec["attempts"]), utc=common.utc())
    if not final:
        last = rec["attempts"][-1]
        rec["abstain_reason"] = last.get("error") or ("low_tokens" if last["low_tokens"] else "schema")
    with lock:
        common.append(OUT, rec)
    s = final or {}
    print(f"{v['video_id']} {rec['status']} try={rec['n_attempts']} impl={s.get('implausible')} score={s.get('score')} "
          f"cat={s.get('category')} spent={common.spent():.3f}", flush=True)


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "all" else None
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    vids = [v for v in json.load(open(os.path.join(J, "videos.json"))) if v["set"] == "pilot"]
    random.Random(ORDER_SEED).shuffle(vids)  # mix models/conditions so a partial run is representative
    done = {r["video_id"] for r in common.read(OUT)}
    todo = [v for v in vids if v["video_id"] not in done][:limit]
    before = common.spent()
    c, lock = client(), threading.Lock()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda v: judge(c, v, lock), todo))
    rows = common.read(OUT)
    n_new = len(rows) - len(done)
    used = common.spent() - before
    print(f"rows {len(rows)}/240 (+{n_new}), abstain {sum(r['status'] == 'abstain' for r in rows)}, "
          f"this run {used:.3f} USD ({used / max(n_new, 1):.4f}/video), gateway spent {common.spent():.3f}/{common.GATEWAY_CAP}")


if __name__ == "__main__":
    main()
