"""Call the candidate VLM judges on set.json through the Letsur gateway.

usage: python run_screen.py smoke   # 3 videos x 6 conditions x 1 rep -> smoke.jsonl
       python run_screen.py full    # 120 videos x 6 conditions x 2 reps -> responses.jsonl (resumable)
Every call is appended to the jsonl as it returns; finished keys are skipped on rerun.
Stops when the summed estimated_cost reaches criteria.json's cost_cap (15 if criteria.json is absent).
"""
import base64
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from openai import OpenAI

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
VID = os.environ.get("PHYSION_EVAL_VIDEOS", os.path.join(REPO, "physion-eval", "videos"))
MODELS = ["gemini-3.8-flash", "gemini-4-argon", "gemini-3.1-pro-preview"]
MODES = ["V", "F"]
N_FRAMES = 24
CATEGORIES = ["Temporal Coherence Breakdown", "Material / State Inconsistency", "Object Permanence Violation",
              "Force & Motion Inconsistency", "Causal Sequence Violation", "Contact / Interaction Failure",
              "Geometric / Collision Violation", "Other Failures"]
PROMPT = f"""You are checking an AI-generated video for physically implausible events.
Watch the whole video. Decide whether anything happens that could not happen in the real world
(for example objects appearing or vanishing, impossible motion, materials behaving wrongly, broken contact or collision).
Ignore image quality, style and camera work unless they break physical plausibility.

Answer with one JSON object only, no other text:
{{"implausible": true or false,
 "score": integer 0-10 (0 = certainly plausible, 10 = certainly implausible),
 "category": one of {json.dumps(CATEGORIES)} or null,
 "intervals": [[start_seconds, end_seconds], ...] where the implausible event is visible ([] if none),
 "evidence": "one sentence"}}"""
SETTINGS = dict(reasoning_effort="low", temperature=0, max_tokens=4000)
V_EXTRA = {"media_resolution": "MEDIA_RESOLUTION_HIGH"}  # video: ~280 tokens/frame at ~1 fps
F_EXTRA = {"media_resolution": "MEDIA_RESOLUTION_LOW"}  # images: ~280 tokens each, same per-frame detail as V
CRIT = os.path.join(HERE, "criteria.json")
CAP = json.load(open(CRIT))["cost_cap"] if os.path.exists(CRIT) else 15.0
MIN_V_TOKENS = json.load(open(CRIT))["min_video_prompt_tokens"] if os.path.exists(CRIT) else 500


def client():
    """Key and base URL as in task_pilot/common.py: LETSUR_API_KEY from the environment or <REPO>/.env."""
    key = os.environ.get("LETSUR_API_KEY")
    if not key:
        for line in open(os.path.join(REPO, ".env")):
            if line.startswith("LETSUR_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    base_url = os.environ.get("LETSUR_BASE_URL", "https://gw.letsur.ai/v1")
    return OpenAI(api_key=key, base_url=base_url, max_retries=0, timeout=300)


def frames(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    imgs = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        imgs.append(f)
    idx = np.rint(np.linspace(0, len(imgs) - 1, N_FRAMES)).astype(int)
    return [(i / fps, base64.b64encode(cv2.imencode(".jpg", imgs[i], [cv2.IMWRITE_JPEG_QUALITY, 90])[1]).decode())
            for i in idx]


def content(file, mode):
    path = os.path.join(VID, file + ".mp4")
    if mode == "V":
        du = "data:video/mp4;base64," + base64.b64encode(open(path, "rb").read()).decode()
        return [{"type": "text", "text": PROMPT}, {"type": "file", "file": {"file_data": du, "filename": "clip.mp4"}}]
    parts = [{"type": "text", "text": PROMPT + f"\n\nThe video is given as {N_FRAMES} frames sampled uniformly over its full length, each labelled with its time."}]
    for t, b in frames(path):
        parts += [{"type": "text", "text": f"t={t:.2f}s"},
                  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}}]
    return parts


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        assert isinstance(d["implausible"], bool) and 0 <= float(d["score"]) <= 10
        assert all(len(x) == 2 for x in d["intervals"])
        return d
    except Exception:
        return None


class Runner:
    def __init__(self, out):
        self.out, self.lock, self.cost, self.stop = out, threading.Lock(), 0.0, False
        self.done = set()
        if os.path.exists(out):
            for line in open(out):
                r = json.loads(line)
                self.cost += r.get("cost") or 0.0
                self.done.add((r["file"], r["model"], r["mode"], r["rep"]))
        self.c = client()

    def call(self, job):
        file, model, mode, rep = job
        if self.stop or job in self.done:
            return
        msg = [{"role": "user", "content": content(file, mode)}]
        rec = dict(file=file, model=model, mode=mode, rep=rep, attempts=[])
        for attempt in range(2):
            t0 = time.time()
            try:
                r = self.c.chat.completions.create(model=model, messages=msg, **SETTINGS,
                                                   extra_body=V_EXTRA if mode == "V" else F_EXTRA)
                d = r.model_dump()
                a = dict(ok=True, latency=time.time() - t0, prompt_tokens=r.usage.prompt_tokens,
                         completion_tokens=r.usage.completion_tokens,
                         cost=float((d.get("estimated_cost") or {}).get("amount") or 0.0), text=r.choices[0].message.content)
            except Exception as e:
                a = dict(ok=False, latency=time.time() - t0, error=f"{type(e).__name__}: {str(e)[:300]}", cost=0.0)
            a["parsed"] = parse(a.get("text")) if a["ok"] else None
            a["video_dropped"] = bool(a["ok"] and mode == "V" and a["prompt_tokens"] < MIN_V_TOKENS)
            rec["attempts"].append(a)
            with self.lock:
                self.cost += a["cost"] or 0.0
                if self.cost >= CAP:
                    self.stop = True
            if a["parsed"] is not None and not a["video_dropped"]:
                break
        last = rec["attempts"][-1]
        rec.update(parsed=last["parsed"], video_dropped=last["video_dropped"],
                   cost=sum(x["cost"] or 0.0 for x in rec["attempts"]))
        with self.lock:
            with open(self.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{file[:12]} {model:24s} {mode} r{rep} parsed={rec['parsed'] is not None} "
                  f"tok={last.get('prompt_tokens')} cost_total={self.cost:.3f}", flush=True)


def main():
    stage = sys.argv[1]
    vids = json.load(open(os.path.join(HERE, "set.json")))["videos"]
    if stage == "smoke":
        vids, reps, out = [vids[0], vids[60], vids[1]], [0], os.path.join(HERE, "smoke.jsonl")
    elif stage == "smoke_f":
        vids, reps, out = [vids[0]], [0], os.path.join(HERE, "smoke_f.jsonl")
    else:
        assert os.path.exists(CRIT), "freeze criteria.json before the full run"
        reps, out = [0, 1], os.path.join(HERE, "responses.jsonl")
    jobs = [(v["file"], m, mode, rep) for rep in reps for v in vids for m in MODELS
            for mode in (["F"] if stage == "smoke_f" else MODES)]
    run = Runner(out)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(run.call, jobs))
    print(f"done; total cost {run.cost:.3f}; stopped_at_cap={run.stop}")


if __name__ == "__main__":
    main()
