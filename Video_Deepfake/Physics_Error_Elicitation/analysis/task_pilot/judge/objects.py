"""Layer-2 object list per source, made once and shared by every model, condition and seed (P0 decision 4).

Caption objects: 1-3 noun phrases from the T_0 caption (ASK of judge_layer_pilot/extract_prompts.py). Image objects: up to 6
from the source image = frame 0 of every I2V video (ASK_IMG of judge_layer_pilot/build_set_sub.py). Same model and
settings as v1: gemini-3.8-flash, temperature 0, reasoning low, max_tokens 2000, through common.call (ledger + cap).
A source whose answer cannot be parsed keeps an empty list there (layer 2 then marks its videos missing).
usage: python judge/objects.py   -> judge/objects.json
"""
import base64
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "judge_layer_pilot"))
import common  # noqa: E402
from build_set_sub import ASK_IMG  # noqa: E402
from extract_prompts import ASK  # noqa: E402

OUT = os.path.join(HERE, "judge", "objects.json")
SET = dict(model="gemini-3.8-flash", temperature=0, reasoning_effort="low", max_tokens=2000)


def ask(c, content, n):
    r = common.call(c, "l2_objects", reserve=0.01, messages=[{"role": "user", "content": content}], **SET)
    m = re.search(r"\[.*\]", r.choices[0].message.content or "", re.S)
    try:
        out = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        out = None
    ok = isinstance(out, list) and all(isinstance(x, str) for x in out)
    return (out[:n] if ok else []), (None if ok else (r.choices[0].message.content or "")[:300])


def main():
    vids = json.load(open(os.path.join(HERE, "judge", "videos.json")))
    pool = {r["source_id"]: r for r in common.pool()}
    done = json.load(open(OUT))["sources"] if os.path.exists(OUT) else {}
    c = common.client()
    for s in sorted({v["source_id"] for v in vids}):
        if s in done:
            continue
        common.assert_not_sealed(s)
        img = base64.b64encode(open(os.path.join(common.POOL, pool[s]["image"]), "rb").read()).decode()
        cap, e1 = ask(c, ASK + pool[s]["prompt"], 3)
        im, e2 = ask(c, [{"type": "text", "text": ASK_IMG},
                         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}}], 6)
        done[s] = dict(caption_prompts=cap, image_prompts=im, errors=[e for e in (e1, e2) if e])
        print(s[:16], cap, im, flush=True)
        common.write_json(OUT, dict(settings=SET, ask_sha=common.sha_text(ASK), ask_img_sha=common.sha_text(ASK_IMG),
                                    utc=common.utc(), sources=done))
    print("sources", len(done), "| gateway spent", round(common.spent(), 3))


if __name__ == "__main__":
    main()
