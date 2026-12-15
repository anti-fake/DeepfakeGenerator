"""Score layer 2 on the 240 pilot videos with the unchanged v1 rule (events() of judge_layer_pilot/score_layer2_sub.py).

Primary metric (P0 decision 4): per-video vanish flag over all objects (caption + frame-0 image phrases); 1 if any valid
object has a vanish event (an event that is not an exit), else 0. Missing (never 0): no frame-0 object, compute failure
or missing output. Missing videos go to the VLM-only path. The caption-only flag is written for reference only.
usage: python judge/score_l2.py <sam3|owlv2>   -> judge/layer2.jsonl
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "..", "judge_layer_pilot"))
J = os.path.join(HERE, "judge")


def main():
    import numpy as np
    from score_layer2_sub import events
    tool = sys.argv[1]
    base = os.path.join(J, f"layer2_{tool}")
    meta, err = {}, {}
    for sh in sorted(os.listdir(base)):
        for name in os.listdir(os.path.join(base, sh)):
            if name.endswith("_meta.jsonl"):
                for l in open(os.path.join(base, sh, name)):
                    m = json.loads(l)
                    meta[m["file"]] = (m, os.path.join(base, sh, "npz", m["file"] + ".npz"))
            elif name == "errors.jsonl":
                for l in open(os.path.join(base, sh, name)):
                    e = json.loads(l)
                    err[e["file"]] = e["error"]
    vids = [v for v in json.load(open(os.path.join(J, "videos.json"))) if v["set"] == "pilot"]
    rows = []
    for v in vids:
        r = {k: v[k] for k in ["video_id", "model", "cond", "k", "source_id", "side"]}
        r["tool"] = tool
        if v["video_id"] in meta:
            m, npz = meta[v["video_id"]]
            r.update(n_objects=len(m["objects"]), objects=[(o["prompt"], o["source"]) for o in m["objects"]])
            if not m["objects"]:
                r.update(status="missing", reason="no_frame0_object", flag=None)
            else:
                z = np.load(npz)
                out = {}
                for name, keep in [("all", lambda o: True), ("caption", lambda o: "caption" in o["source"])]:
                    ev = events(m, z, keep)
                    out[name] = (ev, any(e["cls"] == "vanish" for e in ev))
                r.update(status="ok", flag=int(out["all"][1]), events=out["all"][0],
                         ref_caption_flag=int(out["caption"][1]) if any("caption" in o["source"] for o in m["objects"]) else None)
        else:
            r.update(status="missing", reason="compute_failure: " + err[v["video_id"]] if v["video_id"] in err else "not_run",
                     flag=None)
        rows.append(r)
    with open(os.path.join(J, "layer2.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in rows if r["status"] == "ok"]
    print(f"tool {tool}: ok {len(ok)}, flagged {sum(r['flag'] for r in ok)}, missing {len(rows) - len(ok)} "
          f"({sum(r.get('reason') == 'not_run' for r in rows)} not run)")
    for m in ["wan22", "ltx2", "magi1"]:
        for c in ["t0", "ta"]:
            g = [r for r in rows if r["model"] == m and r["cond"] == c]
            print(f"  {m:6s}{c}: n {len(g)}, flagged {sum((r['flag'] or 0) for r in g)}, missing {sum(r['status'] != 'ok' for r in g)}")


if __name__ == "__main__":
    main()
