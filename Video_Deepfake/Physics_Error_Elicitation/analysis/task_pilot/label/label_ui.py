"""Labeling UI for the 240 blind pilot videos, run from label/label.ipynb in VS Code (kernel: micromamba env `label`,
registered as Jupyter kernel "label (micromamba)"; needs ipywidgets and anywidget).

Reads only label/page/items.json and label/page/videos/ (blind ids; no model, prompt, condition or judge output).
Each save appends one JSON line to label/page/labels.jsonl; the last line per blind_id is the label. Inputs follow P0
decision 12: no error / error / can't judge; whole-video collapse (layer-0 audit); primary category and up to two
secondary categories, each with intervals [a, b] and/or points t in seconds; seconds spent and UTC time are recorded
automatically, with the sha256 of this file.

2026-11-04 v2: times are taken from the paused player (Player.time = the video element's currentTime), not typed by
eye. Mark buttons work only while the video is paused, so the recorded time is the frame on screen. The text fields
stay editable for corrections.
"""
import datetime
import hashlib
import json
import os
import re
import time

import anywidget
import ipywidgets as W
import traitlets
from IPython.display import display

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "page")
OUT = os.path.join(PAGE, "labels.jsonl")
UI_SHA = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
MAX_T = 6.0  # every pilot clip is about 5 s
CATS = [
    ("Object Permanence", "있어야 할 물체가 사라지거나, 갑자기 나타나거나, 복제된다"),
    ("Solidity", "단단한 물체끼리 서로 통과하거나 파고든다"),
    ("Shape/Volume", "단단한 물체의 모양·크기·부피가 이유 없이 바뀐다"),
    ("Causal", "원인 없이 결과가 생기거나 순서가 뒤바뀐다(예: 부딪히기 전에 유리가 깨짐)"),
    ("Contact", "손·도구·물체가 닿아야 할 때 닿지 않거나 붙어 버린다(떠 있는 손잡기, 달라붙은 물체)"),
    ("Force & Motion", "중력·관성·운동량을 무시한다(떠다님, 갑작스러운 정지, 이상한 궤적)"),
]
NAMES = [c for c, _ in CATS]
STATUS = ["오류 없음", "오류 있음", "판단 불가"]
STEP_SMALL, STEP_BIG = 0.04, 0.5

_JS = """
export default {
  render({ model, el }) {
    const v = document.createElement("video");
    Object.assign(v, { width: 768, height: 432, controls: true, muted: true, playsInline: true, preload: "auto" });
    v.style.background = "#000";
    const bar = document.createElement("div");
    bar.style.cssText = "display:flex;gap:6px;align-items:center;margin:6px 0;font:14px sans-serif";
    const btn = (label, fn) => { const b = document.createElement("button"); b.textContent = label;
      b.style.cssText = "padding:4px 10px;cursor:pointer"; b.onclick = fn; bar.appendChild(b); return b; };
    const step = (d) => { v.pause(); v.currentTime = Math.max(0, Math.min(v.duration || 0, v.currentTime + d)); };
    const play = btn("▶ / ⏸", () => (v.paused ? v.play() : v.pause()));
    btn("« 0.5초", () => step(-%(big)s)); btn("‹ 한 칸", () => step(-%(small)s));
    btn("한 칸 ›", () => step(%(small)s)); btn("0.5초 »", () => step(%(big)s));
    const sp = document.createElement("select");
    for (const r of [0.25, 0.5, 1]) { const o = document.createElement("option"); o.value = r; o.textContent = "속도 " + r + "x";
      if (r === 1) o.selected = true; sp.appendChild(o); }
    sp.onchange = () => { v.playbackRate = +sp.value; }; bar.appendChild(sp);
    const t = document.createElement("span"); t.style.cssText = "margin-left:10px;font:bold 16px monospace"; bar.appendChild(t);
    const show = () => { t.textContent = "현재 " + v.currentTime.toFixed(2) + " s" + (v.paused ? " (멈춤)" : " (재생 중)"); };
    const push = () => { show(); model.set("time", v.currentTime); model.set("paused", v.paused);
      model.set("duration", isFinite(v.duration) ? v.duration : 0); model.save_changes(); };
    for (const e of ["pause", "play", "seeked", "loadedmetadata", "ended"]) v.addEventListener(e, push);
    v.addEventListener("timeupdate", show);
    let url = null;
    const load = () => { const d = model.get("value"); if (!d || !d.byteLength) return;
      if (url) URL.revokeObjectURL(url); url = URL.createObjectURL(new Blob([d], { type: "video/mp4" }));
      v.src = url; v.playbackRate = +sp.value; v.load(); v.play().catch(() => {}); };
    model.on("change:value", load); load();
    el.appendChild(v); el.appendChild(bar);
    return () => { if (url) URL.revokeObjectURL(url); };
  },
};
""" % dict(big=STEP_BIG, small=STEP_SMALL)


class Player(anywidget.AnyWidget):
    """<video> whose currentTime, paused state and duration are synced back to Python."""
    _esm = _JS
    value = traitlets.Bytes(b"").tag(sync=True)
    time = traitlets.Float(0.0).tag(sync=True)
    paused = traitlets.Bool(True).tag(sync=True)
    duration = traitlets.Float(0.0).tag(sync=True)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def parse(text, kind):
    """'1.2-2.5, 3-3.4' -> [[1.2, 2.5], [3.0, 3.4]]; '2.4, 4' -> [2.4, 4.0]. Raises ValueError with a Korean message."""
    out = []
    for tok in [t.strip() for t in re.split(r"[,;]", text or "") if t.strip()]:
        if kind == "interval":
            m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*[-~]\s*(\d+(?:\.\d+)?)", tok)
            if not m:
                raise ValueError(f"구간 '{tok}'을 읽을 수 없습니다. 예: 1.20-2.48")
            a, b = float(m.group(1)), float(m.group(2))
            if not 0 <= a < b <= MAX_T:
                raise ValueError(f"구간 '{tok}': 0 ≤ 시작 < 끝 ≤ {MAX_T}초여야 합니다")
            out.append([a, b])
        else:
            if not re.fullmatch(r"\d+(?:\.\d+)?", tok):
                raise ValueError(f"시점 '{tok}'을 읽을 수 없습니다. 예: 2.40")
            t = float(tok)
            if not 0 <= t <= MAX_T:
                raise ValueError(f"시점 '{tok}': 0~{MAX_T}초여야 합니다")
            out.append(t)
    return out


def load():
    labels = {}
    if os.path.exists(OUT):
        for line in open(OUT):
            r = json.loads(line)
            labels[r["blind_id"]] = r
    return labels


class Row:
    def __init__(self, rank, title):
        self.rank, self.title = rank, title
        self.cat = W.Dropdown(options=[("(없음)", None)] + [(c, c) for c in NAMES], value=None,
                              description=title, layout=W.Layout(width="300px"))
        self.iv = W.Text(placeholder="구간: 아래 버튼으로 기록", description="구간", layout=W.Layout(width="330px"))
        self.pt = W.Text(placeholder="시점: 아래 버튼으로 기록", description="시점", layout=W.Layout(width="230px"))
        self.box = W.HBox([self.cat, self.iv, self.pt])

    def add(self, field, text):
        w = self.iv if field == "iv" else self.pt
        w.value = (w.value.strip().rstrip(",") + ", " if w.value.strip() else "") + text

    def set(self, e):
        self.cat.value = e["category"] if e else None
        self.iv.value = ", ".join(f"{a:.2f}-{b:.2f}" for a, b in e["intervals"]) if e else ""
        self.pt.value = ", ".join(f"{t:.2f}" for t in e["points"]) if e else ""

    def get(self):
        if self.cat.value is None:
            if self.iv.value.strip() or self.pt.value.strip():
                raise ValueError(f"{self.title}: 범주를 고르지 않고 시간을 기록했습니다")
            return None
        iv, pt = parse(self.iv.value, "interval"), parse(self.pt.value, "point")
        if not iv and not pt:
            raise ValueError(f"{self.cat.value}: 구간이나 시점을 하나 이상 기록해 주세요")
        return dict(category=self.cat.value, rank=self.rank, intervals=iv, points=pt)


HELP = (
    "<ul>" + "".join(f"<li><b>{c}</b>: {d}</li>" for c, d in CATS) + "</ul>"
    "<p>여러 범주가 겹치면 우선순위(위 목록 순서)가 높은 것을 주 범주로 고릅니다.</p>"
    "<p><b>구간과 시점</b><br>"
    "· <b>구간</b>: 오류가 <i>얼마 동안 보이는</i> 경우. 오류가 처음 보이는 프레임에서 <b>시작 표시</b>, 마지막으로 보이는 프레임에서 "
    "<b>끝 표시</b>. 예: 손이 컵을 2.10초부터 2.80초까지 통과함, 물체가 1초 동안 공중에 떠 있음.<br>"
    "· <b>시점</b>: 오류가 <i>한 순간</i>에 일어나 길이가 없는 경우. 바뀌는 첫 프레임에서 <b>시점 추가</b>. "
    "예: 물체가 3.24초에 갑자기 사라짐(그 뒤로는 그냥 없는 상태), 공이 2.40초에 갑자기 멈춤.<br>"
    "· 채점: 구간은 judge 구간이 사람 구간의 70% 이상을 덮으면, 시점은 judge 구간이 ±0.5초 안에 닿으면 맞힌 것으로 봅니다"
    "(사전등록 6절). 길게 보이는 오류를 시점 하나로 적거나, 순간적인 오류를 긴 구간으로 적으면 채점이 틀어집니다.</p>"
    "<p><b>기록 방법</b>: 영상을 멈추고(▶/⏸ 또는 한 칸 ‹ ›로 프레임 이동, 필요하면 속도 0.25x) 위쪽 <b>기록할 곳</b>을 고른 뒤 버튼을 "
    "누르면, 멈춘 화면의 정확한 시각이 그 줄에 들어갑니다. 잘못 넣었으면 칸의 글자를 직접 지우면 됩니다. 처음 1초 안의 일도 그대로 "
    "기록합니다(분석에서 따로 처리). 영상 전체 붕괴는 오류 여부와 따로 표시하고, 애매하면 붕괴가 아닙니다. 노이즈가 조금 있는 것은 "
    "붕괴가 아니며 물리 오류가 없으면 오류 없음입니다.</p>")


def run(reviewer):
    items = json.load(open(os.path.join(PAGE, "items.json")))
    labels = load()
    st = dict(i=next((k for k, it in enumerate(items) if it["blind_id"] not in labels), 0), t0=time.time(), start=None)

    head = W.HTML()
    player = Player()
    status = W.ToggleButtons(options=STATUS, value=None)
    collapse = W.Checkbox(description="영상 전체 붕괴 (화면 전체 노이즈·블러, 장면 전환(컷), 장면 전체 붕괴, 멈춘 영상)",
                          layout=W.Layout(width="760px"), indent=False)
    rows = [Row("primary", "주 범주"), Row("secondary", "부 범주 1"), Row("secondary", "부 범주 2")]
    target = W.ToggleButtons(options=[(r.title, k) for k, r in enumerate(rows)], value=0, description="기록할 곳")
    start_b = W.Button(description="구간 시작 표시", icon="step-backward")
    end_b = W.Button(description="구간 끝 표시 → 추가", icon="step-forward", button_style="info")
    point_b = W.Button(description="시점 추가", icon="map-marker", button_style="info")
    pending = W.HTML()
    note = W.Text(placeholder="메모(선택)", layout=W.Layout(width="760px"))
    msg = W.HTML()
    prev_b, save_b, skip_b = W.Button(description="◀ 이전"), W.Button(description="저장 후 다음 ▶", button_style="primary"), W.Button(description="건너뛰기")
    goto, go_b = W.BoundedIntText(min=1, max=len(items), layout=W.Layout(width="90px")), W.Button(description="번호로 이동")
    help_ = W.Accordion(children=[W.HTML(HELP)])
    help_.set_title(0, "범주 정의 · 구간과 시점 · 기록 방법")

    def say(text, ok=False):
        msg.value = f"<b style='color:{'#070' if ok else '#c00'}'>{text}</b>" if text else ""

    def now():
        if not player.paused:
            raise ValueError("먼저 영상을 멈추세요(▶/⏸). 멈춘 화면의 시각을 기록합니다")
        return round(player.time, 2)

    def mark_start(_):
        try:
            st["start"] = now()
        except ValueError as e:
            return say(e)
        pending.value = f"구간 시작 <b>{st['start']:.2f} s</b> → 끝 프레임으로 이동해 <b>구간 끝 표시</b>를 누르세요"
        say("")

    def mark_end(_):
        try:
            b = now()
            if st["start"] is None:
                raise ValueError("먼저 구간 시작 표시를 누르세요")
            if b <= st["start"]:
                raise ValueError(f"끝({b:.2f})이 시작({st['start']:.2f})보다 뒤여야 합니다")
        except ValueError as e:
            return say(e)
        r = rows[target.value]
        r.add("iv", f"{st['start']:.2f}-{b:.2f}")
        say(f"{r.title}에 구간 {st['start']:.2f}-{b:.2f} 추가", ok=True)
        st["start"] = None
        pending.value = ""

    def mark_point(_):
        try:
            t = now()
        except ValueError as e:
            return say(e)
        r = rows[target.value]
        r.add("pt", f"{t:.2f}")
        say(f"{r.title}에 시점 {t:.2f} 추가", ok=True)

    def show():
        it = items[st["i"]]
        player.value = open(os.path.join(PAGE, it["src"]), "rb").read()
        r = labels.get(it["blind_id"])
        status.value = None if r is None else ("판단 불가" if r["cant"] else "오류 없음" if r["none"] else "오류 있음")
        collapse.value = bool(r and r.get("collapse"))
        errs = (r or {}).get("errors", [])
        pri = [e for e in errs if e["rank"] == "primary"]
        sec = [e for e in errs if e["rank"] == "secondary"]
        rows[0].set(pri[0] if pri else None)
        for k, row in enumerate(rows[1:]):
            row.set(sec[k] if k < len(sec) else None)
        note.value = (r or {}).get("note", "")
        target.value, st["start"], pending.value = 0, None, ""
        head.value = (f"<h3>{st['i'] + 1} / {len(items)} &nbsp; <code>{it['blind_id']}</code> &nbsp; "
                      f"{'저장됨' if r else '새 영상'} &nbsp;·&nbsp; 완료 {len(labels)} / {len(items)}</h3>")
        goto.value = st["i"] + 1
        st["t0"] = time.time()

    def move(d):
        st["i"] = max(0, min(len(items) - 1, st["i"] + d))
        say("")
        show()

    def save(_):
        it = items[st["i"]]
        try:
            if status.value is None:
                raise ValueError("오류 없음 / 오류 있음 / 판단 불가 중 하나를 고르세요")
            errs = []
            if status.value == "오류 있음":
                got = [row.get() for row in rows]
                if got[0] is None:
                    raise ValueError("오류 있음이면 주 범주를 골라 주세요")
                errs = [g for g in got if g]
                cats = [e["category"] for e in errs]
                if len(set(cats)) != len(cats):
                    raise ValueError("같은 범주를 두 번 골랐습니다")
            if st["start"] is not None:
                raise ValueError(f"구간 시작 {st['start']:.2f}만 표시하고 끝을 표시하지 않았습니다")
            rec = dict(blind_id=it["blind_id"], reviewer=reviewer, none=status.value == "오류 없음",
                       cant=status.value == "판단 불가", collapse=collapse.value, errors=errs, note=note.value.strip(),
                       elapsed_s=round(time.time() - st["t0"], 1), ts=utc(), ui_sha=UI_SHA)
        except ValueError as e:
            return say(e)
        with open(OUT, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        labels[it["blind_id"]] = rec
        nxt = next((k for k in list(range(st["i"] + 1, len(items))) + list(range(st["i"])) if items[k]["blind_id"] not in labels), None)
        if nxt is None:
            say("240편 모두 저장했습니다.", ok=True)
            show()
            return
        st["i"] = nxt
        say(f"저장했습니다 ({it['blind_id']}).", ok=True)
        show()

    start_b.on_click(mark_start)
    end_b.on_click(mark_end)
    point_b.on_click(mark_point)
    prev_b.on_click(lambda _: move(-1))
    skip_b.on_click(lambda _: move(1))
    save_b.on_click(save)
    go_b.on_click(lambda _: (st.update(i=goto.value - 1), show()))
    display(W.VBox([head, player, status, collapse, *[r.box for r in rows], target,
                    W.HBox([start_b, end_b, point_b]), pending, note,
                    W.HBox([prev_b, save_b, skip_b, goto, go_b]), msg, help_]))
    show()
    return dict(status=status, collapse=collapse, rows=rows, target=target, player=player,
                start=start_b, end=end_b, point=point_b, save=save_b, msg=msg, head=head)  # for tests
