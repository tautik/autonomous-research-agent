"""Build the HLD .excalidraw (dark theme). Deterministic top-to-bottom flow + CoALA feedback loop."""
import json

E = []
_seed = [1000]
def sid():
    _seed[0] += 1
    return _seed[0]

BASE = dict(fillStyle="solid", strokeWidth=2, strokeStyle="solid", roughness=0, opacity=100, angle=0,
            isDeleted=False, groupIds=[], link=None, locked=False, version=1)

def rect(id, x, y, w, h, fill, stroke, dashed=False):
    E.append({"type": "rectangle", "id": id, "x": x, "y": y, "width": w, "height": h,
              "strokeColor": stroke, "backgroundColor": fill, "roundness": {"type": 3},
              "boundElements": [{"id": id + "_t", "type": "text"}], "seed": sid(), "versionNonce": sid(),
              "strokeStyle": "dashed" if dashed else "solid", **{k: v for k, v in BASE.items() if k != "strokeStyle"}})
    return id

def diamond(id, x, y, w, h, fill, stroke):
    E.append({"type": "diamond", "id": id, "x": x, "y": y, "width": w, "height": h,
              "strokeColor": stroke, "backgroundColor": fill, "roundness": None,
              "boundElements": [{"id": id + "_t", "type": "text"}], "seed": sid(), "versionNonce": sid(), **BASE})
    return id

def btext(pid, text, x, y, w, h, color, fs=15):
    nl = text.count("\n") + 1
    th = nl * (fs + 6)
    E.append({"type": "text", "id": pid + "_t", "x": x + 8, "y": y + h / 2 - th / 2, "width": w - 16, "height": th,
              "text": text, "originalText": text, "fontSize": fs, "fontFamily": 3, "textAlign": "center",
              "verticalAlign": "middle", "strokeColor": color, "backgroundColor": "transparent",
              "containerId": pid, "lineHeight": 1.25, "seed": sid(), "versionNonce": sid(),
              "boundElements": None, **BASE})

def label(text, x, y, w, color, fs=13, align="left"):
    E.append({"type": "text", "id": "L" + str(sid()), "x": x, "y": y, "width": w, "height": fs * 2,
              "text": text, "originalText": text, "fontSize": fs, "fontFamily": 3, "textAlign": align,
              "verticalAlign": "top", "strokeColor": color, "backgroundColor": "transparent",
              "containerId": None, "lineHeight": 1.3, "seed": sid(), "versionNonce": sid(),
              "boundElements": None, **BASE})

def arrow(id, x, y, pts, color, dashed=False, start=None, end=None):
    a = {"type": "arrow", "id": id, "x": x, "y": y, "width": abs(pts[-1][0]), "height": abs(pts[-1][1]),
         "strokeColor": color, "backgroundColor": "transparent", "points": pts,
         "startArrowhead": None, "endArrowhead": "arrow", "roundness": {"type": 2},
         "seed": sid(), "versionNonce": sid(), "boundElements": None,
         "strokeStyle": "dashed" if dashed else "solid", **{k: v for k, v in BASE.items() if k != "strokeStyle"}}
    if start: a["startBinding"] = {"elementId": start, "focus": 0, "gap": 4}
    if end: a["endBinding"] = {"elementId": end, "focus": 0, "gap": 4}
    E.append(a)

# palette (dark bg)
START_F, START_S, START_T = "#fed7aa", "#c2410c", "#7c2d12"
PROC_F, PROC_S, PROC_T = "#3b82f6", "#1e3a5f", "#ffffff"
GATE_F, GATE_S, GATE_T = "#fef3c7", "#b45309", "#713f12"
AI_F, AI_S, AI_T = "#ddd6fe", "#6d28d9", "#4c1d95"
MEM_F, MEM_S, MEM_T = "#93c5fd", "#1e3a5f", "#12325c"
OK_F, OK_S, OK_T = "#a7f3d0", "#047857", "#064e3b"
TITLE, SUB, NOTE, ARR = "#e6edf3", "#58a6ff", "#8b949e", "#58a6ff"

cx = 470            # column center
W = 300
def cxL(w=W): return cx - w / 2

# Title
label("Autonomous Research Agent  —  High-Level Design", 150, 24, 760, TITLE, 26)
label("hand it a benchmark in plain language → it runs the whole loop → reports an HONEST, verified result",
      150, 60, 780, NOTE, 13)

# 1 user task (ellipse-ish -> rounded rect start)
rect("n1", cxL(), 100, W, 56, START_F, START_S); btext("n1", "User task (plain language + links)", cxL(), 100, W, 56, START_T)
# 2 warm start
rect("n2", cxL(), 200, W, 56, PROC_F, PROC_S); btext("n2", "Warm start — CoALA memory preamble", cxL(), 200, W, 56, PROC_T)
# 3 feasibility gate (diamond)
diamond("n3", cx - 190, 300, 380, 96, GATE_F, GATE_S); btext("n3", "Feasibility gate  +  Legitimacy linter", cx - 190, 300, 380, 96, GATE_T, 14)
# honest-negative branch (right)
rect("neg", 740, 316, 250, 70, OK_F, OK_S); btext("neg", "model-quality wall\n→ certify honest negative", 740, 316, 250, 70, OK_T, 13)
# 4 harness loop (big)
rect("n4", cx - 250, 440, 500, 150, PROC_F, PROC_S)
btext_top = None
label("Harness loop  (model proposes tool calls)", cx - 250 + 20, 452, 460, "#ffffff", 15)
# tool sub-boxes inside (3 evenly spaced, 2-line labels so nothing overflows)
rect("t1", cx - 238, 502, 150, 72, "#93c5fd", PROC_S); btext("t1", "web_search /\nfetch_url", cx - 238, 502, 150, 72, "#0b2447", 13)
rect("t2", cx - 78, 502, 156, 72, "#93c5fd", PROC_S); btext("t2", "detached GPU jobs\n(Modal, resilient)", cx - 78, 502, 156, 72, "#0b2447", 12)
rect("t3", cx + 88, 502, 150, 72, "#93c5fd", PROC_S); btext("t3", "evolutionary search\n(OpenEvolve)", cx + 88, 502, 150, 72, "#0b2447", 12)
# 5 finish
rect("n5", cxL(340), 640, 340, 56, PROC_F, PROC_S); btext("n5", "finish — result + baseline + caveats", cxL(340), 640, 340, 56, PROC_T, 14)
# 6 referee (diamond, AI)
diamond("n6", cx - 200, 730, 400, 100, AI_F, AI_S); btext("n6", "Independent Referee (maker ≠ checker, other model)", cx - 200, 730, 400, 100, AI_T, 13)
# 7 reflect
rect("n7", cxL(320), 880, 320, 56, PROC_F, PROC_S); btext("n7", "Reflect — record run", cxL(320), 880, 320, 56, PROC_T, 14)

# CoALA memory side box (right)
rect("mem", 780, 170, 240, 120, MEM_F, MEM_S)
label("CoALA 3-layer memory", 792, 182, 220, MEM_T, 14)
label("episodic  ·  semantic  ·  skills", 792, 210, 220, "#0b2447", 12)
label("(JSONL, persists across runs)", 792, 232, 220, "#12325c", 11)

# main flow arrows
arrow("a12", 0, 0, [[cx, 156], [cx, 200]], ARR, start="n1", end="n2")
arrow("a23", 0, 0, [[cx, 256], [cx, 300]], ARR, start="n2", end="n3")
arrow("a3neg", 0, 0, [[cx + 190, 348], [760, 350]], "#047857", start="n3", end="neg")
arrow("a34", 0, 0, [[cx, 396], [cx, 440]], ARR, start="n3", end="n4")
arrow("a45", 0, 0, [[cx, 590], [cx, 640]], ARR, start="n4", end="n5")
arrow("a56", 0, 0, [[cx, 696], [cx, 730]], ARR, start="n5", end="n6")
arrow("a67", 0, 0, [[cx, 830], [cx, 880]], ARR, start="n6", end="n7")
# referee veto -> back to loop (curved left)
arrow("aveto", 0, 0, [[cx - 200, 780], [cx - 360, 780], [cx - 360, 515], [cx - 250, 515]], "#dc2626", dashed=True, start="n6", end="n4")
label("veto → fix", cx - 358, 760, 110, "#f87171", 13)
label("approve", cx + 30, 838, 80, "#34d399", 12)
# reflect -> memory (feedback loop, curved right up)
arrow("aloop", 0, 0, [[cx + 160, 908], [cx + 430, 908], [900, 290]], "#93c5fd", dashed=True, start="n7", end="mem")
# memory -> warm start (recall)
arrow("amem", 0, 0, [[900, 170], [900, 228], [cx + 150, 228]], "#93c5fd", dashed=True, start="mem", end="n2")

# small implementation annotations (placed to the SIDES, clear of the flow arrows)
label("weighted-mean ceiling ·\nprovenance: first_party /\npublished / proxy", 40, 322, 210, NOTE, 12, "left")
label("grouped Spearman ·\nrank-average consensus ·\nconvex-hull / F1 scoring", 40, 630, 230, NOTE, 12, "left")
label("held-out validation\n(no leakage); margin >\nbaseline-repro error", 760, 748, 250, NOTE, 12, "left")
label("guards: loop-guard\n(repeat-block) · budget/\nspend · retry-backoff", cx + 270, 452, 200, NOTE, 12, "left")
label("the learning loop — every run updates memory ↑", 655, 900, 380, "#93c5fd", 12, "left")

doc = {"type": "excalidraw", "version": 2, "source": "https://excalidraw.com", "elements": E,
       "appState": {"viewBackgroundColor": "#0d1117", "gridSize": None}, "files": {}}
open("/Users/tautikagrahari/Developers/personal/autonomous-research-agent/docs/hld.excalidraw", "w").write(json.dumps(doc, indent=1))
print("wrote hld.excalidraw with", len(E), "elements")
