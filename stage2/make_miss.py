import argparse
import csv
import json
import random
import statistics as st
from pathlib import Path

import cv2
import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parents[1]
DEV = ["session_01", "session_01-2", "session_02", "session_02-2"]
HELDOUT = ["session_03", "session_03-2"]
OUT = ROOT / "stage2" / "results" / "make_miss" / "vote"

LINEUP = 0.5
ABOVE = -0.1
LOW_IN_NET = 0.6
SPAN_OUT = 0.6
EXIT_WINDOW = 0.7
NET_WINDOW = 0.8
NET_TOP = 0.3
BALL_SIZE_TOL = 0.45
WIDTH_MARGIN = 0.4
THROUGH_WINDOW = 1.0
AREA_WINDOW = 1.0
MIN_CONF = 0.4
WIN_X, WIN_UP, WIN_DOWN = 5.0, 7.0, 5.0
MAX_JUMP = 2.5


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def seconds(t):
    return t.hour * 3600 + t.minute * 60 + t.second if hasattr(t, "hour") else float(t)


def load_labels(session):
    path = ROOT / "data" / "annotations" / f"{session}.mp4_log.xlsx"
    if not path.exists():
        return []
    rows = list(openpyxl.load_workbook(path, data_only=True).active.iter_rows(values_only=True))[1:]
    return [{"start": seconds(r[0]), "end": seconds(r[1]), "label": str(r[2]).strip().capitalize()}
            for r in rows if r[0] is not None and r[2] is not None]


def match_shots(shots, labels):
    def overlap(shot, lab):
        return min(shot["last_source_timestamp"], lab["end"] + 1) - max(shot["first_source_timestamp"], lab["start"])
    pairs = sorted(((overlap(s, l), i, j) for i, s in enumerate(shots) for j, l in enumerate(labels)), reverse=True)
    matches, used = {}, set()
    for ov, i, j in pairs:
        if ov <= 0:
            break
        if i not in matches and j not in used:
            matches[i] = j
            used.add(j)
    return matches


def hoop_box(frames):
    boxes = [f["hoop"]["bbox"] for f in frames if (f.get("hoop") or {}).get("bbox")]
    return [st.median(b[i] for b in boxes) for i in range(4)] if boxes else None


def raw_detections(session):
    path = ROOT / "outputs" / session / "stage1_intermediate" / "raw_detections.json"
    if not path.exists():
        return {}
    return {f["frame_id"]: f for f in json.loads(path.read_text())["frames"]}


def track_ball(frames, raw, hoop, t0):
    hw, hh = hoop[2] - hoop[0], hoop[3] - hoop[1]
    hcx = (hoop[0] + hoop[2]) / 2
    sizes = [area(f["ball"]["bbox"]) for f in frames if (f.get("ball") or {}).get("bbox")]
    med = st.median(sizes) if sizes else None

    def relative(box):
        cx, cy = center(box)
        return (cx - hcx) / hw, (cy - hoop[1]) / hh

    def in_window(u, v):
        return abs(u) <= WIN_X and -WIN_UP <= v <= WIN_DOWN

    def size_ok(box, tol):
        return not med or abs(area(box) - med) / med <= tol

    track, prev, prev_i = [], None, -99
    for i, f in enumerate(frames):
        if f["source_timestamp"] < t0:
            continue
        cands = []
        r = raw.get(f["source_frame_id"], {})
        for key in ("primary_balls", "fallback_balls", "roi_balls"):
            for b in r.get(key) or []:
                if b.get("confidence", 0) >= MIN_CONF and size_ok(b["bbox"], BALL_SIZE_TOL + 0.15):
                    u, v = relative(b["bbox"])
                    if in_window(u, v):
                        cands.append((u, v, b["confidence"], b["bbox"]))
        own = (f.get("ball") or {}).get("bbox")
        if not cands and own and size_ok(own, BALL_SIZE_TOL):
            u, v = relative(own)
            if in_window(u, v):
                cands.append((u, v, 0.5, own))
        if not cands:
            continue
        if prev is not None and i - prev_i <= 6:
            near = [c for c in cands if ((c[0] - prev[0]) ** 2 + (c[1] - prev[1]) ** 2) ** 0.5 <= MAX_JUMP * (i - prev_i)]
            if not near:
                continue
            pick = min(near, key=lambda c: (c[0] - prev[0]) ** 2 + (c[1] - prev[1]) ** 2)
        else:
            pick = max(cands, key=lambda c: c[2])
        prev, prev_i = pick, i
        track.append({"cid": f["clip_frame_id"], "t": f["source_timestamp"], "u": pick[0], "v": pick[1], "bbox": pick[3]})
    return track


def rim_entry(track):
    found, last = None, None
    for i, e in enumerate(track):
        if not (e["v"] < ABOVE and abs(e["u"]) < LINEUP):
            continue
        last = e
        for o in track[i + 1:]:
            if o["t"] > e["t"] + EXIT_WINDOW:
                break
            if o["v"] < ABOVE:
                if abs(o["u"]) < LINEUP:
                    continue
                break
            if abs(o["u"]) >= SPAN_OUT:
                break
            if o["v"] > LOW_IN_NET:
                found = e
                break
    return found or last


def through_hoop(track, hoop):
    def within(o):
        w = o["bbox"][2] - o["bbox"][0]
        return o["bbox"][0] >= hoop[0] - WIDTH_MARGIN * w and o["bbox"][2] <= hoop[2] + WIDTH_MARGIN * w
    for i, e in enumerate(track):
        if not (e["v"] < 0 and within(e)):
            continue
        for o in track[i + 1:]:
            if o["t"] > e["t"] + THROUGH_WINDOW or not within(o):
                break
            if o["v"] > 1.0:
                return True
    return False


def hoop_change(frames, track, t0):
    raw = [(f["source_timestamp"], f["hoop"]["raw_bbox"]) for f in frames
           if (f.get("hoop") or {}).get("raw_bbox") and f["hoop"].get("status") not in ("fallback", "missing")]
    base = [b for t, b in raw if t < t0] or [b for _, b in raw[:10]]
    near = [o for o in track if o["v"] >= -0.1 and abs(o["u"]) < 1.0]
    if not base or not near:
        return 0.0
    a0 = st.median(area(b) for b in base)
    tc = near[0]["t"]
    return max((abs(area(b) - a0) / a0 for t, b in raw if tc - 0.05 <= t <= tc + AREA_WINDOW), default=0.0)


def net_motion(clip, frames, hoop, balls, t_from):
    x1, x2 = int(hoop[0]), int(hoop[2])
    y1, y2 = int(hoop[1] + NET_TOP * (hoop[3] - hoop[1])), int(hoop[3])
    times = {f["clip_frame_id"]: f["source_timestamp"] for f in frames}
    cap = cv2.VideoCapture(str(clip))
    prev, values, cid = None, [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        gray = cv2.GaussianBlur(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
        if prev is not None and gray.shape == prev.shape:
            diff = np.abs(gray - prev)
            mask = np.ones_like(diff, dtype=bool)
            b = balls.get(cid) or balls.get(cid - 1)
            if b:
                mask[max(0, int(b[1]) - 6 - y1):max(0, int(b[3]) + 6 - y1),
                     max(0, int(b[0]) - 6 - x1):max(0, int(b[2]) + 6 - x1)] = False
            if mask.mean() > 0.3:
                values.append((times.get(cid), float(diff[mask].mean())))
        prev, cid = gray, cid + 1
    cap.release()
    values = [(t, v) for t, v in values if t is not None]
    early = [v for t, v in values if t < t_from - 0.5] or [v for _, v in values]
    noise = st.median(early) if early else 0.0
    peak = max((v for t, v in values if t_from <= t <= t_from + NET_WINDOW), default=0.0)
    return peak / (noise + 0.25)


def otsu(values):
    v = sorted(values)
    if len(v) < 2:
        return v[0] if v else 1.0
    best, split = -1.0, v[0]
    for i in range(1, len(v)):
        a, b = v[:i], v[i:]
        separation = len(a) * len(b) * (st.mean(a) - st.mean(b)) ** 2
        if separation > best:
            best, split = separation, (v[i - 1] + v[i]) / 2
    return split


def collect(sessions):
    rows = []
    for session in sessions:
        root = ROOT / "outputs" / session / "stage1_output"
        manifest = json.loads((root / "stage1_manifest.json").read_text())
        labels = load_labels(session)
        matches = match_shots(manifest["shots"], labels)
        raw = raw_detections(session)
        for i, shot in enumerate(manifest["shots"]):
            frames = json.loads((root / shot["frames_path"]).read_text())["frames"]
            t0 = shot["release"]["source_timestamp"] if shot.get("release") else frames[0]["source_timestamp"]
            row = {"session": session, "split": "dev" if session in DEV else "heldout", "shot_id": shot["shot_id"],
                   "truth": labels[matches[i]]["label"] if i in matches else ("Unmatched" if labels else "Unknown"),
                   "through_hoop": False, "hoop_change": 0.0, "net_score": 0.0}
            hoop = hoop_box(frames)
            if hoop:
                track = track_ball(frames, raw, hoop, t0)
                entry = rim_entry(track)
                near = [o for o in track if -1.5 < o["v"] < 1.5 and abs(o["u"]) < 1.5]
                t_rim = entry["t"] if entry else (near[0]["t"] if near else None)
                row["through_hoop"] = through_hoop(track, hoop)
                row["hoop_change"] = round(hoop_change(frames, track, t0), 4)
                if t_rim is not None:
                    balls = {o["cid"]: o["bbox"] for o in track}
                    row["net_score"] = round(net_motion(root / shot["clip_path"], frames, hoop, balls, t_rim), 3)
            rows.append(row)
    for session in sessions:
        in_session = [r for r in rows if r["session"] == session]
        scores = [r["net_score"] for r in in_session if r["net_score"]]
        ref = otsu(scores) if scores else 1.0
        for r in in_session:
            r["net_norm"] = round(r["net_score"] / ref, 4)
    return rows


def checks(r, k):
    return r["through_hoop"], r["hoop_change"] >= k[0], r["net_norm"] >= k[1]


def predict(r, k):
    return "Make" if sum(checks(r, k)) >= 2 else "Miss"


def score(rows, k):
    rows = [r for r in rows if r["truth"] in ("Make", "Miss")]
    if not rows:
        return None
    return {"n": len(rows),
            "accuracy": round(sum(predict(r, k) == r["truth"] for r in rows) / len(rows), 4),
            "miss_called_make": sum(r["truth"] == "Miss" and predict(r, k) == "Make" for r in rows),
            "make_called_miss": sum(r["truth"] == "Make" and predict(r, k) == "Miss" for r in rows)}


def midpoints(values):
    v = sorted(set(values))
    return [(a + b) / 2 for a, b in zip(v, v[1:])] or v or [0.0]


def tune(rows):
    rows = [r for r in rows if r["truth"] in ("Make", "Miss")]
    hoop_options = midpoints([r["hoop_change"] for r in rows])[::2]
    net_options = sorted({r["net_norm"] for r in rows})[::2] or [1.0]
    return max(((h, n) for h in hoop_options for n in net_options),
               key=lambda k: (score(rows, k)["accuracy"], -abs(k[0] - 0.08), -abs(k[1] - 1.3)))


def evidence(r, k):
    through, hoop, net = checks(r, k)
    yes = lambda x: "yes" if x else "no"
    return [f"through the hoop (above -> below within the hoop's width): {yes(through)}",
            f"hoop box changed after rim contact: {yes(hoop)} (change {r['hoop_change']:.2f}, threshold {k[0]:.3f})",
            f"net motion: {yes(net)} (session-normalized {r['net_norm']:.2f}, threshold {k[1]:.2f})",
            f"{sum((through, hoop, net))} of 3 checks say make"]


def write_outcomes(rows, k):
    method = "make_miss.py 2-of-3 vote (through the hoop, hoop-box change, net motion; thresholds tuned on dev only)"
    for session in sorted({r["session"] for r in rows}):
        path = ROOT / "stage2" / "stage_2_outputs" / session / "shot_outcomes.json"
        if not path.exists():
            print(f"  skipped {session}: no shot_outcomes.json")
            continue
        doc = json.loads(path.read_text())
        by_id = {r["shot_id"]: r for r in rows if r["session"] == session}
        for shot in doc["shots"]:
            r = by_id.get(shot["shot_id"])
            if r:
                votes = sum(checks(r, k))
                shot["outcome"] = {"label": predict(r, k).lower(), "method": method,
                                   "confidence": f"{max(votes, 3 - votes)}/3 checks agree", "evidence": evidence(r, k)}
        path.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"  wrote {path.relative_to(ROOT)}")


def line(name, s):
    if not s:
        return f"{name:14s}  (no labels)"
    return (f"{name:14s}  {s['accuracy']:6.1%}  ({s['n']} shots)"
            f"  miss->make {s['miss_called_make']}  make->miss {s['make_called_miss']}")


def show_k(k):
    return f"hoop {k[0]:.3f}, net {k[1]:.2f}"


def main():
    parser = argparse.ArgumentParser(description="Make/miss classifier: 2-of-3 vote (through the hoop, hoop-box change, net motion).")
    parser.add_argument("--dev-only", action="store_true", help="only process and score the development sessions")
    parser.add_argument("--loso", action="store_true", help="leave-one-session-out evaluation")
    parser.add_argument("--splits", type=int, metavar="N", help="mean accuracy over N random session-level splits (tune on 4, test on 2)")
    parser.add_argument("--write-outcomes", action="store_true", help="fill stage2/stage_2_outputs/<session>/shot_outcomes.json")
    args = parser.parse_args()

    sessions = DEV if args.dev_only else DEV + HELDOUT
    print(f"Running the 2-of-3 vote on {len(sessions)} sessions...")
    rows = collect(sessions)

    if args.loso:
        print("\nLeave-one-session-out (thresholds tuned on the other sessions each time)\n")
        correct = total = 0
        for s in sessions:
            k = tune([r for r in rows if r["session"] != s])
            result = score([r for r in rows if r["session"] == s], k)
            if result:
                correct += round(result["accuracy"] * result["n"])
                total += result["n"]
                print(line(s, result) + f"  thresholds {show_k(k)}")
        if total:
            print(f"\nLOSO overall   {correct / total:6.1%}  ({total} shots)")
        return

    if args.splits:
        accuracies = []
        for seed in range(args.splits):
            test = set(random.Random(seed).sample(sessions, 2))
            k = tune([r for r in rows if r["session"] not in test])
            accuracies.append(score([r for r in rows if r["session"] in test], k)["accuracy"])
            print(f"split {seed + 1:2d}: test {sorted(test)}  accuracy {accuracies[-1]:.1%}")
        print(f"\nMean over {args.splits} session-level splits: {st.mean(accuracies):.1%}  (std {st.pstdev(accuracies):.1%})")
        return

    dev = [r for r in rows if r["split"] == "dev"]
    k = tune(dev)
    for r in rows:
        r["pred"] = predict(r, k)
    summary = {"method": "vote", "threshold": list(k), "threshold_source": "tuned on dev", "dev": score(dev, k),
               "per_session": {s: score([r for r in rows if r["session"] == s], k) for s in sessions}}
    if not args.dev_only:
        summary["heldout"] = score([r for r in rows if r["split"] == "heldout"], k)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "per_shot.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nThresholds: {show_k(k)} (tuned on dev)\n")
    for s in sessions:
        print(line(s, summary["per_session"][s]))
    print()
    print(line("DEV", summary["dev"]))
    if not args.dev_only:
        print(line("HELD-OUT", summary["heldout"]))
    print(f"\nSaved per_shot.csv and summary.json to {OUT.relative_to(ROOT)}/")

    if args.write_outcomes:
        if args.dev_only:
            print("--write-outcomes needs all sessions; nothing written.")
        else:
            write_outcomes(rows, k)


if __name__ == "__main__":
    main()
