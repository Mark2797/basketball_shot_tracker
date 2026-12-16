import json
import math
import statistics as st
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .artifacts import outcome_document, relative_path, source_provenance, write_new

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
DEV_THRESHOLDS = (0.13855, 1.4605)
LEGACY_METHOD = "make_miss.py 2-of-3 vote (through the hoop, hoop-box change, net motion; thresholds tuned on dev only)"


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def hoop_box(frames):
    boxes = [f["hoop"]["bbox"] for f in frames if (f.get("hoop") or {}).get("bbox")]
    if not boxes:
        return None
    hoop = [st.median(b[i] for b in boxes) for i in range(4)]
    return hoop if all(map(math.isfinite, hoop)) and hoop[2] > hoop[0] and hoop[3] > hoop[1] else None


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


def hoop_change(frames, track, t0, *, require_full_window=False):
    raw = [(f["source_timestamp"], f["hoop"]["raw_bbox"]) for f in frames
           if (f.get("hoop") or {}).get("raw_bbox") and f["hoop"].get("status") not in ("fallback", "missing")]
    base = [b for t, b in raw if t < t0]
    if not base and not require_full_window:
        base = [b for _, b in raw[:10]]
    near = [o for o in track if o["v"] >= -0.1 and abs(o["u"]) < 1.0]
    if not base or not near:
        return None
    a0 = st.median(area(b) for b in base)
    tc = near[0]["t"]
    if a0 <= 0:
        return None
    if require_full_window and (frames[-1]["source_timestamp"] < tc + AREA_WINDOW or
                                not any(tc < t <= tc + AREA_WINDOW for t, _ in raw)):
        return None
    return max((abs(area(b) - a0) / a0 for t, b in raw if tc - 0.05 <= t <= tc + AREA_WINDOW),
               default=None)


def net_motion(clip, frames, hoop, balls, t_from, *, require_full_window=False):
    x1, x2 = max(0, int(hoop[0])), int(hoop[2])
    y1, y2 = max(0, int(hoop[1] + NET_TOP * (hoop[3] - hoop[1]))), int(hoop[3])
    if x2 <= x1 or y2 <= y1 or not Path(clip).is_file():
        return None
    times = {f["clip_frame_id"]: f["source_timestamp"] for f in frames}
    cap = cv2.VideoCapture(str(clip))
    prev, values, cid = None, [], 0
    try:
        while cid in times:
            ok, img = cap.read()
            if not ok:
                break
            crop = img[y1:y2, x1:x2]
            if not crop.size:
                return None
            gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
            if prev is not None and gray.shape == prev.shape:
                diff = np.abs(gray - prev)
                mask = np.ones_like(diff, dtype=bool)
                b = balls.get(cid) or balls.get(cid - 1)
                if b:
                    mask[max(0, int(b[1]) - 6 - y1):max(0, int(b[3]) + 6 - y1),
                         max(0, int(b[0]) - 6 - x1):max(0, int(b[2]) + 6 - x1)] = False
                if mask.mean() > 0.3:
                    values.append((times[cid], float(diff[mask].mean())))
            prev, cid = gray, cid + 1
    finally:
        cap.release()
    values = [(t, v) for t, v in values if t is not None]
    early = [v for t, v in values if t < t_from - 0.5]
    window = [v for t, v in values if t_from <= t <= t_from + NET_WINDOW]
    if require_full_window and (not early or not window or times.get(cid - 1, -math.inf) < t_from + NET_WINDOW):
        return None
    if not early:
        early = [v for _, v in values]
    noise = st.median(early) if early else 0.0
    peak = max(window, default=0.0)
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


def measure_shot(shot, frames, raw, clip, *, require_full_window=False):
    signals = {"through_hoop": None, "hoop_change": None, "net_score": None}
    if not frames:
        return signals
    release = (shot.get("release") or {}).get("source_timestamp")
    if require_full_window and (release is None or not math.isfinite(release) or
                                not frames[0]["source_timestamp"] <= release <= frames[-1]["source_timestamp"]):
        return signals
    t0 = frames[0]["source_timestamp"] if release is None else release
    hoop = hoop_box(frames)
    if hoop is None:
        return signals
    track = track_ball(frames, raw, hoop, t0)
    entry = rim_entry(track)
    near = [o for o in track if -1.5 < o["v"] < 1.5 and abs(o["u"]) < 1.5]
    t_rim = entry["t"] if entry else (near[0]["t"] if near else None)
    crossed = through_hoop(track, hoop)
    if crossed or not require_full_window:
        signals["through_hoop"] = crossed
    elif t_rim is not None and track[0]["t"] < t_rim and frames[-1]["source_timestamp"] >= t_rim + THROUGH_WINDOW:
        # A visible ball exiting the rim region supports a negative vote.
        # A track that disappears at the rim leaves crossing unobserved.
        if any(t_rim < o["t"] <= t_rim + THROUGH_WINDOW and
               (o["v"] >= 1.0 or (o["v"] >= 0 and abs(o["u"]) >= SPAN_OUT)) for o in track):
            signals["through_hoop"] = False
    change = hoop_change(frames, track, t0, require_full_window=require_full_window)
    if change is not None:
        signals["hoop_change"] = round(change, 4)
    if t_rim is not None:
        balls = {o["cid"]: o["bbox"] for o in track}
        motion = net_motion(clip, frames, hoop, balls, t_rim, require_full_window=require_full_window)
        if motion is not None:
            signals["net_score"] = round(motion, 3)
    return signals


def handoff_asset(handoff, value):
    path = (handoff / value).resolve()
    if not path.is_relative_to(handoff):
        raise ValueError(f"Stage 1 asset is outside the handoff: {value}")
    return path


def prediction_raw(path, manifest):
    if path is None:
        return {}
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("metadata") != manifest["metadata"]:
        raise ValueError("Raw detection metadata does not match the Stage 1 manifest")
    run_path = path.with_name("run.json")
    if path.name == "raw_detections.json" and run_path.is_file():
        run = json.loads(run_path.read_text(encoding="utf-8"))
        if run.get("source_sha256") != manifest.get("source_sha256"):
            raise ValueError("Raw detection run does not match the Stage 1 source video hash")
    by_frame = {record["frame_id"]: record for record in document["frames"]}
    if len(by_frame) != len(document["frames"]):
        raise ValueError("Raw detections have duplicate frame IDs")
    return by_frame


def measure_session(handoff, manifest, raw, *, require_full_window=True):
    rows = []
    for shot in manifest["shots"]:
        path = handoff_asset(handoff, shot["frames_path"])
        frames = []
        if path.is_file():
            sidecar = json.loads(path.read_text(encoding="utf-8"))
            if sidecar.get("shot_id") != shot["shot_id"]:
                raise ValueError(f"Stage 1 shot ID does not match {path}")
            frames = sidecar["frames"]
        for frame in frames:
            candidate_frame = raw.get(frame["source_frame_id"])
            if candidate_frame is not None and not math.isclose(
                    candidate_frame["timestamp"], frame["source_timestamp"], rel_tol=0, abs_tol=2e-6):
                raise ValueError(f"Raw detection timestamp does not match Stage 1 at frame {frame['source_frame_id']}")
        clip = handoff_asset(handoff, shot["clip_path"])
        rows.append(measure_shot(shot, frames, raw, clip, require_full_window=require_full_window))
    return rows


def predict_handoff(handoff, path, raw_path, *, session):
    handoff = Path(handoff).resolve()
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Choose a new --outcomes path: {path}")
    manifest = json.loads((handoff / "stage1_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "1.0":
        raise ValueError("Expected Stage 1 manifest schema 1.0")
    provenance = source_provenance(handoff, manifest, path.parent)
    document = outcome_document(path, handoff, manifest, session, provenance["source_manifest_sha256"])
    raw_path = Path(raw_path) if raw_path is not None else None
    rows = measure_session(handoff, manifest, prediction_raw(raw_path, manifest), require_full_window=False)
    rows = [legacy_signals(row) for row in rows]
    net_reference = normalize_legacy_net(rows)
    if source_provenance(handoff, manifest, path.parent) != provenance:
        raise ValueError("Stage 1 manifest changed while prediction was running")
    document["prediction"] = {"method": LEGACY_METHOD,
                              "thresholds": dict(zip(("hoop_change", "net_motion"), DEV_THRESHOLDS)),
                              "session_net_reference": net_reference,
                              "raw_detections_path": relative_path(raw_path, path.parent) if raw_path else None}
    for shot, row in zip(document["shots"], rows):
        shot["outcome"] = legacy_outcome(row, DEV_THRESHOLDS)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".outcome-", dir=path.parent) as temp:
        pending = Path(temp) / path.name
        write_new(pending, document)
        path.hardlink_to(pending)
    return document


def legacy_signals(signals):
    return {"through_hoop": bool(signals["through_hoop"]), "hoop_change": signals["hoop_change"] or 0.0,
            "net_score": signals["net_score"] or 0.0}


def normalize_legacy_net(rows):
    scores = [row["net_score"] for row in rows if row["net_score"]]
    reference = otsu(scores) if scores else 1.0
    for row in rows:
        row["net_norm"] = round(row["net_score"] / reference, 4)
    return reference


def checks(r, k):
    return r["through_hoop"], r["hoop_change"] >= k[0], r["net_norm"] >= k[1]


def predict(r, k):
    return "Make" if sum(checks(r, k)) >= 2 else "Miss"


def evidence(r, k):
    through, hoop, net = checks(r, k)
    yes = lambda x: "yes" if x else "no"
    return [f"through the hoop (above -> below within the hoop's width): {yes(through)}",
            f"hoop box changed after rim contact: {yes(hoop)} (change {r['hoop_change']:.2f}, threshold {k[0]:.3f})",
            f"net motion: {yes(net)} (session-normalized {r['net_norm']:.2f}, threshold {k[1]:.2f})",
            f"{sum((through, hoop, net))} of 3 checks say make"]


def legacy_outcome(row, thresholds):
    votes = sum(checks(row, thresholds))
    return {"label": predict(row, thresholds).lower(), "method": LEGACY_METHOD,
            "confidence": f"{max(votes, 3 - votes)}/3 checks agree", "evidence": evidence(row, thresholds)}
