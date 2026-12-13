"""Propose, review and fit the custom court's painted floor markings."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .artifacts import relative_path, write_new
from .court_model import export_projection, load_reusable_h, read_pairs
from .custom_court import MODEL, SIZE
from .geometry import estimate, load_handoff
from .line_geometry import (SEGMENTS, line_errors, offsets_to_polyline, projected_segments,
                            refine_homography, suggest_samples)

SCHEMA = "1.0"
DEFAULT_MAX_PX = 15.0
FIT_COLOR = (65, 190, 65)
CHECK_COLOR = (255, 170, 20)
MODEL_COLOR = (40, 210, 250)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def reference_hash(handoff, manifest):
    path = Path(handoff) / manifest["reference_frame"]["path"]
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save {path}")


def output_path(destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def prepare(handoff, destination, *, annotation=None, reuse_from=None):
    manifest, reference = load_handoff(handoff)
    session = Path(handoff).parent.name
    size = reference.shape[1::-1]
    if (annotation is None) == (reuse_from is None):
        raise ValueError("Choose one seed: --annotation or --reuse-from")
    if annotation is not None:
        if read_json(annotation).get("model") != MODEL:
            raise ValueError("The seed annotation must use the custom court")
        fit, check, _ = read_pairs(annotation, manifest, session)
        seed, _, _ = estimate(fit, check, None)
        source = str(annotation)
        seed_points = [target for _, target in fit]
    else:
        seed, seed_annotation, _ = load_reusable_h(reuse_from, session, size)
        if seed_annotation["model"] != MODEL or seed_annotation["session"] == session:
            raise ValueError("Reuse requires the custom court seed from a different session")
        source = str(reuse_from)
        seed_points = []
    proposals = suggest_samples(reference, seed)
    review = {
        "schema_version": SCHEMA, "session": session, "model": MODEL,
        "source_image_size": list(size), "reference_sha256": reference_hash(handoff, manifest),
        "review_status": "pending", "seed_source": source,
        "seed_source_to_court_homography": seed.tolist(), "seed_fit_template_points": seed_points,
        "proposals": proposals, "observations": {},
    }
    destination = output_path(destination)
    with TemporaryDirectory(prefix=".court-lines-", dir=destination.parent) as temp:
        pending = Path(temp) / destination.name
        write_new(pending / "line_review.json", review)
        save_image(pending / "line_candidates.png", evidence_image(
            reference, seed, {name: {"role": "fit", "image": points}
                              for name, points in proposals.items()}, "PROPOSALS - REVIEW BEFORE FITTING"))
        pending.rename(destination)
    print(f"{session}: {len(proposals)} proposed markings. Review {destination / 'line_review.json'}")
    return review


def load_review(handoff, manifest, reference, path):
    data = read_json(path)
    if (data.get("schema_version") != SCHEMA or data.get("model") != MODEL
            or data.get("session") != Path(handoff).parent.name
            or data.get("source_image_size") != list(reference.shape[1::-1])
            or data.get("reference_sha256") != reference_hash(handoff, manifest)):
        raise ValueError("The review must match the session, reference image and custom template")
    seed = np.asarray(data.get("seed_source_to_court_homography"), dtype=float)
    if (seed.shape != (3, 3) or not np.isfinite(seed).all()
            or np.linalg.matrix_rank(seed) != 3):
        raise ValueError("Invalid seed homography")
    return data, seed


def validate_observations(data, image_size):
    if data.get("review_status") != "confirmed":
        raise ValueError("Review and confirm floor markings before fitting")
    observations = data.get("observations")
    if not isinstance(observations, dict):
        raise ValueError("Expected observations keyed by whole marking name")
    seed_points = np.asarray(data.get("seed_fit_template_points", []), dtype=float).reshape(-1, 2)
    if not np.isfinite(seed_points).all():
        raise ValueError("Invalid seed landmark coordinates")
    checked, fitted = {}, {}
    for name, observation in observations.items():
        if name not in SEGMENTS or not isinstance(observation, dict):
            raise ValueError(f"Unknown court marking {name!r}")
        role = observation.get("role")
        points = np.asarray(observation.get("image"), dtype=float)
        if (role not in ("fit", "check") or points.ndim != 2 or points.shape[1] != 2
                or not 3 <= len(points) <= 200 or not np.isfinite(points).all()
                or np.any(points < 0) or np.any(points >= image_size)
                or len(np.unique(points, axis=0)) != len(points)
                or np.linalg.norm(np.ptp(points, axis=0)) < (max(image_size) * 0.02)):
            raise ValueError(f"{name}: use 3–200 distinct samples spread along the visible marking")
        if role == "check":
            if len(seed_points) and np.any(np.linalg.norm(
                    offsets_to_polyline(seed_points, SEGMENTS[name]), axis=1) <= 2):
                raise ValueError(f"{name}: a seed landmark uses this marking; choose a different check")
            checked[name] = observation
        else:
            fitted[name] = observation
    if not checked:
        raise ValueError("Reserve at least one complete marking for the independent check")
    if fitted:
        points = np.vstack([observation["image"] for observation in fitted.values()])
        for name, observation in checked.items():
            checks = np.asarray(observation["image"])
            if np.any(np.linalg.norm(checks[:, None] - points, axis=2) < 3):
                raise ValueError(f"{name}: a check sample overlaps a fit sample; sample away from crossings")
    return fitted, checked


def evidence_image(reference, homography, observations, title):
    canvas = reference.copy()
    curves = {} if homography is None else projected_segments(homography, SEGMENTS)
    for points in curves.values():
        xy = np.rint(np.clip(points, -2**27, 2**27)).astype(np.int32)
        cv2.polylines(canvas, [xy], False, MODEL_COLOR, 2, cv2.LINE_AA)
    for name, observation in observations.items():
        color = CHECK_COLOR if observation["role"] == "check" else FIT_COLOR
        points = np.rint(observation["image"]).astype(int)
        for x, y in points:
            cv2.circle(canvas, (x, y), 5, color, -1, cv2.LINE_AA)
        x, y = points[len(points) // 2]
        cv2.putText(canvas, name, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
    cv2.rectangle(canvas, (0, 0), (min(canvas.shape[1], 1050), 38), (30, 30, 30), -1)
    cv2.putText(canvas, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .63, (245, 245, 245), 1)
    return canvas


def fit_review(handoff, review_path, destination, max_error=DEFAULT_MAX_PX):
    if not np.isfinite(max_error) or max_error <= 0:
        raise ValueError("Pixel error threshold must be positive and finite")
    manifest, reference = load_handoff(handoff)
    data, seed = load_review(handoff, manifest, reference, review_path)
    if data["review_status"] != "confirmed":
        raise ValueError("Run review and confirm the observed markings first")
    size = reference.shape[1::-1]
    destination = output_path(destination)
    observations = data["observations"]
    validation = {"session": data["session"], "model": MODEL, "threshold_image_px": max_error,
                  "reference_sha256": data["reference_sha256"],
                  "review_path": relative_path(review_path, destination),
                  "status": "insufficient_or_invalid_markings", "reason": None,
                  "initial": {}, "refined": {}}
    refined = None
    fitted = {}
    try:
        fitted, checked = validate_observations(data, size)
        validation["initial"] = line_errors(seed, observations)
        refined, losses = refine_homography(seed, fitted, size)
        validation["refined"] = line_errors(refined, observations)
        validation["fit_loss"] = losses
        over = [name for name, metrics in validation["refined"].items()
                if metrics["p90_px"] > max_error]
        validation["status"] = "passed" if not over else "template_or_marking_mismatch"
        if over:
            validation["reason"] = "Image pixel error exceeds the gate on: " + ", ".join(over)
    except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
        validation["reason"] = str(error)
    samples = observations if validation["initial"] else {}
    initial_overlay = evidence_image(reference, seed, samples, "INITIAL H | Green: fit | Blue: held out")
    title = "NO REFINED H"
    if refined is not None:
        title = "REFINED H - CHECKS PASSED" if validation["status"] == "passed" else "REFINED H - REJECTED"
    result_overlay = evidence_image(reference, refined, samples, title)
    comparison = np.hstack([cv2.resize(panel, (size[0] // 2, size[1] // 2))
                            for panel in (initial_overlay, result_overlay)])

    with TemporaryDirectory(prefix=".court-lines-", dir=destination.parent) as temp:
        # Publish all run files together; compute links from the final path.
        pending = Path(temp) / destination.name
        if validation["status"] == "passed":
            fit_points = [(point, None) for observation in fitted.values()
                          for point in observation["image"]]
            check_gate = {"enforced": True, "threshold_court_px": None,
                          "threshold_image_px": max_error, "passed": True}
            export_projection(handoff, manifest, reference, pending, refined,
                              {**data, "plane_size": list(SIZE)}, [], fit_points, fit_points,
                              "line_check_gate_passed", check_gate, [], [],
                              line_validation=validation, link_directory=destination, quiet=True)
        write_new(pending / "line_validation.json", validation)
        save_image(pending / "line_validation_overlay.png", comparison)
        pending.rename(destination)
    print(f"{data['session']}: {validation['status']}. See {destination / 'line_validation.json'}")
    if validation["reason"]:
        print(validation["reason"])
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    proposal = commands.add_parser("prepare", help="Create non-authoritative marking proposals")
    proposal.add_argument("handoff", type=Path)
    proposal.add_argument("destination", type=Path)
    seed = proposal.add_mutually_exclusive_group(required=True)
    seed.add_argument("--annotation", type=Path)
    seed.add_argument("--reuse-from", type=Path)
    review = commands.add_parser("review", help="Confirm, edit and reserve complete markings")
    review.add_argument("handoff", type=Path)
    review.add_argument("draft", type=Path)
    review.add_argument("confirmed", type=Path)
    fit = commands.add_parser("fit", help="Fit H and project shots if validation passes")
    fit.add_argument("handoff", type=Path)
    fit.add_argument("confirmed", type=Path)
    fit.add_argument("destination", type=Path)
    fit.add_argument("--max-error", type=float, default=DEFAULT_MAX_PX)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.handoff, args.destination, annotation=args.annotation, reuse_from=args.reuse_from)
        elif args.command == "review":
            from .line_annotator import review_markings

            manifest, reference = load_handoff(args.handoff)
            data, seed = load_review(args.handoff, manifest, reference, args.draft)
            if args.confirmed.exists():
                raise FileExistsError(f"Choose a new annotation path: {args.confirmed}")
            review_markings(reference, seed, data, args.confirmed)
        else:
            validation = fit_review(args.handoff, args.confirmed, args.destination, args.max_error)
            if validation["status"] != "passed":
                parser.exit(2)
    except (ValueError, OSError, KeyError, TypeError, KeyboardInterrupt, np.linalg.LinAlgError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
