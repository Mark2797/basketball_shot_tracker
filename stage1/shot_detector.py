"""Phase 4: geometry and action events, conservative fusion and diagnostics.

No training, annotations, evaluation sweeps or experimental dependencies.
Every geometry anchor and action event is preserved exactly once in fusion.
"""
import numpy as np
from .action_recognizer import create_windows, frame_timing, save_cache, load_cache

def bbox_center(bbox):
    """Return the center of an xyxy bounding box."""

    x1, y1, x2, y2 = bbox

    return np.array([
        (x1 + x2) / 2,
        (y1 + y2) / 2
    ], dtype=float)


def generate_action_events(
    times,
    scores,
    threshold,
    starts,
    ends
):
    """Group consecutive high-score windows into shot candidates.

    Missing observations and below-threshold windows separate
    candidate groups. Each candidate retains its full temporal
    support and highest-scoring representative timestamp.
    """

    positive = np.flatnonzero(
        np.isfinite(scores)
        & (scores >= threshold)
    )

    if not len(positive):
        return []

    groups = np.split(
        positive,
        np.flatnonzero(
            np.diff(positive) > 1
        ) + 1
    )

    events = []

    for group in groups:
        peak = group[
            np.argmax(scores[group])
        ]

        events.append({
            "event_id": len(events) + 1,

            "first_positive_time": float(
                times[group[0]]
            ),

            "last_positive_time": float(
                times[group[-1]]
            ),

            "peak_time": float(
                times[peak]
            ),

            "peak_score": float(
                scores[peak]
            ),

            "support_start_time": float(
                starts[group[0]]
            ),

            "support_end_time": float(
                ends[group[-1]]
            ),

            "num_windows": int(len(group))
        })

    return events


def merge_action_fragments(
    events,
    geometry_events,
    scores,
    times,
    max_gap_seconds=0.75,
    association_margin=0.5,
    max_support_seconds=6.0
):
    """Merge nearby action fragments while protecting distinct shots.

    Short, observed score drops may separate fragments belonging
    to the same shooting action. Geometry anchors are used to
    prevent merging fragments associated with distinct events.
    """

    anchors = np.asarray([
        event["closest_timestamp"]
        for event in geometry_events
    ], dtype=float)

    groups = []

    for event in sorted(
        events,
        key=lambda e: e["first_positive_time"]
    ):
        if not groups:
            groups.append([event])
            continue

        group = groups[-1]

        first = group[0]
        previous = group[-1]

        # Time between the last positive window of the
        # previous fragment and the next positive window.
        gap = (
            event["first_positive_time"]
            - previous["last_positive_time"]
        )

        between = (
            (times > previous["last_positive_time"])
            & (times < event["first_positive_time"])
        )

        support_start = first["support_start_time"]
        support_end = event["support_end_time"]

        support_duration = (
            support_end - support_start
        )

        # Protect distinct geometry anchors.
        num_anchors = np.count_nonzero(
            (anchors >= support_start - association_margin)
            & (anchors <= support_end + association_margin)
        )

        can_merge = (
            gap <= max_gap_seconds + 1e-9

            and np.all(
                np.isfinite(scores[between])
            )

            and support_duration <= max_support_seconds

            and num_anchors <= 1
        )

        if can_merge:
            group.append(event)
        else:
            groups.append([event])

    merged = []

    for event_id, group in enumerate(
        groups,
        start=1
    ):
        peak = max(
            group,
            key=lambda e: e["peak_score"]
        )

        merged.append({
            **peak,

            "event_id": event_id,

            "first_positive_time":
                group[0]["first_positive_time"],

            "last_positive_time":
                group[-1]["last_positive_time"],

            "support_start_time":
                group[0]["support_start_time"],

            "support_end_time":
                group[-1]["support_end_time"],

            "num_windows": sum(
                e["num_windows"]
                for e in group
            ),

            "original_action_ids": [
                e["event_id"]
                for e in group
            ]
        })

    # Every original candidate must be preserved exactly once.
    preserved_ids = sorted(
        event_id
        for event in merged
        for event_id in event["original_action_ids"]
    )

    expected_ids = sorted(
        event["event_id"]
        for event in events
    )

    assert preserved_ids == expected_ids

    return merged


def fuse_candidates(
    action_events,
    geometry_events,
    duration,
    association_margin=0.5,
    geometry_pre=3.0,
    geometry_post=2.0,
    action_padding=0.5
):
    """Associate action candidates with geometry anchors.

    Preserve every geometry event and every action candidate.
    Missing geometry evidence never causes action rejection.
    """

    fused = []

    # Initialize one candidate for each geometry event.
    for event in geometry_events:
        anchor = event["closest_timestamp"]

        fused.append({
            "source": "geometry_only",

            "peak_time": anchor,

            "geometry_event_id": event["event_id"],

            "closest_timestamp": anchor,

            "closest_frame_id": event["closest_frame_id"],

            "minimum_distance": event["minimum_distance"],

            "action_event_ids": [],

            "action_peak_times": [],

            "action_peak_score": None,

            "association_options": [],

            "clip_start_time": max(
                0.0,
                anchor - geometry_pre
            ),

            "clip_end_time": min(
                duration,
                anchor + geometry_post
            )
        })

    geometry_candidates = list(fused)

    # Associate each action event independently.
    for event in action_events:
        start = event["support_start_time"]
        end = event["support_end_time"]

        clip_start = max(
            0.0,
            start - action_padding
        )

        clip_end = min(
            duration,
            end + action_padding
        )

        matches = [
            candidate
            for candidate in geometry_candidates
            if (
                start - association_margin
                <= candidate["closest_timestamp"]
                <= end + association_margin
            )
        ]

        # Merge only when there is exactly one possible
        # geometry anchor.
        if len(matches) == 1:
            candidate = matches[0]

            candidate["source"] = "both"

            candidate["action_event_ids"].append(
                event["event_id"]
            )

            candidate["action_peak_times"].append(
                event["peak_time"]
            )

            previous_score = candidate["action_peak_score"]

            candidate["action_peak_score"] = (
                event["peak_score"]
                if previous_score is None
                else max(
                    previous_score,
                    event["peak_score"]
                )
            )

            # Preserve the complete temporal support
            # of all associated candidates.
            candidate["clip_start_time"] = min(
                candidate["clip_start_time"],
                clip_start
            )

            candidate["clip_end_time"] = max(
                candidate["clip_end_time"],
                clip_end
            )

        else:
            # Preserve unmatched or ambiguous action events.
            fused.append({
                "source": "action_only",

                "peak_time": event["peak_time"],

                "geometry_event_id": None,

                "closest_timestamp": None,

                "closest_frame_id": None,

                "minimum_distance": None,

                "action_event_ids": [
                    event["event_id"]
                ],

                "action_peak_times": [
                    event["peak_time"]
                ],

                "action_peak_score": event["peak_score"],

                "association_options": [
                    candidate["geometry_event_id"]
                    for candidate in matches
                ],

                "clip_start_time": clip_start,

                "clip_end_time": clip_end
            })

    fused.sort(
        key=lambda event: event["peak_time"]
    )

    for event_id, event in enumerate(fused, start=1):
        event["event_id"] = event_id

        event["clip_duration"] = (
            event["clip_end_time"]
            - event["clip_start_time"]
        )

        assert (
            0
            <= event["clip_start_time"]
            < event["clip_end_time"]
            <= duration
        )

    # Verify that no source candidate has disappeared.
    preserved_action_ids = sorted(
        action_id
        for event in fused
        for action_id in event["action_event_ids"]
    )

    expected_action_ids = sorted(
        event["event_id"]
        for event in action_events
    )

    assert preserved_action_ids == expected_action_ids

    preserved_geometry_ids = sorted(
        event["geometry_event_id"]
        for event in fused
        if event["geometry_event_id"] is not None
    )

    expected_geometry_ids = sorted(
        event["event_id"]
        for event in geometry_events
    )

    assert preserved_geometry_ids == expected_geometry_ids

    return fused


def _geometry_arrays(tracked):
    """Use accepted ball observations and the tracked hoop, never predictions."""
    ids, times = frame_timing(tracked)
    metadata = tracked['metadata']
    diagonal = np.hypot(metadata['width'], metadata['height'])
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError('Invalid video dimensions')
    hoop = np.full(len(ids), np.nan)
    person = np.full(len(ids), np.nan)
    for i, frame in enumerate(tracked['frames']):
        b, h, p = frame['ball'], frame['hoop'], frame['person']
        if b['status'] not in ('initialized', 'tracked') or b['bbox'] is None:
            continue
        center = bbox_center(b['bbox'])
        if h['bbox'] is not None:
            hoop[i] = np.linalg.norm(center-bbox_center(h['bbox'])) / diagonal
        if p is not None:
            x1, y1, x2, y2 = p['bbox']
            if y2 > y1:
                x, y = center
                person[i] = np.hypot(max(x1-x, 0., x-x2), max(y1-y, 0., y-y2)) / (y2-y1)
    return ids, times, hoop, person


def geometry_events_from_distances(ids, times, distances, threshold=.030, max_gap=.75):
    """Group observed near-hoop frames by actual elapsed time."""
    indices = np.flatnonzero(np.isfinite(distances) & (distances <= threshold))
    if not len(indices):
        return []
    groups = np.split(indices, np.flatnonzero(np.diff(times[indices]) > max_gap)+1)
    events = []
    for i, group in enumerate(groups, 1):
        closest = group[np.argmin(distances[group])]
        events.append(dict(event_id=i, source='geometry', first_near_hoop_time=float(times[group[0]]),
                           last_near_hoop_time=float(times[group[-1]]), closest_frame_id=int(ids[closest]),
                           closest_timestamp=float(times[closest]), minimum_distance=float(distances[closest]),
                           peak_time=float(times[closest]), num_observations=int(len(group))))
    return events


def _longest_run(times, mask):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return 0.
    return float(max(times[g[-1]]-times[g[0]] for g in np.split(indices, np.flatnonzero(np.diff(indices)>1)+1)))


def _verify(event, geometry, ids, times, hoop, person, distance_threshold):
    """Attach the notebook's soft ball/person and ball/hoop diagnostics."""
    start, end = event['clip_start_time'], event['clip_end_time']
    interval = (times >= start) & (times <= end)
    valid_person = np.isfinite(person)
    valid_hoop = np.isfinite(hoop)
    values = person[interval & valid_person]
    total = int(interval.sum())
    observed = len(values)
    pg = dict(total_frames=total, valid_observations=observed, observation_coverage=observed/total if total else 0.,
              minimum_separation=float(values.min()) if observed else None,
              maximum_separation=float(values.max()) if observed else None,
              p90_separation=float(np.percentile(values, 90)) if observed else None,
              longest_near_person_seconds=_longest_run(times, interval & valid_person & (person <= .10)),
              longest_separated_seconds=_longest_run(times, interval & valid_person & (person >= .15)),
              longest_missing_seconds=_longest_run(times, interval & ~valid_person))
    indices = np.flatnonzero(interval & valid_hoop)
    hg = dict(start_time=start, end_time=end, total_frames=total, valid_observations=int(len(indices)),
              observation_coverage=len(indices)/total if total else 0., minimum_distance=None,
              closest_frame_id=None, closest_timestamp=None, approach_magnitude=None, departure_magnitude=None)
    if len(indices):
        closest = indices[np.argmin(hoop[indices])]
        minimum = float(hoop[closest])
        hg.update(minimum_distance=minimum, closest_frame_id=int(ids[closest]), closest_timestamp=float(times[closest]))
        before, after = indices[indices < closest], indices[indices > closest]
        if len(before):
            hg['approach_magnitude'] = float(hoop[before].max()-minimum)
        if len(after):
            hg['departure_magnitude'] = float(hoop[after].max()-minimum)
    shared = []
    for g in geometry:
        mask = interval & valid_hoop & (hoop <= distance_threshold) & (times >= g['first_near_hoop_time']) & (times <= g['last_near_hoop_time'])
        count = int(mask.sum())
        if count:
            shared.append(dict(geometry_event_id=g['event_id'], closest_timestamp=g['closest_timestamp'], shared_observations=count))
    sustained = pg['longest_separated_seconds'] >= .20
    sufficient = pg['observation_coverage'] >= .90 and pg['longest_missing_seconds'] <= .15
    status = ('geometry_anchored' if event['geometry_event_id'] is not None else
              'possible_duplicate' if shared else 'separation_supported' if sustained else
              'insufficient_evidence' if not sufficient else 'weak_separation')
    return {**event, 'verification': dict(status=status, person_geometry=pg, hoop_geometry=hg,
                                          shared_geometry_events=shared, sustained_separation=sustained,
                                          sufficient_observations=sufficient, keep=True)}


class ShotDetector:
    """Fuse shot candidates with the fixed development parameters.

    Selective inference is an explicit opt-in. Verification never rejects an
    event; Stage 2 must still decide shot validity, outcome and location.
    """
    def __init__(self, shooting_threshold=.67, geometry_distance_threshold=.030,
                 geometry_max_gap_seconds=.75, max_action_gap_seconds=.75,
                 max_merged_support_seconds=6., association_margin=.50,
                 geometry_pre_seconds=3., geometry_post_seconds=2., action_padding_seconds=.50,
                 selective_inference=False, selective_guard_seconds=.75):
        self.shooting_threshold = float(shooting_threshold)
        self.geometry_distance_threshold = float(geometry_distance_threshold)
        self.geometry_max_gap_seconds = float(geometry_max_gap_seconds)
        self.max_action_gap_seconds = float(max_action_gap_seconds)
        self.max_merged_support_seconds = float(max_merged_support_seconds)
        self.association_margin = float(association_margin)
        self.geometry_pre_seconds = float(geometry_pre_seconds)
        self.geometry_post_seconds = float(geometry_post_seconds)
        self.action_padding_seconds = float(action_padding_seconds)
        self.selective_inference = bool(selective_inference)
        self.selective_guard_seconds = float(selective_guard_seconds)
        if not all(np.isfinite(v) and v >= 0 for v in vars(self).values()):
            raise ValueError('Thresholds and durations must be finite and nonnegative')
        if self.shooting_threshold > 1:
            raise ValueError('Shooting threshold must be at most 1')
        if self.geometry_pre_seconds+self.geometry_post_seconds <= 0 or self.max_merged_support_seconds <= 0:
            raise ValueError('Geometry padding and merged support must be positive')

    def geometry_events(self, tracked):
        ids, times, hoop, _ = _geometry_arrays(tracked)
        return geometry_events_from_distances(ids, times, hoop, self.geometry_distance_threshold, self.geometry_max_gap_seconds)

    def skip_window_ids(self, tracked):
        """Optional: skip only windows contained in one guarded geometry clip."""
        if not self.selective_inference:
            return []
        windows = create_windows(tracked)
        duration = self._duration(tracked)
        geometry = self.geometry_events(tracked)
        guard = self.selective_guard_seconds
        return [w['window_id'] for w in windows if any(
            w['start_time']-guard >= max(0., g['closest_timestamp']-self.geometry_pre_seconds)-1e-9
            and w['end_time']+guard <= min(duration, g['closest_timestamp']+self.geometry_post_seconds)+1e-9
            for g in geometry)]

    @staticmethod
    def _duration(tracked):
        # Match benchmark metadata duration; fall back to last observed timestamp.
        duration = tracked['metadata'].get('duration_seconds')
        last = float(tracked['frames'][-1]['timestamp'])
        return max(float(duration) if duration is not None else last, last)

    def process_detections(self, tracked, action_timeline):
        """Generate a JSON-compatible shot candidate payload from the two caches."""
        if action_timeline['metadata'] != tracked['metadata']:
            raise ValueError('Tracking and action metadata do not match')
        expected = create_windows(tracked)
        windows = action_timeline['windows']
        if len(windows) != len(expected):
            raise ValueError('Unexpected action window count')
        for a, b in zip(windows, expected):
            if any(a[k] != b[k] for k in ('window_id', 'frame_ids')) or any(not np.allclose(a[k], b[k], rtol=0, atol=1e-6) for k in ('timestamps','start_time','end_time','center_time')):
                raise ValueError(f"Action window mismatch: {b['window_id']}")
        scores = np.asarray([w['MViTv2-S']['shooting_score'] if w['MViTv2-S'] is not None else np.nan for w in windows], dtype=float)
        if np.any(np.isinf(scores)) or np.any((scores[np.isfinite(scores)]<0) | (scores[np.isfinite(scores)]>1)):
            raise ValueError('Invalid shooting scores')
        for w, s in zip(windows, scores):
            if w['MViTv2-S'] is not None and not np.isfinite(s):
                raise ValueError('Non-finite model score')
        times = np.asarray([w['center_time'] for w in windows])
        starts = np.asarray([w['start_time'] for w in windows])
        ends = np.asarray([w['end_time'] for w in windows])
        ids, frame_times, hoop, person = _geometry_arrays(tracked)
        geometry = geometry_events_from_distances(ids, frame_times, hoop, self.geometry_distance_threshold, self.geometry_max_gap_seconds)
        actions = generate_action_events(times, scores, self.shooting_threshold, starts, ends)
        grouped = merge_action_fragments(actions, geometry, scores, times, self.max_action_gap_seconds,
                                         self.association_margin, self.max_merged_support_seconds)
        candidates = fuse_candidates(grouped, geometry, self._duration(tracked), self.association_margin,
                                     self.geometry_pre_seconds, self.geometry_post_seconds, self.action_padding_seconds)
        original = {g['event_id']: g['original_action_ids'] for g in grouped}
        for event in candidates:
            event['original_action_event_ids'] = [i for gid in event['action_event_ids'] for i in original[gid]]
        preserved = sorted(i for c in candidates for i in c['original_action_event_ids'])
        if preserved != sorted(a['event_id'] for a in actions):
            raise RuntimeError('Original action event provenance was not preserved')
        candidates = [_verify(c, geometry, ids, frame_times, hoop, person, self.geometry_distance_threshold) for c in candidates]
        return dict(metadata=tracked['metadata'], configuration=dict(vars(self)),
                    action_configuration=action_timeline.get('configuration', {}),
                    summary=dict(geometry_events=len(geometry), action_events=len(actions), grouped_action_events=len(grouped),
                                 candidates=len(candidates), both=sum(c['source']=='both' for c in candidates),
                                 geometry_only=sum(c['source']=='geometry_only' for c in candidates),
                                 action_only=sum(c['source']=='action_only' for c in candidates),
                                 skipped_action_windows=int(np.count_nonzero(~np.isfinite(scores))),
                                 total_clip_seconds=sum(c['clip_duration'] for c in candidates)),
                    geometry_events=geometry, action_events=actions, grouped_action_events=grouped, candidates=candidates)

    save_cache = staticmethod(save_cache)
    load_cache = staticmethod(load_cache)
