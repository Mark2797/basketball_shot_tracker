"""Phase 5C: label-free temporal anchor NMS (selection only).

The default configuration is the development benchmark's dual-anchor,
1.00-second, supported-suppresses-fallback policy. No clips are merged.
"""
import math

PHYSICAL_ANCHORS = ('release', 'keyframe')
ANCHORS = (*PHYSICAL_ANCHORS, 'dual')
POLICIES = ('supported_only', 'supported_suppresses_fallback')
DEFAULT_ANCHOR = 'dual'
DEFAULT_INTERVAL = 1.0
DEFAULT_POLICY = 'supported_suppresses_fallback'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def anchor_time(s, anchor):
    return float(s[anchor]['source_timestamp'])


def supported(s, anchor):
    # Use actual reliability plus raw fit and selected method, never proxy timestamps
    # as high-quality evidence. A takeoff fit with uncertain release is not supported.
    methods = ('bbox_change_point', 'wrist_change_point') if anchor == 'release' else (
        'combined_change_point', 'bbox_change_point', 'ankle_change_point')
    fit = 'raw_release_fit' if anchor == 'release' else 'raw_takeoff_fit'
    return (s[anchor+'_reliability'] == 'supported' and s[anchor+'_method'] in methods
            and s[fit] is True)


def rank(s, anchor):
    # Keep the original single-anchor ranking exactly. Dual: any support first,
    # then prefer a supported release and supported takeoff (both outrank one).
    # Clip length is only a tie-breaker, not proof of outcome coverage.
    primary = any(supported(s, a) for a in PHYSICAL_ANCHORS) if anchor == 'dual' else supported(s, anchor)
    return (int(primary), int(supported(s, 'release')),
            int(supported(s, 'keyframe')), int(s['ground_contact_point'] is not None),
            int(s['source'] == 'both'), s['clip_end_time']-s['clip_start_time'], -s['shot_id'])


def shared_clip_support(a, b, anchor):
    # Both candidate anchors must be in the intersection of the two half-open clips.
    lo = max(a['clip_start_time'], b['clip_start_time'])
    hi = min(a['clip_end_time'], b['clip_end_time'])
    return all(lo <= anchor_time(s, anchor) < hi for s in (a,b))


def suppressible(keeper, other, anchor, interval, policy):
    return (supported(keeper, anchor)
            and (policy == 'supported_suppresses_fallback' or supported(other, anchor))
            and abs(anchor_time(keeper, anchor)-anchor_time(other, anchor)) < interval
            and shared_clip_support(keeper, other, anchor))


def eligible_anchors(keeper, other, anchor, interval, policy):
    # OR, not AND: each physical anchor must independently pass all checks.
    # Never combine reliability from one anchor with distance from another.
    choices = PHYSICAL_ANCHORS if anchor == 'dual' else (anchor,)
    return tuple(a for a in choices if suppressible(keeper, other, a, interval, policy))


def nms(shots, anchor, interval, policy):
    require(anchor in ANCHORS and policy in POLICIES and interval > 0, 'Invalid configuration')
    kept, removed = [], []
    for shot in sorted(shots, key=lambda s:rank(s,anchor), reverse=True):
        conflicts = [(k, eligible_anchors(k,shot,anchor,interval,policy)) for k in kept]
        conflicts = [(k, triggers) for k, triggers in conflicts if triggers]
        if conflicts:
            # Higher-ranked keeper first; never suppress using an already removed shot.
            keeper, triggers = conflicts[0]
            # For legacy scalar fields use release first when both pass.
            # Both triggers and gaps remain visible for auditing.
            trigger = triggers[0]
            removed.append(dict(shot_id=shot['shot_id'], kept_shot_id=keeper['shot_id'],
                                candidate_id=shot['candidate_id'], kept_candidate_id=keeper['candidate_id'],
                                anchor=anchor, interval_s=interval, policy=policy,
                                trigger_anchor=trigger, eligible_anchors=';'.join(triggers),
                                anchor_gap_s=abs(anchor_time(keeper,trigger)-anchor_time(shot,trigger)),
                                release_gap_s=abs(anchor_time(keeper,'release')-anchor_time(shot,'release')),
                                keyframe_gap_s=abs(anchor_time(keeper,'keyframe')-anchor_time(shot,'keyframe')),
                                kept_anchor_supported=supported(keeper,trigger),
                                removed_anchor_supported=supported(shot,trigger),
                                kept_anchor_time=anchor_time(keeper,trigger), removed_anchor_time=anchor_time(shot,trigger),
                                kept_release_supported=supported(keeper,'release'), removed_release_supported=supported(shot,'release'),
                                kept_takeoff_supported=supported(keeper,'keyframe'), removed_takeoff_supported=supported(shot,'keyframe'),
                                kept_release_method=keeper['release_method'], removed_release_method=shot['release_method'],
                                kept_keyframe_method=keeper['keyframe_method'], removed_keyframe_method=shot['keyframe_method'],
                                kept_source=keeper['source'], removed_source=shot['source'],
                                kept_clip_start=keeper['clip_start_time'], kept_clip_end=keeper['clip_end_time'],
                                removed_clip_start=shot['clip_start_time'], removed_clip_end=shot['clip_end_time'],
                                clip_union_start=min(keeper['clip_start_time'],shot['clip_start_time']),
                                clip_union_end=max(keeper['clip_end_time'],shot['clip_end_time']),
                                reason='supported_anchor_within_interval_and_shared_clip'))
        else:
            kept.append(shot)
    kept.sort(key=lambda s:s['shot_id'])
    require(len(kept)+len(removed)==len(shots), 'NMS partition mismatch')
    return kept, removed



def deduplicate_shots(shots, *, enabled=True):
    """Return selected original IDs and an auditable, JSON-ready decision record.

    Input rows combine extraction info and validated keyframe results.
    Do not modify the input rows or use annotations in this function.
    """
    ids = [s['shot_id'] for s in shots]
    cids = [s['candidate_id'] for s in shots]
    require(len(ids) == len(set(ids)) and len(cids) == len(set(cids)), 'Duplicate input identities')
    for s in shots:
        lo, hi = s['clip_start_time'], s['clip_end_time']
        require(math.isfinite(lo) and math.isfinite(hi) and lo < hi, 'Invalid clip interval')
        for a in PHYSICAL_ANCHORS:
            t = anchor_time(s, a)
            require(math.isfinite(t) and lo <= t < hi, 'Anchor outside clip')
    kept, removed = (nms(shots, DEFAULT_ANCHOR, DEFAULT_INTERVAL, DEFAULT_POLICY)
                     if enabled else (sorted(shots, key=lambda s:s['shot_id']), []))
    # Original identities remain stable; the exporter assigns contiguous IDs.
    mapping = [dict(original_shot_id=s['shot_id'], candidate_id=s['candidate_id'], shot_id=i)
               for i,s in enumerate(kept,1)]
    new_ids = {r['original_shot_id']:r['shot_id'] for r in mapping}
    for r in removed:
        r['kept_exported_shot_id'] = new_ids[r['kept_shot_id']]
    return [s['shot_id'] for s in kept], dict(
        algorithm='dual_anchor_nms', enabled=enabled, anchor=DEFAULT_ANCHOR,
        minimum_shot_interval_s=DEFAULT_INTERVAL, policy=DEFAULT_POLICY,
        require_shared_clip=True, clip_merging=False, original_count=len(shots),
        retained_count=len(kept), suppressed_count=len(removed),
        retained=mapping, suppressed=removed)
