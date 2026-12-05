#!/usr/bin/env python3
"""Annotate shot keyframes from a Phase 5A extraction directory.

Usage (from the project root, with the project environment activated):
    python annotate_shot_keyframes.py --run-dir <extraction_run_dir>

Example:
    python annotate_shot_keyframes.py --run-dir stage1/test/test_phase5/outputs/session_01/20261204_194109_832159

Optional arguments:
    --output PATH     Override the default annotation output path.
    --max-width N     Maximum displayed image width (default: 1100).
    --max-height N    Maximum displayed image height (default: 620).
    --help            Show command-line help.

To save directly to the shared annotation directory, append:
    --output data/annotations/session_01.mp4_keyframes.json

Input:
    A Phase 5A run directory containing extraction_summary.json, shot clips,
    and their frames.json sidecars. Requires the project dependencies,
    including PyAV, NumPy, and GUI-enabled OpenCV.

Annotation workflow (repeat for each shot):
    1. Find the last grounded frame before the shooting jump and press s.
       For a shot without a jump, use the release frame or the last clear
       grounded shooting frame. Use e if uncertain, or u if unavailable.
    2. On the selected keyframe, click the midpoint of the player's foot
       contact locations on the court (optional, recommended).
    3. Move forward to the first frame where the ball is fully separated
       from the shooting hand and press r (optional, recommended).
    4. Press n to advance to the next shot.

Controls:
    j / l        Previous / next frame.
    a / d        Move backward / forward by 10 frames.
    Frame slider Seek to a specific frame within the clip.
    s            Select the current frame as the keyframe.
    e            Select the current frame and mark it uncertain.
    u            Mark the keyframe unavailable.
    Left click   Record the ground contact point on the selected keyframe.
    r            Record the current frame as the release frame.
    x            Clear the current shot's annotations.
    p / n        Previous / next shot.
    q / Esc      Quit.

Output and resume:
    By default, annotations are saved beside this script as
    <source_video>_keyframes.json (e.g. session_01.mp4_keyframes.json).
    Edits are saved automatically. Run the same command again to resume
    annotations from the same extraction; incompatible provenance is rejected.
    The ground contact marker is displayed only on the selected keyframe.
    Moving to another frame or pressing r does not erase the saved point.
    Selecting a different keyframe clears the previous ground contact point.
    Each annotation stores clip/source frame IDs and timestamps, status,
    and optional release and ground contact information in source coordinates.

No model inference is performed and candidate boundaries remain unchanged.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_path(root, relative):
    p = (root / relative).resolve()
    if not p.is_relative_to(root):
        raise ValueError(f'Path escapes extraction directory: {relative}')
    return p


def load_session(root):
    root = root.resolve()
    summary = root / 'extraction_summary.json'
    data = read_json(summary)
    shots = []
    metadata = data['metadata']
    for shot in data['shots']:
        clip = safe_path(root, shot['clip_path'])
        side = safe_path(root, shot['frames_path'])
        payload = read_json(side)
        records = payload['frames']
        if payload['shot_id'] != shot['shot_id'] or len(records) != shot['clip_frame_count'] or not records:
            raise ValueError(f'Invalid sidecar for shot {shot["shot_id"]}')
        if any(r['clip_frame_id'] != i for i, r in enumerate(records)):
            raise ValueError('Clip frame IDs must be contiguous and zero-based')
        for i, r in enumerate(records):
            t = r['source_timestamp']
            if not math.isfinite(t) or not shot['clip_start_time'] <= t < shot['clip_end_time']:
                raise ValueError('Source timestamp is outside candidate interval')
            if i and (r['source_frame_id'] != records[i-1]['source_frame_id']+1 or t <= records[i-1]['source_timestamp']):
                raise ValueError('Invalid source frame sequence')
        if (records[0]['source_frame_id'] != shot['first_source_frame_id'] or
                records[-1]['source_frame_id'] != shot['last_source_frame_id']):
            raise ValueError('Source frame bounds do not match extraction summary')
        if not clip.is_file():
            raise FileNotFoundError(clip)
        shots.append(dict(info=shot, clip=clip, records=records, sidecar_sha256=digest(side)))
    ids = [s['info']['shot_id'] for s in shots]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate shot IDs')
    identity = dict(extraction_summary_sha256=digest(summary), sidecar_sha256={str(s['info']['shot_id']):s['sidecar_sha256'] for s in shots})
    return metadata, shots, identity


def frame_ref(r):
    return {k: r[k] for k in ('clip_frame_id', 'clip_timestamp', 'source_frame_id', 'source_timestamp')}


def load_annotations(output, metadata, shots, identity):
    if output.exists():
        data = read_json(output)
        if data['schema_version'] != '1.0' or data['provenance'] != identity or data['metadata'] != metadata:
            raise ValueError('Existing annotations belong to another extraction; choose a different output path')
        entries = data['annotations']
    else:
        entries = []
    known = {s['info']['shot_id']:s for s in shots}
    result = {}
    for e in entries:
        sid = e['shot_id']
        if sid in result or sid not in known or e['candidate_id'] != known[sid]['info']['candidate_id']:
            raise ValueError('Invalid annotation identity')
        recs = known[sid]['records']
        if e['status'] not in ('selected', 'uncertain', 'unavailable', 'pending'):
            raise ValueError('Invalid annotation status')
        if (e['status'] in ('selected', 'uncertain')) != (e['keyframe'] is not None):
            raise ValueError('Inconsistent keyframe status')
        for name in ('keyframe','release'):
            f = e[name]
            if f is not None:
                ix = f['clip_frame_id']
                if not isinstance(ix, int) or not 0 <= ix < len(recs) or f != frame_ref(recs[ix]):
                    raise ValueError('Existing annotation does not match sidecar')
        point = e['ground_contact_point']
        if point is not None:
            if e['keyframe'] is None or len(point)!=2 or not (0<=point[0]<metadata['width'] and 0<=point[1]<metadata['height']):
                raise ValueError('Invalid ground point')
        result[sid] = e
    return result


def blank(shot):
    return dict(shot_id=shot['info']['shot_id'], candidate_id=shot['info']['candidate_id'],
                status='pending', keyframe=None, ground_contact_point=None, release=None)


def write_annotations(path, metadata, identity, annotations):
    save_json(path, dict(schema_version='1.0', metadata=metadata, provenance=identity,
                         annotations=[annotations[k] for k in sorted(annotations)]))


def decode_for_display(shot, metadata, max_width, max_height):
    import cv2
    from stage1.video_processor import VideoProcessor
    w, h = metadata['width'], metadata['height']
    scale = min(1., max_width/w, max_height/h)
    dw, dh = max(1, round(w*scale)), max(1, round(h*scale))
    frames = []
    for i, f in enumerate(VideoProcessor(shot['clip']).frames()):
        if i >= len(shot['records']):
            raise ValueError('Clip has extra decoded frames')
        r = shot['records'][i]
        if f['frame_id'] != i or abs(f['timestamp']-r['clip_timestamp']) > 2e-6:
            raise ValueError('Clip/sidecar timing mismatch')
        image = f['image']
        if image.shape[:2] != (h,w):
            raise ValueError('Clip resolution differs from source')
        frames.append(cv2.resize(image,(dw,dh),interpolation=cv2.INTER_AREA) if (dw,dh)!=(w,h) else image.copy())
    if len(frames)!=len(shot['records']):
        raise ValueError('Clip frame count mismatch')
    return frames, dw, dh


def default_output_path(metadata):
    """Use the original video filename, including its extension."""
    name = metadata['source_video']
    if not isinstance(name, str) or not name or name in ('.', '..') or '/' in name or '\\' in name or '\x00' in name:
        raise ValueError('Expected source_video to be a plain video filename')
    return ROOT / f'{name}_keyframes.json'


def annotate(run_dir, output, max_width, max_height):
    import cv2
    import numpy as np
    metadata, shots, identity = load_session(run_dir)
    output = default_output_path(metadata) if output is None else output.resolve()
    annotations = load_annotations(output, metadata, shots, identity)
    print(f'Annotation output: {output}', flush=True)
    if not shots:
        write_annotations(output, metadata, identity, annotations)
        print(f'No shot candidates to annotate. Saved: {output}')
        return
    def persist():
        write_annotations(output, metadata, identity, annotations)
    pending = lambda s: annotations.get(s['info']['shot_id'], {}).get('status', 'pending')=='pending'
    si = next((i for i,s in enumerate(shots) if pending(s)), 0)
    win = 'Shot keyframe annotation'
    print('Target: last grounded frame just before takeoff; for a set shot without a jump, use release or last clear grounded shooting frame.')
    print('j/l: +/-1 frame | a/d: +/-10 | slider: scrub | s: select | e: uncertain | u: unavailable')
    print('r: optional release marker | x: clear annotation | click: optional foot contact point on selected frame')
    print('n/p: next/previous shot | q/Esc: quit (autosaved)')
    try:
        while 0 <= si < len(shots):
            shot = shots[si]
            sid = shot['info']['shot_id']
            records = shot['records']
            entry = annotations.setdefault(sid, blank(shot))
            images, dw, dh = decode_for_display(shot, metadata, max_width, max_height)
            ix = entry['keyframe']['clip_frame_id'] if entry['keyframe'] else 0
            print(f'Shot {sid} ({si+1}/{len(shots)}): {len(records)} frames; status={entry["status"]}', flush=True)
            cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
            slider = len(records)>1
            if slider:
                cv2.createTrackbar('Frame', win, ix, len(records)-1, lambda _: None)
            mouse = {'point': None, 'shown_ix': ix}
            def on_click(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < dw and 0 <= y < dh:
                    mouse['point'] = (x,y,mouse['shown_ix'])
            cv2.setMouseCallback(win, on_click)
            nav = None
            while nav is None:
                if slider:
                    ix = cv2.getTrackbarPos('Frame', win)
                r = records[ix]
                if mouse['point'] is not None:
                    x,y,clicked_ix = mouse['point']; mouse['point'] = None
                    if entry['keyframe'] and entry['keyframe']['clip_frame_id']==clicked_ix:
                        entry['ground_contact_point'] = [round(x*metadata['width']/dw,3), round(y*metadata['height']/dh,3)]
                        persist()
                    else:
                        print('Select this frame with s or e before clicking its ground point.', flush=True)
                image = images[ix].copy()
                if entry['keyframe'] and entry['keyframe']['clip_frame_id']==ix and entry['ground_contact_point'] is not None:
                    x,y = entry['ground_contact_point']
                    cv2.drawMarker(image,(round(x*dw/metadata['width']),round(y*dh/metadata['height'])),(0,255,255),cv2.MARKER_CROSS,18,2)
                panel = np.zeros((102,dw,3),np.uint8)
                lines = [f'Shot {sid} ({si+1}/{len(shots)}) | clip frame {ix}/{len(records)-1} | source {r["source_frame_id"]} | {r["source_timestamp"]:.3f}s',
                         f'Status: {entry["status"]} | keyframe: {entry["keyframe"]["clip_frame_id"] if entry["keyframe"] else "-"} | release (optional): {entry["release"]["clip_frame_id"] if entry["release"] else "-"}',
                         'j/l: step 1   a/d: step 10   s: select   e: uncertain   u: unavailable',
                         'r: optional release   click: ground point   x: clear   p/n: shot   q: quit']
                for n,line in enumerate(lines):
                    cv2.putText(panel,line,(8,20+24*n),cv2.FONT_HERSHEY_SIMPLEX,.46,(225,225,225),1,cv2.LINE_AA)
                mouse['shown_ix'] = ix
                cv2.imshow(win,np.vstack((image,panel)))
                key = cv2.waitKeyEx(30)
                try:
                    visible = cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)
                except cv2.error:
                    visible = 0
                if visible < 1:
                    nav='quit'; break
                k = key & 0xff if key>=0 else -1
                if k in (ord('q'),27): nav='quit'
                elif k==ord('n'): nav='next'
                elif k==ord('p'): nav='prev'
                elif k in (ord('j'),ord('l'),ord('a'),ord('d')):
                    delta={ord('j'):-1,ord('l'):1,ord('a'):-10,ord('d'):10}[k]
                    ix=max(0,min(len(records)-1,ix+delta))
                    if slider: cv2.setTrackbarPos('Frame',win,ix)
                elif k in (ord('s'),ord('e')):
                    if entry['keyframe'] != frame_ref(r): entry['ground_contact_point']=None
                    entry.update(status='selected' if k==ord('s') else 'uncertain',keyframe=frame_ref(r)); persist()
                    print(f'Saved shot {sid}, source frame {r["source_frame_id"]}, {r["source_timestamp"]:.3f}s',flush=True)
                elif k==ord('u'):
                    entry.update(status='unavailable',keyframe=None,ground_contact_point=None); persist()
                elif k==ord('r'):
                    entry['release']=frame_ref(r); persist()
                elif k==ord('x'):
                    entry.update(blank(shot)); persist()
            try:
                cv2.destroyWindow(win)
            except cv2.error:
                pass
            del images
            if nav=='quit': break
            if nav=='next': si+=1
            else: si=max(0,si-1)
    finally:
        cv2.destroyAllWindows()
    count=sum(e['status']!='pending' for e in annotations.values())
    print(f'Annotated {count}/{len(shots)} candidates. Saved: {output}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True,help='Phase 5A output directory containing extraction_summary.json')
    parser.add_argument('--output',type=Path,help='Override annotation path (default: <source_video>_keyframes.json beside this script); existing matching file is resumed')
    parser.add_argument('--max-width',type=int,default=1100)
    parser.add_argument('--max-height',type=int,default=620)
    args=parser.parse_args()
    if args.max_width<320 or args.max_height<120: parser.error('Display bounds are too small')
    root=args.run_dir.resolve()
    annotate(root,args.output,args.max_width,args.max_height)


if __name__=='__main__':
    main()
