"""Render the two-shot demo using saved court coordinates and source timestamps.

Run from any directory: python /absolute/path/to/render_demo.py
Requires av, numpy and Pillow. No model inference or calibration is performed.
"""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FPS = 30
BACKGROUND = (16, 23, 37)
TEXT = (235, 241, 250)
MUTED = (158, 174, 196)
ACTIVE = (255, 164, 56)
PAST = (132, 158, 184)
COURT_X, COURT_Y, COURT_SIZE = 1264, 210, 624


def font(size):
    for path in ('/System/Library/Fonts/Supplemental/Arial.ttf',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def visible_shots(shots, source_time):
    return [s for s in shots if s['release']['source_timestamp'] <= source_time + 1e-9]


def marker_position(shot):
    return (COURT_X + (500 + 900 * shot['court_x_relative']) * COURT_SIZE / 1000,
            COURT_Y + (100 + 900 * shot['court_y_relative']) * COURT_SIZE / 1000)


def render(source_image, court, shots, index, start, duration):
    elapsed = index / FPS
    source_time = start + elapsed
    canvas = Image.new('RGB', (1920, 1080), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((32, 35), 'SHOT LOCATION DEMO', font=font(42), fill=TEXT)
    draw.text((34, 94), f'Session 02  |  {len(shots)} shots, synchronized to the original video',
              font=font(23), fill=MUTED)
    draw.text((32, 163), 'ORIGINAL VIDEO', font=font(22), fill=TEXT)
    draw.text((COURT_X, 163), 'COURT / SHOT LOCATIONS', font=font(22), fill=TEXT)
    canvas.paste(source_image.resize((1200, 675), Image.Resampling.LANCZOS), (32, 210))
    canvas.paste(court, (COURT_X, COURT_Y))
    shown = visible_shots(shots, source_time)
    for shot in shown:
        age = source_time - shot['release']['source_timestamp']
        x, y = marker_position(shot)
        color = ACTIVE if age < 1 else PAST
        if age < 1:
            radius = 23 + 8 * age
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=ACTIVE, width=3)
        draw.ellipse((x-12, y-12, x+12, y+12), fill=color, outline=(255, 255, 255), width=2)
        draw.rounded_rectangle((x+18, y-22, x+118, y+17), radius=7, fill=BACKGROUND)
        draw.text((x+25, y-18), f"Shot {shot['shot_id']}", font=font(23), fill=color)
    status = 'Waiting for first shot' if shots else 'No selected shots in this time range'
    if shown:
        last = shown[-1]
        status = f"Shot {last['shot_id']}  |  Release at {last['release']['source_timestamp']:.3f}s"
    draw.text((32, 912), status, font=font(29), fill=ACTIVE if shown else MUTED)
    draw.text((COURT_X, 860), 'Bright: latest release (1s)', font=font(22), fill=ACTIVE)
    draw.text((COURT_X, 895), 'Muted: earlier shot', font=font(22), fill=PAST)
    draw.text((32, 968), f'Source {source_time:06.2f}s   |   Demo {elapsed:05.2f} / {duration:.2f}s',
              font=font(22), fill=MUTED)
    draw.text((COURT_X, 950), f'Shots shown: {len(shown)} / {len(shots)}', font=font(24), fill=TEXT)
    draw.rounded_rectangle((32, 1024, 1888, 1033), radius=4, fill=(49, 63, 82))
    if index:
        draw.rounded_rectangle((32, 1024, 32 + 1856 * elapsed / duration, 1033),
                               radius=4, fill=ACTIVE)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, default=Path('/Users/tomtsun/Downloads/session_02.mp4'))
    parser.add_argument('--start', type=float, default=2.0, help='Start time in original-video seconds (default: 2)')
    parser.add_argument('--end', type=float, default=16.0, help='Exclusive end time in original-video seconds (default: 16)')
    parser.add_argument('--output-dir', type=Path, default=HERE, help='Directory for the video and review artifacts')
    args = parser.parse_args()
    if not (math.isfinite(args.start) and math.isfinite(args.end) and 0 <= args.start < args.end):
        parser.error('Times must be finite and satisfy 0 <= --start < --end')
    start, end = args.start, args.end
    duration = end-start
    frame_count = max(1, math.ceil(duration*FPS-1e-9))
    manifest_path = ROOT / 'outputs/session_02/stage1_output/stage1_manifest.json'
    projection_path = ROOT / 'stage2/stage_2_outputs/session_02/runs/custom_reused_h_v1/court_projection.json'
    manifest = json.loads(manifest_path.read_text())
    projection = json.loads(projection_path.read_text())
    if end > manifest['metadata']['duration_seconds']:
        parser.error('--end exceeds the source video duration')
    with args.video.open('rb') as file:
        source_hash = hashlib.file_digest(file, 'sha256').hexdigest()
    if source_hash != manifest['source_sha256']:
        raise ValueError('Video does not match the Stage 1 source')
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != projection['source_manifest_sha256']:
        raise ValueError('Projection does not match the Stage 1 manifest')
    shots = [next(s for s in projection['shots'] if s['shot_id'] == shot_id) for shot_id in (1, 2)]
    shots = sorted((s for s in shots if start <= s['release']['source_timestamp'] < end),
                   key=lambda s: s['release']['source_timestamp'])
    court = Image.open(ROOT / 'outputs/court_template/custom_court_clean.png').convert('RGB')
    if court.size != (1000, 1000):
        raise ValueError('Unexpected court canvas size')
    court = court.resize((COURT_SIZE, COURT_SIZE), Image.Resampling.LANCZOS)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / 'session_02_two_shots.mp4'
    trigger_frames = [math.ceil((s['release']['source_timestamp']-start)*FPS-1e-9) for s in shots]
    review_indices = {0, frame_count-1}
    for i in trigger_frames:
        review_indices.update((i-1, i, i+30))
    review = []
    source_frame_times = []
    with av.open(str(args.video)) as source, av.open(str(output_path), 'w', options={'movflags': '+faststart'}) as output:
        stream = source.streams.video[0]
        stream.thread_type = 'AUTO'
        encoded = output.add_stream('libx264', rate=FPS)
        encoded.width, encoded.height = 1920, 1080
        encoded.pix_fmt = 'yuv420p'
        encoded.options = {'crf': '18', 'preset': 'fast'}
        frames = iter(source.decode(stream))
        current = next(frames)
        upcoming = next(frames, None)
        for index in range(frame_count):
            source_time = start + index/FPS
            while upcoming is not None and float(upcoming.time) <= source_time + 1e-9:
                current = upcoming
                upcoming = next(frames, None)
            source_frame_times.append(float(current.time))
            canvas = render(current.to_image(), court, shots, index, start, duration)
            frame = av.VideoFrame.from_ndarray(np.asarray(canvas), format='rgb24')
            frame.pts, frame.time_base = index, Fraction(1, FPS)
            for packet in encoded.encode(frame):
                output.mux(packet)
        for packet in encoded.encode():
            output.mux(packet)
    # Decode the delivered file itself and inspect frames around both triggers.
    decoded_times = []
    with av.open(str(output_path)) as result:
        assert not result.streams.audio
        assert result.streams.video[0].codec_context.name == 'h264'
        for index, frame in enumerate(result.decode(video=0)):
            assert (frame.width, frame.height) == (1920, 1080)
            decoded_times.append(float(frame.time))
            if index in review_indices:
                still = frame.to_image()
                for shot in shots:
                    age = start + index/FPS - shot['release']['source_timestamp']
                    x, y = map(round, marker_position(shot))
                    pixel = np.array(still.getpixel((x, y)), dtype=float)
                    if age >= 0:
                        expected = ACTIVE if age < 1 else PAST
                        assert np.linalg.norm(pixel-np.array(expected)) < 35, 'Encoded marker color mismatch'
                    else:
                        assert np.linalg.norm(pixel-np.array(ACTIVE)) > 70, 'Marker appeared before release'
                still.save(args.output_dir / f'review_frame_{index:03d}.jpg', quality=92)
                review.append((index, still))
    assert len(decoded_times) == frame_count
    assert abs(decoded_times[-1] + 1/FPS - frame_count/FPS) < 1e-6
    for index, time in enumerate(decoded_times):
        assert abs(time-index/FPS) < 1e-6
    events = []
    for shot, index in zip(shots, trigger_frames):
        release = shot['release']['source_timestamp']
        if index >= frame_count:
            # A release after the last frame's timestamp has no representable
            # trigger in this crop (e.g. an event just before a fractional end).
            events.append({'shot_id': shot['shot_id'], 'source_release_s': release,
                           'demo_trigger_s': None, 'output_frame': None,
                           'status': 'after_last_output_frame'})
            continue
        trigger = start + decoded_times[index]
        assert -1e-9 <= trigger-release < 1/FPS
        if index > 0:
            assert shot not in visible_shots(shots, start+decoded_times[index-1])
        assert shot in visible_shots(shots, trigger)
        events.append({'shot_id': shot['shot_id'], 'source_release_s': release,
                       'demo_trigger_s': decoded_times[index], 'output_frame': index,
                       'trigger_error_s': trigger-release,
                       'canvas_marker_xy': marker_position(shot)})
    sheet = Image.new('RGB', (960, math.ceil(len(review)/2)*300), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    for n, (index, still) in enumerate(review):
        x, y = (n%2)*480, (n//2)*300
        sheet.paste(still.resize((480, 270)), (x, y))
        draw.text((x+8, y+274), f'Frame {index} | demo {index/FPS:.3f}s', font=font(17), fill=TEXT)
    sheet.save(args.output_dir / 'review_contact_sheet.jpg', quality=94)
    report = {'video': str(output_path), 'source_video': str(args.video),
              'source_sha256_verified': True, 'projection_manifest_verified': True,
              'source_range_s': [start, end], 'frame_count': len(decoded_times),
              'requested_duration_s': duration, 'duration_s': frame_count/FPS,
              'fps': FPS, 'resolution': [1920, 1080], 'audio': False,
              'maximum_source_frame_age_s': max(start+i/FPS-t for i,t in enumerate(source_frame_times)),
              'calibration_status': projection['calibration_status'], 'shots': events}
    (args.output_dir / 'validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
