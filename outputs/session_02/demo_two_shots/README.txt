session_02 two-shot demo

Output: session_02_two_shots.mp4
1920x1080, 30 fps, H.264, no audio.
Default original video range: 2.000 through 16.000 seconds (exclusive end).
Shot IDs: retained Stage 1 shots 1 and 2, filtered to the requested time range.
Changing the range does not automatically select other shot IDs.

Reproduce (Python with av, numpy and Pillow):
  python render_demo.py --video /Users/tomtsun/Downloads/session_02.mp4 --start 2 --end 16
Example of a different range:
  python render_demo.py --start 3 --end 15 --output-dir /tmp/session02_demo
Times are seconds in the original video, not seconds in the output demo.
--output-dir is optional and defaults to the script directory.
Require finite times: 0 <= start < end <= source duration.
Duration is rounded up to the next 1/30 second for constant-frame-rate output.
Shots before start or at/after end are excluded. A range containing no selected
shots still renders the video with an empty court. A release later than the
last output frame timestamp is recorded as after_last_output_frame.
Run this script in its existing directory structure. It locates project inputs
relative to its own location; the working directory can be anywhere.
Rerunning replaces only the demo outputs in this directory.

Inputs are verified against the saved Stage 1 and Stage 2 hashes.
Coordinates come directly from custom_reused_h_v1/court_projection.json.
No detection, pose estimation, homography fitting or outcome classification.
Marker triggers use release.source_timestamp and the output frame timeline.
New markers stay bright for one second, then remain muted.
Source frames are selected by presentation timestamp, not nominal source FPS.

validation.json records encoding and timing checks. review_contact_sheet.jpg
and review_frame_*.jpg show actual decoded output around the shot triggers.

Location accuracy inherits reused_h_unvalidated calibration and the existing
Stage 1 ground-contact estimates. The custom court uses relative coordinates,
not measured court dimensions. Marker colors indicate recency, not make/miss.
