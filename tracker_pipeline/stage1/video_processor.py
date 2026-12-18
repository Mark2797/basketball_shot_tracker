"""Phase 1: decode source video and preserve frame timing.

The first video stream is read sequentially. Frame IDs refer to the full
source segment, while timestamps are measured in seconds relative to its
first decoded frame. Images are yielded as BGR arrays for downstream inference.
"""


import math
from pathlib import Path

import av
from av.video.reformatter import Interpolation
import cv2
import numpy as np


# Pin swscale rounding and interpolation across CPU architectures.
CONVERSION_FLAGS = Interpolation.BILINEAR | Interpolation.ACCURATE_RND | Interpolation.BITEXACT


def _channel_table(offset, coefficient):
    # Coefficients are scaled by 2**13. Keep one fractional bit per term
    # before summing, matching the original ARM conversion.
    values = np.arange(256, dtype=np.int32) - offset
    return ((values * coefficient) >> 12).astype(np.int16)


_LUMA = _channel_table(16, 9539)
# Limited-range YUV matrices, in B<-U, G<-U, G<-V, R<-V order.
_BT709 = tuple(_channel_table(128, k) for k in (17305, -1747, -4366, 14686))
_BT601 = tuple(_channel_table(128, k) for k in (16525, -3209, -6659, 13075))


def bgr_image(frame):
    """Keep 8-bit 4:2:0 conversion independent of swscale's SIMD dispatch."""
    w, h = frame.width, frame.height
    # FFmpeg matrix IDs: BT.709, unspecified (SD default), BT.470BG, SMPTE 170M.
    if (frame.format.name == "yuv420p" and frame.color_range in (0, 1)
            and frame.colorspace in (1, 2, 5, 6) and not (w % 2 or h % 2)):
        ub, ug, vg, vr = _BT709 if frame.colorspace == 1 else _BT601
        samples = frame.to_ndarray()
        y = cv2.LUT(samples[:h], _LUMA)
        u, v = samples[h:].reshape(2, h // 2, w // 2)

        def combine(chroma):
            full = cv2.resize(chroma, (w, h), interpolation=cv2.INTER_NEAREST)
            # The exact 1/4 bias rounds half-integers up without ties.
            return cv2.addWeighted(y, 0.5, full, 0.5, 0.25, dtype=cv2.CV_8U)

        return cv2.merge([combine(cv2.LUT(u, ub)),
                          combine(cv2.LUT(u, ug) + cv2.LUT(v, vg)),
                          combine(cv2.LUT(v, vr))])

    return frame.to_ndarray(format="bgr24", interpolation=CONVERSION_FLAGS)


class VideoProcessor:

    """Read metadata and stream frames from a local video file.

    Each call opens its own PyAV container. No decoded frames are retained by
    this class, so callers can process long videos incrementally.
    """
    def __init__(self, video_path):
        """Resolve a local video path and check that the file exists.

        Args:
            video_path (str or Path): Path to the source video.

        Raises:
            FileNotFoundError: If the resolved path is not a file.
        """
        self.video_path = Path(video_path).resolve()

        if not self.video_path.is_file():
            raise FileNotFoundError(self.video_path)

    def get_metadata(self):
        """Return metadata reported by the first video stream.

        Returns:
            dict: Source filename, width and height in pixels, average FPS,
                reported frame count, stream duration in seconds, and codec.
                FPS, frame count, or duration may be None when unavailable.

        The frame count is container metadata, not a verified decode count.
        """

        with av.open(str(self.video_path)) as container:
            # Use the first video stream; audio and other streams are not processed.
            if not container.streams.video:
                raise ValueError("Input has no video stream")
            stream = container.streams.video[0]
            if stream.width <= 0 or stream.height <= 0:
                raise ValueError("Invalid source video dimensions")

            return {
                "source_video": self.video_path.name,
                "width": stream.width,
                "height": stream.height,
                "fps": (
                    float(stream.average_rate)
                    if stream.average_rate else None
                ),
                "total_frames": stream.frames or None,
                "duration_seconds": (
                    float(stream.duration * stream.time_base)
                    if stream.duration is not None
                    else None
                ),
                "codec": stream.codec_context.name
            }

    def frames(self, start_time=0.0, end_time=None, *, native=False):
        """Yield decoded frames in the half-open interval [start_time, end_time).

        Args:
            start_time (float): Inclusive start in source-relative seconds.
            end_time (float or None): Exclusive end in seconds; None reads
                until the end of the stream.
            native (bool): Return the decoded PyAV frame under "frame" instead
                of converting it to a BGR "image" for inference.

        Yields:
            dict: Zero-based source frame_id, timestamp in seconds, and image
                as a BGR24 NumPy array or the native frame.

        Raises:
            ValueError: If the interval is invalid or a decoded frame has no
                timestamp, timestamps decrease, or decoded dimensions change.

        Decoding starts at the beginning, even for a later start_time, to keep
        frame IDs and the timestamp origin consistent across intervals.
        """

        if not math.isfinite(start_time) or start_time < 0:
            raise ValueError("start_time must be non-negative")

        if end_time is not None and (not math.isfinite(end_time) or end_time <= start_time):
            raise ValueError("end_time must exceed start_time")

        with av.open(str(self.video_path)) as container:
            if not container.streams.video:
                raise ValueError("Input has no video stream")
            stream = container.streams.video[0]
            expected_size = (stream.width, stream.height)
            if min(expected_size) <= 0:
                raise ValueError("Invalid source video dimensions")
            first_timestamp = None
            previous_timestamp = None

            for frame_id, frame in enumerate(
                container.decode(video=0)
            ):
                if frame.time is None or not math.isfinite(frame.time):
                    raise ValueError(
                        f"Missing or invalid timestamp at frame {frame_id}"
                    )

                # Use presentation timestamps rather than frame_id / FPS to preserve
                # variable-frame-rate timing and nonzero stream start offsets.
                if first_timestamp is None:
                    first_timestamp = frame.time

                timestamp = frame.time - first_timestamp
                if previous_timestamp is not None and timestamp < previous_timestamp:
                    raise ValueError(f"Non-monotonic timestamp at frame {frame_id}")
                previous_timestamp = timestamp
                # A source may have any fixed resolution, but all downstream
                # caches share one pixel coordinate system per video segment.
                if (frame.width, frame.height) != expected_size:
                    raise ValueError(f"Changing frame dimensions at frame {frame_id}; "
                                     "use a fixed-resolution segment or preprocess it")

                # Filter after enumeration so a time window never renumbers frames.
                if timestamp < start_time:
                    continue

                if end_time is not None and timestamp >= end_time:
                    break

                # Convert only the frames that will actually be consumed.
                record = {"frame_id": frame_id, "timestamp": timestamp}
                if native:
                    record["frame"] = frame
                else:
                    record["image"] = bgr_image(frame)
                yield record
