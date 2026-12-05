"""Phase 1: decode source video and preserve frame timing.

The first video stream is read sequentially. Frame IDs refer to the full
source segment, while timestamps are measured in seconds relative to its
first decoded frame. Images are yielded as BGR arrays for downstream inference.
"""


import math
from pathlib import Path

import av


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

    def frames(self, start_time=0.0, end_time=None):
        """Yield decoded frames in the half-open interval [start_time, end_time).

        Args:
            start_time (float): Inclusive start in source-relative seconds.
            end_time (float or None): Exclusive end in seconds; None reads
                until the end of the stream.

        Yields:
            dict: Zero-based source frame_id, timestamp in seconds, and image
                as a BGR24 NumPy array with shape (height, width, 3).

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
                yield {
                    "frame_id": frame_id,
                    "timestamp": timestamp,
                    "image": frame.to_ndarray(format="bgr24")
                }
