
from pathlib import Path

import av


class VideoProcessor:

    def __init__(self, video_path):
        self.video_path = Path(video_path).resolve()

        if not self.video_path.is_file():
            raise FileNotFoundError(self.video_path)

    def get_metadata(self):
        """Return video stream metadata."""

        with av.open(str(self.video_path)) as container:
            stream = container.streams.video[0]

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
        """Yield frames within the selected time interval."""

        if start_time < 0:
            raise ValueError("start_time must be non-negative")

        if end_time is not None and end_time <= start_time:
            raise ValueError("end_time must exceed start_time")

        with av.open(str(self.video_path)) as container:
            first_timestamp = None

            for frame_id, frame in enumerate(
                container.decode(video=0)
            ):
                if frame.time is None:
                    raise ValueError(
                        f"Missing timestamp at frame {frame_id}"
                    )

                if first_timestamp is None:
                    first_timestamp = frame.time

                timestamp = frame.time - first_timestamp

                if timestamp < start_time:
                    continue

                if end_time is not None and timestamp >= end_time:
                    break

                yield {
                    "frame_id": frame_id,
                    "timestamp": timestamp,
                    "image": frame.to_ndarray(format="bgr24")
                }
