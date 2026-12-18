"""Stage 1 pixel and timing checks without model inference or local recordings."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import av
import numpy as np

from tracker_pipeline.stage1.shot_extractor import ShotExtractor
from tracker_pipeline.stage1.video_processor import VideoProcessor, bgr_image


class Stage1VideoTests(TestCase):
    def test_limited_range_conversion(self):
        # Each chroma sample covers two columns and two rows.
        samples = np.array([[16, 235, 128, 80], [17, 234, 150, 90],
                            [128, 90, 128, 200]], dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(samples, format="yuv420p")
        frame.color_range = 1
        for matrix, expected in (
            (1, [[[50, 100, 255], [0, 44, 204]], [[76, 126, 255], [6, 56, 215]]]),
            (6, [[[53, 86, 245], [0, 30, 189]], [[79, 112, 255], [9, 42, 201]]]),
        ):
            with self.subTest(matrix=matrix):
                frame.colorspace = matrix
                image = bgr_image(frame)
                np.testing.assert_array_equal(image[0, :2], [[0, 0, 0], [255, 255, 255]])
                np.testing.assert_array_equal(image[:, 2:], expected)

    def test_overlapping_clips_preserve_yuv_and_relative_timing(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "practice.mp4"
            dest = Path(tmp) / "clips"
            rng = np.random.default_rng(42)
            with av.open(str(source), "w") as container:
                stream = container.add_stream("libx264", rate=30)
                stream.width, stream.height = 96, 64
                stream.pix_fmt = "yuv420p"
                stream.codec_context.colorspace = 1
                stream.codec_context.color_range = 1
                stream.codec_context.max_b_frames = 0
                for pts in (0, 1, 3, 6, 7, 8):
                    pixels = rng.integers(0, 256, (96, 96), dtype=np.uint8)
                    frame = av.VideoFrame.from_ndarray(pixels, format="yuv420p")
                    frame.pts, frame.time_base = pts, Fraction(1, 30)
                    container.mux(stream.encode(frame))
                container.mux(stream.encode())

            video = VideoProcessor(source)
            meta = video.get_metadata()
            frames = list(video.frames(native=True))
            tracked = [dict(frame_id=f["frame_id"], timestamp=f["timestamp"],
                            person=None, hoop=None, ball=None) for f in frames]
            candidates = [dict(event_id=i, clip_start_time=t, clip_end_time=t + 0.21,
                               peak_time=0.12, source="fixture")
                          for i, t in enumerate((0, 0.05), 1)]
            result = ShotExtractor().process_video(
                source, dict(metadata=meta, frames=tracked),
                dict(metadata=meta, candidates=candidates), dest)
            self.assertEqual(result["configuration"]["crf"], 0)
            for shot, expected in zip(result["shots"], (frames[:4], frames[2:5]), strict=True):
                with av.open(str(dest / shot["clip_path"])) as clip:
                    for actual, original in zip(clip.decode(video=0), expected, strict=True):
                        self.assertAlmostEqual(actual.time, original["timestamp"] - expected[0]["timestamp"],
                                               delta=2e-6)
                        self.assertEqual((actual.colorspace, actual.color_range), (1, 1))
                        np.testing.assert_array_equal(actual.to_ndarray(), original["frame"].to_ndarray())
