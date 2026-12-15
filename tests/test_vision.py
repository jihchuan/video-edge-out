import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from edgeout.matte import Stabilizer
from edgeout.process import find_cuts, reader
from edgeout.steady import Steady
from edgeout.vision import _compile, segment


class ShotTests(unittest.TestCase):
    def test_consecutive_hard_cuts_keep_single_frame_shots(self):
        self.assertEqual(find_cuts([0, 58, 42, 1, 64]), [0, 1, 2, 4, 5])
        self.assertEqual(find_cuts([0, 1, 8, 10]), [0, 4])
        self.assertEqual(find_cuts([0, 1, 8, 21, 3, 1]), [0, 3, 6])

    def test_short_shots_preserve_order_and_do_not_share_masks(self):
        width, height = 64, 64
        stabilizer = Stabilizer(width, height)
        source = np.full((height, width, 3), 126, np.uint8)
        outputs = []
        for start, count, opacity in ((0, 1, 0), (1, 2, 255), (3, 5, 0), (8, 1, 255)):
            matte = np.full((height, width), opacity, np.uint8)
            frames = (stabilizer.frame(i, source, matte) for i in range(start, start + count))
            outputs.extend((i, int(mask[32, 32])) for i, mask in stabilizer.pass_shot(frames))
        self.assertEqual(outputs, list(enumerate([0, 255, 255, 0, 0, 0, 0, 0, 255])))

    def test_steady_removes_a_two_frame_opacity_dropout(self):
        width, height = 32, 24
        steady = Steady(width, height)
        source = np.full((height, width, 3), 126, np.uint8)
        opaque = np.full((height, width), 255, np.uint8)
        transparent = np.zeros_like(opaque)
        masks = [opaque] * 14 + [transparent] * 2 + [opaque] * 14
        frames = (steady.frame(index, source, mask) for index, mask in enumerate(masks))
        results = list(steady.shot(frames))
        self.assertEqual([index for index, _ in results], list(range(30)))
        self.assertGreaterEqual(min(int(mask[12, 16]) for _, mask in results), 245)

    def test_mac_requirement_has_actionable_error(self):
        with patch("edgeout.vision.sys.platform", "linux"), self.assertRaisesRegex(RuntimeError, "macOS 14"):
            segment(Path("source.mkv"), Path("."), 64, 64, "24", None)


@unittest.skipUnless(
    sys.platform == "darwin" and all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe", "xcrun")),
    "The integration tests require macOS, FFmpeg and Apple's developer tools.",
)
class VisionIntegrationTests(unittest.TestCase):
    def test_synthetic_video_produces_a_decodable_gray_ffv1_mask(self):
        width, height = 193, 145
        opacity = (0, 192, 192, 48, 255)
        with TemporaryDirectory() as directory:
            temp = Path(directory)
            source = temp / "source.mkv"
            data = b"".join(bytes([value]) * width * height for value in opacity)
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                    "-s", f"{width}x{height}", "-framerate", "24", "-i", "-",
                    "-c:v", "ffv1", source,
                ],
                input=data,
                check=True,
            )
            result, frames = segment(source, temp, width, height, "24", None)
            self.assertEqual(frames, len(opacity))
            self.assertEqual(result.parent, temp.resolve())
            metadata = subprocess.check_output(
                [
                    "ffprobe", "-v", "error", "-show_entries",
                    "stream=codec_name,pix_fmt,width,height,r_frame_rate", "-of", "json", result,
                ]
            )
            self.assertEqual(
                json.loads(metadata)["streams"],
                [{"codec_name": "ffv1", "width": width, "height": height, "pix_fmt": "gray", "r_frame_rate": "24/1"}],
            )
            with reader(result, width, height) as masks:
                self.assertEqual([mask.shape for mask in masks], [(height, width)] * frames)

    def test_pose_helper_returns_one_vote_per_input_frame(self):
        width, height = 192, 144
        with TemporaryDirectory() as directory:
            pose = _compile("SeatPose", Path(directory))
            data = bytes(width * height * 4 * 2)
            votes = subprocess.check_output([pose, str(width), str(height)], input=data)
            self.assertEqual(votes.split(), [b"0", b"0"])


class SeatTests(unittest.TestCase):
    def test_support_requires_contact(self):
        from edgeout.seats import _person_geometry, _supports_person
        alpha = np.zeros((280, 400), np.uint8)
        alpha[10:250, 130:270] = 255
        core = _person_geometry(alpha)
        far, near = np.zeros_like(alpha), np.zeros_like(alpha)
        far[65:145, 10:90] = 255
        near[65:145, 51:131] = 255
        self.assertFalse(_supports_person(far, core, 62, .8))
        self.assertTrue(_supports_person(near, core, 62, .8))

    def test_upright_pose_vetoes_seat(self):
        from edgeout.seats import _Candidate, _has_upright_pose
        frames = {i: (np.zeros((32, 32, 3), np.uint8), None) for i in range(3)}
        track = [_Candidate(i, 62, .9, np.zeros((32,32), np.uint8)) for i in frames]
        with patch("edgeout.seats.subprocess.run") as detect:
            detect.return_value.stdout = b"1 1 0"
            self.assertTrue(_has_upright_pose(track, frames, "pose"))
            detect.return_value.stdout = b"0 0 1"
            self.assertFalse(_has_upright_pose(track, frames, "pose"))


if __name__ == "__main__":
    unittest.main()
