from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from edgeout.portable import _person_matte, segment
from edgeout.process import reader


class PersonMatteTests(unittest.TestCase):
    def test_selects_confident_people_and_preserves_soft_edges(self):
        image = np.zeros((40, 80, 3), np.uint8)
        scores = np.full((4, 91), -8, np.float32)
        scores[:, 1] = (4, 4, 4, -2)
        scores[2, 62] = 6
        masks = np.full((4, 4, 8), -8, np.float32)
        masks[0, :, 1:2] = 8
        masks[1, :, 3:4] = 8
        masks[2, :, 5:6] = 8
        masks[3, :, 6:] = 8
        with patch("edgeout.portable.predict_instances", return_value=(scores, masks)):
            alpha = _person_matte(image, object())
        self.assertEqual(alpha.shape, image.shape[:2])
        self.assertEqual(alpha[20, 15], 255)
        self.assertEqual(alpha[20, 35], 255)
        self.assertFalse(alpha[:, 45:].any())
        self.assertTrue(((alpha > 0) & (alpha < 255)).any())

    def test_empty_detections_make_a_transparent_matte(self):
        bgr = np.zeros((4, 8, 3), np.uint8)
        scores = np.full((1, 91), -8, np.float32)
        masks = np.ones((1, 4, 8), np.float32)
        with patch("edgeout.portable.predict_instances", return_value=(scores, masks)):
            self.assertFalse(_person_matte(bgr, object()).any())


@unittest.skipUnless(all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")), "FFmpeg is required.")
class PortableIntegrationTests(unittest.TestCase):
    def test_odd_size_mask_keeps_frame_order_across_a_hard_cut(self):
        width, height = 193, 145
        with TemporaryDirectory() as directory:
            temp = Path(directory)
            source = temp / "source.mkv"
            data = b"".join(bytes([value]) * width * height for value in (80, 80, 200, 200))
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                    "-s", f"{width}x{height}", "-framerate", "24", "-i", "-", "-c:v", "ffv1", source,
                ],
                input=data,
                check=True,
            )
            opaque = np.full((height, width), 255, np.uint8)
            clear = np.zeros_like(opaque)
            network = object()
            with (
                patch("edgeout.portable.load_network", return_value=network),
                patch("edgeout.portable._person_matte", side_effect=[opaque, opaque, clear, clear]),
                patch("edgeout.seats.analyse", return_value=None) as analyse,
            ):
                result, count = segment(source, temp, width, height, "24", temp / "model", keep_seat=True)
            self.assertEqual(count, 4)
            self.assertEqual(result.parent, temp.resolve())
            self.assertEqual([call.args[1:] for call in analyse.call_args_list], [(network, None)] * 2)
            with reader(result, width, height) as masks:
                self.assertEqual([int(alpha[40, 40]) for alpha in masks], [255, 255, 0, 0])
