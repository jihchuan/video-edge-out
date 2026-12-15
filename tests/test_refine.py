from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

import cv2 as cv
import numpy as np

from edgeout import refine_movie, review, stabilize
from edgeout.boundary import trim_spill
from edgeout.media import _seat_model


class StabilizeTests(unittest.TestCase):
    def setUp(self):
        self.bgr = np.full((96, 160, 3), 120, np.uint8)
        self.black = np.zeros(self.bgr.shape[:2], np.uint8)
        self.white = 255 - self.black

    def test_both_polarities_one_and_two_frames(self):
        for clean, glitch in ((self.white, self.black), (self.black, self.white)):
            for n in (1, 2):
                masks = [clean] * 4 + [glitch] * n + [clean] * 4
                actual = list(stabilize((self.bgr, a) for a in masks))
                self.assertEqual(len(actual), len(masks))
                for alpha in actual:
                    np.testing.assert_array_equal(alpha, clean)

    def test_one_frame_hand_has_separate_colour_at_similar_luma(self):
        hand = self.bgr.copy()
        hand[32:70, 55:78] = (55, 118, 149)
        key = self.black.copy()
        key[32:70, 55:78] = 255
        idle = (self.bgr, self.black)
        frames = [idle] * 4 + [(hand, key)] + [idle] * 4
        for (_, expected), actual in zip(frames, stabilize(frames), strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_motion_leaves_no_trail(self):
        frames = []
        for x in range(7, 149, 23):
            bgr, alpha = self.bgr.copy(), self.black.copy()
            bgr[12:80, x:x+7] = (140, 65, 190)
            alpha[12:80, x:x+7] = 255
            frames.append((bgr, alpha))
        for (_, expected), actual in zip(frames, stabilize(frames), strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_alternating_mask_is_not_just_inverted(self):
        output = list(stabilize((self.bgr, a) for a in [self.white, self.black] * 6))
        levels = [int(a[48, 80]) for a in output[2:-2]]
        self.assertLess(max(levels) - min(levels), 20)

    def test_constant_fine_detail_and_reused_input_buffers(self):
        pattern = self.black.copy()
        pattern[:, 1::4] = 87
        def frames():
            for level in [120, 220, 120]:
                self.bgr[:] = level
                self.black[:] = pattern if level == 120 else self.white
                yield self.bgr, self.black
        output = list(stabilize(frames()))
        for actual, expected in zip(output, [pattern, self.white, pattern], strict=True):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(list(stabilize([])), [])

    def test_validates_data(self):
        for invalid in (self.black.astype(float), self.black.T, self.bgr):
            with self.assertRaises(ValueError):
                list(stabilize([(self.bgr, invalid)]))

    def test_spill_only_shrinks_unambiguous_background(self):
        self.bgr[:, :80] = 15
        self.bgr[:, 80:] = 225
        self.black[:, 80:] = 255
        self.black[:, 79:81] = 120
        fixed = trim_spill(self.bgr, self.black)
        self.assertLess(int(fixed[42, 79]), 20)
        self.assertEqual(int(fixed[42, 80]), 120)
        self.assertTrue(np.all(fixed[:, 81:] == 255))
        np.testing.assert_array_equal(trim_spill(self.bgr * 0, self.black), self.black)

    def test_refuse_unrecognized_model_file(self):
        with TemporaryDirectory() as directory:
            model = Path(directory, "weights.onnx")
            model.write_bytes(b"wrong weights")
            with self.assertRaisesRegex(ValueError, "checksum"):
                _seat_model(model)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required")
class MovieTest(unittest.TestCase):
    def test_alpha_range_timing_audio_and_no_overwrite(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            movie, output = root / "test input.mov", root / "result.mov"
            frames = np.full((9, 96, 160, 4), 125, np.uint8)
            frames[:, :, :80, 3] = 0
            frames[:, :, 80:, 3] = 255
            frames[4, 10:70, 90:130, 3] = 0
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
                "-s", "160x96", "-framerate", "30000/1001", "-i", "-",
                "-f", "lavfi", "-i", "sine=duration=0.3", "-c:v", "prores_ks",
                "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-c:a", "pcm_s16le", movie,
            ], input=frames.tobytes(), check=True)
            self.assertGreater(review(movie)["spikes"], 2000)
            self.assertEqual(refine_movie(movie, output), output)
            report = review(output)
            self.assertEqual((report["frames"], report["spikes"], report["fps"]), (9, 0, "30000/1001"))
            raw = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", output, "-vf", "alphaextract,scale=in_range=full:out_range=full",
                "-pix_fmt", "gray", "-f", "rawvideo", "-",
            ])
            alpha = np.frombuffer(raw, np.uint8).reshape(9, 96, 160)
            self.assertLessEqual(alpha[:, :, :80].max(), 1)
            self.assertGreaterEqual(alpha[:, :, 80:].min(), 254)
            def audio(path):
                return subprocess.check_output([
                    "ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-c:a", "copy",
                    "-f", "hash", "-",
                ])
            self.assertEqual(audio(movie), audio(output))
            with self.assertRaises(FileExistsError):
                refine_movie(movie, output)
            self.assertEqual(sorted(root.iterdir()), sorted([movie, output]))
