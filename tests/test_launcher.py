from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from edgeout.cli import main
import launch


class LauncherTests(unittest.TestCase):
    def test_cancel_before_any_setup(self):
        with (patch("sys.argv", ["launch.py"]), patch("launch.choose_video", return_value=""),
              patch("launch.subprocess.run") as start):
            self.assertEqual(launch.launch(), 0)
            start.assert_not_called()

    def test_preserve_previous_movies(self):
        with TemporaryDirectory() as directory, patch("launch.ROOT", Path(directory)):
            source = Path("Studio 人物.mp4")
            first = launch.new_output(source, False)
            first.parent.mkdir()
            first.write_bytes(b"original")
            number_two = launch.new_output(source, False)
            self.assertEqual(number_two.name, "Studio 人物 - Transparent 2.mov")
            self.assertEqual(first.read_bytes(), b"original")

    def test_optional_model_declined_and_required_model_declined(self):
        with (TemporaryDirectory() as directory, patch("launch.ROOT", Path(directory)),
              patch("launch.ask", return_value=False), patch("launch.urlopen") as network,
              redirect_stdout(StringIO())):
            self.assertIsNone(launch.model_path(False))
            with self.assertRaisesRegex(SystemExit, "needs the model"):
                launch.model_path(True)
            network.assert_not_called()

    def test_corrupt_download_never_becomes_the_cached_model(self):
        with (TemporaryDirectory() as directory, patch("launch.ROOT", Path(directory)),
              patch("launch.ask", return_value=True), patch("launch.urlopen", return_value=BytesIO(b"bad")),
              redirect_stdout(StringIO())):
            with self.assertRaisesRegex(ValueError, "checksum"):
                launch.model_path(True)
            self.assertEqual(list((Path(directory) / "models").iterdir()), [])

    def test_refine_does_not_touch_any_model(self):
        with (TemporaryDirectory() as directory, patch("launch.ROOT", Path(directory)),
              patch("launch.model_path") as download, patch("edgeout.cli.main", return_value=0) as cli,
              redirect_stdout(StringIO())):
            source = Path(directory) / "video.mov"
            source.touch()
            args = launch.argparse.Namespace(video=str(source), refine=True, person_only=False)
            self.assertEqual(launch.run(args), 0)
            self.assertEqual(cli.call_args.args[0][0], "refine")
            download.assert_not_called()

    def test_portable_cli_is_explicit_and_does_not_use_vision(self):
        with (patch("edgeout.cli.cutout") as mac, patch("edgeout.cli.cutout_portable") as cpu,
              redirect_stdout(StringIO()), redirect_stderr(StringIO())):
            command = ["cut", "in.mp4", "-o", "out.mov", "--keep-seat"]
            with self.assertRaises(SystemExit):
                main(command)
            self.assertEqual(main([*command, "--portable-model", "seat.onnx"]), 0)
            cpu.assert_called_once_with(Path("in.mp4"), Path("out.mov"), Path("seat.onnx"), keep_seat=True)
            mac.assert_not_called()
