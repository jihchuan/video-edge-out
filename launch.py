"""Shared first-run setup and video picker for the two desktop launchers."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
MODEL_URL = (
    "https://huggingface.co/PierreMarieCurie/rf-detr-onnx/resolve/"
    "94f91976449c187be38e649863e3dadecc312437/rf-detr-seg-nano.onnx"
)


def ask(question):
    return input(question + " [y/N] ").strip().lower() in {"y", "yes"}


def install_dependencies():
    try:
        import cv2
        import numpy
    except ImportError:
        pass
    else:
        if (5, 1) <= tuple(map(int, cv2.__version__.split(".")[:2])) < (6, 0):
            return
    if not ask("Set up NumPy and OpenCV from PyPI in this folder's .edgeout-env?"):
        raise SystemExit("Setup cancelled. No movie was written.")
    with (ROOT / "pyproject.toml").open("rb") as file:
        dependencies = tomllib.load(file)["project"]["dependencies"]
    subprocess.run([
        sys.executable, "-I", "-m", "pip", "--disable-pip-version-check", "install",
        "--only-binary=:all:", *dependencies,
    ], check=True)


def choose_video():
    if sys.platform == "darwin":
        script = """
        try
            return POSIX path of (choose file with prompt "Choose an SDR video" of type {"public.movie"})
        on error number -128
            return ""
        end try
        """
        return subprocess.check_output(["/usr/bin/osascript", "-e", script], text=True).rstrip("\n")
    try:
        import tkinter as tk
        from tkinter.filedialog import askopenfilename
    except ImportError:
        return input("Paste the path to your SDR video, or press Enter to cancel. ").strip().strip('"')
    root = tk.Tk()
    root.withdraw()
    try:
        return askopenfilename(parent=root, title="Choose an SDR video")
    finally:
        root.destroy()


def model_path(required):
    from edgeout.media import _seat_model

    model = ROOT / "models" / "seat.onnx"
    if model.exists():
        return _seat_model(model)
    purpose = "The CPU cut needs this model to find people." if required else "Optional on Mac for chairs and sofas."
    print(purpose, "Your video stays on this computer.")
    if not ask("Download RF-DETR Seg Nano from Hugging Face once (123 MB)?"):
        if required:
            raise SystemExit("The portable cut needs the model. No movie was written.")
        return None
    model.parent.mkdir(exist_ok=True)
    print("Downloading and checking the model...", flush=True)
    with TemporaryDirectory(dir=model.parent) as folder:
        part = Path(folder) / "download.onnx"
        with urlopen(MODEL_URL, timeout=90) as source, part.open("xb") as target:
            shutil.copyfileobj(source, target)
        _seat_model(part)
        part.replace(model)
    return model


def new_output(src, refine):
    folder = ROOT / "Outputs"
    name = src.stem + (" - Refined" if refine else " - Transparent")
    path = folder / (name + ".mov")
    number = 2
    while path.exists() or path.is_symlink():
        path = folder / f"{name} {number}.mov"
        number += 1
    return path


def run(args):
    sys.path.insert(0, str(ROOT))
    from edgeout.cli import main

    src = Path(args.video).expanduser().resolve(strict=True)
    output = new_output(src, args.refine)
    command = ["refine" if args.refine else "cut", str(src), "-o", str(output)]
    if not args.refine:
        if sys.platform != "darwin":
            command += ["--portable-model", str(model_path(required=True))]
            if not args.person_only:
                command.append("--keep-seat")
        elif not args.person_only:
            model = model_path(required=False)
            if model:
                command += ["--seat-model", str(model)]
    print("Processing locally. Keep this window open. Long videos can take a while.", flush=True)
    status = main(command)
    if status == 0:
        print(f"Finished. Place this file above your new background.\n{output}")
    return status


def launch():
    parser = argparse.ArgumentParser(description="Create a transparent MOV in Outputs.")
    parser.add_argument("video", nargs="?", help="Leave blank to open the file picker.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--person-only", action="store_true", help="Skip the chair and sofa check.")
    modes.add_argument("--refine", action="store_true", help="Repair existing straight alpha without AI.")
    args = parser.parse_args()
    if not args.video:
        args.video = choose_video()
        if not args.video:
            return 0
    if not Path(args.video).expanduser().is_file():
        raise SystemExit("Choose a video file on this computer.")
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        raise SystemExit("Install FFmpeg with ffprobe and reopen the launcher.")
    env = ROOT / ".edgeout-env"
    if Path(sys.prefix).resolve() != env:
        python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        if not python.is_file():
            print("Creating an isolated Python environment in this folder...", flush=True)
            subprocess.run([sys.executable, "-I", "-m", "venv", env], check=True)
        flags = ["--refine"] if args.refine else ["--person-only"] if args.person_only else []
        return subprocess.call([python, "-I", "-B", __file__, *flags, "--", args.video])
    install_dependencies()
    return run(args)


if __name__ == "__main__":
    try:
        sys.exit(launch())
    except (OSError, ValueError, subprocess.CalledProcessError, EOFError, KeyboardInterrupt) as error:
        sys.exit(f"Video Edge Out stopped. {error}\nCheck the setup steps in README.md.")
