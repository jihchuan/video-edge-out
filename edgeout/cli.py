"""Command line entry point. Machine-readable results go to stdout."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2 as cv

from . import cutout, refine_movie, review


def main(argv=None):
    parser = argparse.ArgumentParser(prog="edgeout", description="Create or stabilize a video cutout locally.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("cut", "Cut out people with Apple Vision on macOS (package requires macOS 15+ on Apple Silicon)."),
        ("refine", "Reduce flicker in a straight-alpha movie."),
        ("review", "Report suspected one-frame flashes in YUVA video as JSON."),
    ):
        sub = commands.add_parser(name, help=help_text, description=help_text)
        sub.add_argument("video", type=Path, help="Local SDR input file.")
        if name != "review":
            sub.add_argument("-o", "--output", type=Path, required=True, help="New .mov output. Never overwritten.")
        if name == "cut":
            sub.add_argument("--seat-model", type=Path, help="Include a supporting chair or sofa using the documented ONNX model.")
    args = parser.parse_args(argv)
    cv.setNumThreads(3)
    try:
        if args.command == "review":
            result = review(args.video)
        elif args.command == "cut":
            result = {"output": str(cutout(args.video, args.output, seat_model=args.seat_model))}
        else:
            result = {"output": str(refine_movie(args.video, args.output))}
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, cv.error) as error:
        print(f"edgeout: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
