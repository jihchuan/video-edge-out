"""Command line entry point. Machine-readable results go to stdout."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2 as cv

from . import cutout, cutout_portable, refine_movie, review


def main(argv=None):
    parser = argparse.ArgumentParser(prog="edgeout", description="Create or stabilize a video cutout locally.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("cut", "Cut out people with Apple Vision on Mac or --portable-model on CPU."),
        ("refine", "Reduce flicker in a straight-alpha movie."),
        ("review", "Report suspected one-frame flashes in YUVA video as JSON."),
    ):
        sub = commands.add_parser(name, help=help_text, description=help_text)
        sub.add_argument("video", type=Path, help="Local SDR input file.")
        if name != "review":
            sub.add_argument("-o", "--output", type=Path, required=True, help="New .mov output. Never overwritten.")
        if name == "cut":
            models = sub.add_mutually_exclusive_group()
            models.add_argument("--seat-model", type=Path, help="Check for seating alongside Apple Vision on Mac.")
            models.add_argument("--portable-model", type=Path, help="Use RF-DETR Seg Nano for people without Apple Vision.")
            sub.add_argument("--keep-seat", action="store_true", help="Check for seating with --portable-model.")
    args = parser.parse_args(argv)
    cv.setNumThreads(3)
    try:
        if args.command == "review":
            result = review(args.video)
        elif args.command == "refine":
            result = {"output": str(refine_movie(args.video, args.output))}
        elif args.portable_model:
            path = cutout_portable(args.video, args.output, args.portable_model, keep_seat=args.keep_seat)
            result = {"output": str(path)}
        elif args.keep_seat:
            parser.error("--keep-seat requires --portable-model. For Apple Vision use --seat-model PATH.")
        elif sys.platform != "darwin":
            parser.error("This platform needs --portable-model PATH. See the RF-DETR download in the README.")
        else:
            result = {"output": str(cutout(args.video, args.output, seat_model=args.seat_model))}
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, cv.error) as error:
        print(f"edgeout: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
