# Using Video Edge Out

Run commands from an activated virtual environment. Install from this checkout with `python -m pip install .`. The `python -m edgeout` and `edgeout` entry points accept the same arguments. There is no background service.

- For ordinary SDR footage on macOS, run `edgeout cut "input.mp4" -o "cutout.mov"`. Add `--seat-model /path/to/seat.onnx` only when the supporting chair or sofa belongs in the scene and the documented model is available.
- On Windows, use `edgeout cut "input.mp4" --portable-model models/seat.onnx --keep-seat -o "cutout.mov"`. Omit `--keep-seat` for people only. The portable path uses the verified RF-DETR file for people and has no Apple pose check.
- For desktop use, keep the full ZIP folder together. The Mac and Windows launchers set up their own environment and ask before downloading. For JSON automation use the CLI directly.
- For straight-alpha footage from another editor, run `edgeout refine "input.mov" -o "clean.mov"`. Avoid stacking passes.
- Use a fresh output path. Both commands emit a JSON object with the absolute `output` path on success. Treat nonzero exit status as failure. Diagnostics go to stderr. Use argument arrays when invoking from code.
- Run `edgeout review "cutout.mov"`. Read `peaks` as review suggestions. The coordinates are fractions from the top left. Check the frame before and after each peak, a fast gesture and at least one unflagged section. Compare over both pale and dark backgrounds. Do not optimize for a zero score by erasing details.
- Check the output with `ffprobe -v error -show_streams -of json "cutout.mov"`. Verify dimensions after rotation, rate, duration, ProRes 4444, an alpha-bearing pixel format, and expected audio. Inspect the actual alpha and composite too.
- Keep user footage, frames, masks, reports, weights, paths and file hashes private. Transparent pixels can retain the original background. Use generated material for public examples. Never commit working media or credentials.

## Development

The package lives in `edgeout/`. The portable array API is in `refine.py`. The file boundary is in `media.py`, and `vision.py` builds the bundled Swift sources for Mac cuts. See `docs/quality.md` for filter decisions. Run `python -m unittest discover -s tests -v` and check any skips. For packaging changes install into a clean environment and run a short cut outside the checkout. Never rely on compiled helpers from a developer machine.
