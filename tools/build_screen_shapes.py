"""Build the scanner's numeric reference bank from local transparent PNG sets.

Run python -m tools.build_screen_shapes PATH [PATH ...] --output FILE.npz.
Each directory should contain wp.png, wn.png, ... bk.png. Only aggregated
edge and luminance measurements are stored. No images are used at runtime.
"""
import argparse
from pathlib import Path

import chess
import numpy as np
from PIL import Image

from chess_analyzer.screen_shapes import LABELS, features


def measure(directory):
    pieces = chess.Board().piece_map()
    tiles = {}
    for symbol in LABELS:
        name = ("w" if symbol.color else "b") + symbol.symbol().lower() + ".png"
        with Image.open(directory / name) as image:
            tiles[symbol] = image.convert("RGBA")
    bank = {key: [[] for _ in LABELS] for key in ("profiles", "smooth")}
    backgrounds = [Image.new("RGB", (576, 576), (v,) * 3)
                   for v in (24, 62, 94, 130, 165, 196, 220, 246)]
    y, x = np.indices((576, 576))
    for pitch in (10, 13):
        gray = np.where(((x % 72 - y % 72) % pitch) < pitch * .32, 80, 235)
        backgrounds.append(Image.fromarray(gray.astype(np.uint8)).convert("RGB"))
    for background in backgrounds:
        for size in (67, 72):
            frame = background.copy()
            off = (72 - size) // 2
            for sq, piece in pieces.items():
                icon = tiles[piece].resize((size, size), Image.Resampling.LANCZOS)
                pos = (72 * (sq % 8) + off, 72 * (7 - sq // 8) + off)
                frame.paste(icon, pos, icon)
            for key, group in bank.items():
                vectors, _ = features(frame, blur=key == "smooth")
                for i, piece in enumerate(LABELS):
                    squares = [sq for sq, label in pieces.items() if label == piece]
                    group[i].append(vectors[squares].mean(axis=0))
    return bank


def build(directories, output):
    groups = [measure(path) for path in directories]
    arrays = {}
    for key in ("profiles", "smooth"):
        values = np.asarray([sample[key] for sample in groups])
        arrays[key] = (values * 255).round().clip(-128, 127).astype(np.int8)
    np.savez_compressed(output, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.directories, args.output)
