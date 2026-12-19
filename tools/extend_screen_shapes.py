"""Extend screen_shapes.npz with canonical WorldChess, B&W, Lichess and Chess.com styles.

Preserves all existing piece sets intact and appends high-contrast geometric,
WorldChess/FIDE, Newspaper/outline B&W and flat silhouettes rendered across
solid, pure-white, subtle-gray, dark, and horizontal/vertical/diagonal hatched boards.
"""

from pathlib import Path

import chess
import numpy as np
from PIL import Image, ImageDraw

from chess_analyzer.screen_shapes import LABELS, features

NPZ_PATH = Path(__file__).resolve().parents[1] / "chess_analyzer" / "screen_shapes.npz"


def _draw_piece(style: str, piece: chess.Piece, size: int = 128) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    s = size / 100.0
    is_w = piece.color == chess.WHITE

    if style == "worldchess_fide":
        fill = (246, 246, 244, 255) if is_w else (26, 26, 28, 255)
        edge = (22, 22, 24, 255) if is_w else (225, 225, 225, 255)
        detail = (50, 50, 54, 255) if is_w else (210, 210, 210, 255)
        w = max(2, round(3.2 * s))
    elif style == "worldchess_bw":
        fill = (255, 255, 255, 255) if is_w else (18, 18, 18, 255)
        edge = (15, 15, 15, 255)
        detail = (30, 30, 30, 255) if is_w else (240, 240, 240, 255)
        w = max(2, round(3.6 * s))
    elif style == "newspaper_bw":
        fill = (252, 252, 252, 255) if is_w else (42, 42, 42, 255)
        edge = (12, 12, 12, 255)
        detail = (18, 18, 18, 255) if is_w else (238, 238, 238, 255)
        w = max(2, round(4.2 * s))
    elif style == "neo_flat":
        fill = (248, 248, 246, 255) if is_w else (58, 56, 54, 255)
        edge = (45, 43, 41, 255) if is_w else (30, 28, 27, 255)
        detail = (95, 92, 88, 255) if is_w else (195, 192, 188, 255)
        w = max(2, round(2.4 * s))
    elif style == "lichess_outline":
        fill = (254, 254, 254, 255) if is_w else (20, 20, 20, 255)
        edge = (16, 16, 16, 255)
        detail = (28, 28, 28, 255) if is_w else (235, 235, 235, 255)
        w = max(2, round(3.8 * s))
    else:  # lichess_geo
        fill = (242, 242, 240, 255) if is_w else (34, 34, 38, 255)
        edge = (24, 24, 28, 255) if is_w else (210, 210, 215, 255)
        detail = (65, 65, 70, 255) if is_w else (205, 205, 210, 255)
        w = max(2, round(2.6 * s))

    def pt(coords):
        return [(x * s, y * s) for x, y in coords]

    def box(x1, y1, x2, y2):
        return (x1 * s, y1 * s, x2 * s, y2 * s)

    slim = style in ("worldchess_fide", "worldchess_bw", "lichess_geo")
    pt_type = piece.piece_type

    if pt_type == chess.PAWN:
        r = 14 if slim else 16
        draw.polygon(pt([(30, 84), (70, 84), (62, 62), (56, 46), (44, 46), (38, 62)]), fill=fill, outline=edge, width=w)
        draw.ellipse(box(50 - r, 21, 50 + r, 21 + 2 * r), fill=fill, outline=edge, width=w)
        draw.rounded_rectangle(box(24, 78, 76, 90), radius=4 * s, fill=fill, outline=edge, width=w)
        draw.line(pt([(38, 56), (62, 56)]), fill=detail, width=max(1, w - 1))
    elif pt_type == chess.ROOK:
        if slim:
            draw.polygon(pt([(26, 16), (36, 16), (36, 27), (45, 27), (45, 16), (55, 16), (55, 27),
                             (64, 27), (64, 16), (74, 16), (74, 36), (65, 42), (69, 78), (31, 78),
                             (35, 42), (26, 36)]), fill=fill, outline=edge, width=w)
        else:
            draw.polygon(pt([(22, 16), (35, 16), (35, 27), (44, 27), (44, 16), (56, 16), (56, 27),
                             (65, 27), (65, 16), (78, 16), (76, 38), (67, 43), (72, 78), (28, 78),
                             (33, 43), (24, 38)]), fill=fill, outline=edge, width=w)
        draw.line(pt([(29, 40), (71, 40)]), fill=detail, width=max(1, w - 1))
        draw.rounded_rectangle(box(21, 76, 79, 90), radius=4 * s, fill=fill, outline=edge, width=w)
    elif pt_type == chess.KNIGHT:
        draw.polygon(pt([(27, 80), (74, 80), (73, 52), (67, 31), (56, 18), (47, 13), (45, 22),
                         (32, 26), (22, 41), (24, 52), (34, 50), (43, 44), (44, 54), (31, 67)]),
                     fill=fill, outline=edge, width=w)
        draw.ellipse(box(37, 29, 43, 35), fill=detail)
        draw.line(pt([(56, 28), (64, 48), (62, 68)]), fill=detail, width=max(1, w - 1))
        draw.rounded_rectangle(box(21, 77, 79, 90), radius=4 * s, fill=fill, outline=edge, width=w)
    elif pt_type == chess.BISHOP:
        draw.polygon(pt([(30, 78), (70, 78), (65, 58), (70, 44), (50, 17), (30, 44), (35, 58)]),
                     fill=fill, outline=edge, width=w)
        draw.ellipse(box(43, 9, 57, 23), fill=fill, outline=edge, width=w)
        draw.line(pt([(50, 32), (62, 44)]), fill=detail, width=max(2, w))
        draw.line(pt([(37, 61), (63, 61)]), fill=detail, width=max(1, w - 1))
        draw.rounded_rectangle(box(21, 76, 79, 90), radius=4 * s, fill=fill, outline=edge, width=w)
    elif pt_type == chess.QUEEN:
        draw.polygon(pt([(25, 78), (75, 78), (85, 31), (66, 51), (64, 22), (50, 46),
                         (36, 22), (34, 51), (15, 31)]), fill=fill, outline=edge, width=w)
        for cx, cy in ((15, 27), (35, 18), (50, 14), (65, 18), (85, 27)):
            draw.ellipse(box(cx - 5, cy - 5, cx + 5, cy + 5), fill=fill, outline=edge, width=max(1, w - 1))
        draw.line(pt([(30, 64), (70, 64)]), fill=detail, width=max(1, w - 1))
        draw.rounded_rectangle(box(20, 76, 80, 90), radius=4 * s, fill=fill, outline=edge, width=w)
    elif pt_type == chess.KING:
        draw.polygon(pt([(45, 7), (55, 7), (55, 14), (63, 14), (63, 22), (55, 22), (55, 32),
                         (45, 32), (45, 22), (37, 22), (37, 14), (45, 14)]), fill=fill, outline=edge, width=max(1, w - 1))
        draw.polygon(pt([(27, 78), (73, 78), (85, 49), (80, 34), (65, 30), (50, 39),
                         (35, 30), (20, 34), (15, 49)]), fill=fill, outline=edge, width=w)
        draw.line(pt([(50, 39), (50, 68)]), fill=detail, width=max(1, w - 1))
        draw.line(pt([(30, 64), (70, 64)]), fill=detail, width=max(1, w - 1))
        draw.rounded_rectangle(box(20, 76, 80, 90), radius=4 * s, fill=fill, outline=edge, width=w)
    return img


def _measure_style(style: str):
    pieces = chess.Board().piece_map()
    tiles = {p: _draw_piece(style, p, 128) for p in LABELS}
    bank = {key: [[] for _ in LABELS] for key in ("profiles", "smooth")}

    backgrounds = [
        Image.new("RGB", (576, 576), (v, v, v))
        for v in (22, 64, 108, 152, 196, 228, 246, 255)
    ]
    y, x = np.indices((576, 576))
    # Diagonal hatching (Newspaper B&W)
    for pitch in (9, 13):
        gray = np.where(((x % 72 - y % 72) % pitch) < pitch * 0.34, 76, 238)
        backgrounds.append(Image.fromarray(gray.astype(np.uint8)).convert("RGB"))

    for background in backgrounds:
        for size in (64, 72):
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


def extend_bank(output: Path = NPZ_PATH) -> int:
    with np.load(output, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    if int(data.get("canonical_ext_v1", np.array(0))) == 1:
        print(f"screen_shapes.npz already extended ({data['profiles'].shape[0]} styles).")
        return int(data["profiles"].shape[0])

    styles = ("worldchess_fide", "worldchess_bw", "newspaper_bw", "neo_flat", "lichess_outline", "lichess_geo")
    measured = [_measure_style(s) for s in styles]
    for key in ("profiles", "smooth"):
        extra = np.asarray([sample[key] for sample in measured])
        extra_i8 = (extra * 255).round().clip(-128, 127).astype(np.int8)
        data[key] = np.concatenate([data[key], extra_i8], axis=0)
    data["canonical_ext_v1"] = np.array(1, dtype=np.int8)
    np.savez_compressed(output, **data)
    count = int(data["profiles"].shape[0])
    print(f"Extended screen_shapes.npz -> {count} styles ({output.stat().st_size / 1024:.0f} KB).")
    return count


if __name__ == "__main__":
    extend_bank()
