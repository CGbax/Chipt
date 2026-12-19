"""Rebuild the initiative book from the bundled games and training lines.

Run from the project directory with python -m tools.build_initiative_book.
Only the resulting position index is needed when running the application.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn

from chess_analyzer.engine import EngineSession
from chess_analyzer.initiative_book import BOOK_MOVES, BOOK_PATH, playable_score
from chess_analyzer.opening_mates import ATTACK_EXAMPLES
from chess_analyzer.sacrifice_plans import sacrifice_plan
from chess_analyzer.training import WHITE_LINES, _OPENING_BRANCHES, _REPERTOIRE


ROOT = Path(__file__).resolve().parents[1]
DEPTH = 14
THEMES = (
    ("گامبی اوانز", "اهرم d4 و فشار فیل و وزیر بر f7", (4, 14), chess.WHITE,
     "e4 e5 Nf3 Nc6 Bc4 Bc5 b4 Bxb4 c3 Ba5 d4 exd4 O-O d3 Qb3 Qf6 e5 Qg6 Re1 Nge7 Ba3 b5 Qxb5 Rb8 Qa4 Bb6 Nbd2"),
    ("گامبی اسکاتلندی", "قربانی برای باز کردن ستون e", (5, 14), chess.WHITE,
     "e4 e5 Nf3 Nc6 d4 exd4 Bc4 Nf6 O-O Nxe4 Re1 d5 Bxd5 Qxd5 Nc3 Qa5 Nxe4 Be6 Neg5 O-O-O Nxe6 fxe6 Rxe6"),
    ("حملهٔ کبد سرخ", "قربانی Nxf7 و کشاندن شاه به مرکز", (6, 12), chess.WHITE,
     "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Nxd5 Nxf7 Kxf7 Qf3+ Ke6 Nc3 Ncb4 O-O c6 d4 Kd7 Qf5+ Kc7 Qxe5+ Bd6 Qxg7+ Bd7 Bxd5"),
    ("سیسیلی دراگون", "ورود اسب به d5 و باز شدن ستون‌ها", (11, 14), chess.WHITE,
     "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6 Be3 Bg7 f3 O-O Qd2 Nc6 Bc4 Nxd4 Bxd4 Be6 Bb3 Qa5 O-O-O b5 Kb1 b4 Nd5 Bxd5 Bxd5"),
    ("سیسیلی نایدورف", "پیشنهاد اسب با Nf5 و باز کردن خط فیل", (9, 14), chess.WHITE,
     "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Bc4 e6 Bb3 b5 Bg5 Be7 Qf3 Qc7 O-O-O Bd7 Qg3 b4 Nf5 exf5 exf5 O-O Bxf6"),
    ("سیسیلی سوزین", "قربانی اسب روی e6 و جابه‌جایی فیل", (8, 14), chess.WHITE,
     "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Bc4 e6 Bb3 b5 O-O Be7 f4 O-O f5 e5 Ne6 Bxe6 fxe6 Nc6 Be3 Rc8 a3"),
    ("سیسیلی حملهٔ فیل", "پیشنهاد فیل با Bxe6 برای بازکردن ستون e", (11, 14), chess.WHITE,
     "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 Nc6 Bc4 e6 O-O Be7 Bb3 O-O Be3 Bd7 f4 Na5 Qf3 Rc8 Rae1 a6 Bxe6 fxe6"),
    ("ساختار کُل", "هدیهٔ یونانی Bxh7+ پس از e5", (9, 14), chess.WHITE,
     "d4 d5 Nf3 Nf6 e3 e6 Bd3 c5 c3 Nc6 Nbd2 Bd6 O-O O-O dxc5 Bxc5 e4 Qc7 e5 Nd7 Bxh7+ Kxh7 Ng5+ Kg6 Qg4"),
    ("گامبی وزیر پذیرفته", "مرکز پیاده‌ای و قطر باز فیل پس از e4", (3, 10), chess.WHITE,
     "d4 d5 c4 dxc4 e4 e5 Nf3 exd4 Bxc4 Nc6 O-O Be6 Bxe6 fxe6 Qb3 Qd7 Qxb7 Rb8"),
    ("گامبی وزیر · قلعهٔ بلند", "باتری وزیر و فیل و پیشروی پیادهٔ h", (8, 14), chess.WHITE,
     "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3 Nbd7 Qc2 c6 O-O-O Re8 h4 dxc4 Bxc4 b5 Bd3 Bb7 h5"),
    ("گامبی بلکمار–دیمر", "واگذاری پیاده برای ستون f و قلعهٔ بلند", (3, 10), chess.WHITE,
     "d4 d5 e4 dxe4 Nc3 Nf6 f3 exf3 Nxf3 e6 Bg5 Be7 Qd2 O-O O-O-O"),
    ("لندن تهاجمی", "گسترش فیل به d3 و اهرم h4 پس از قلعهٔ کوتاه حریف", (4, 12), chess.WHITE,
     "d4 d5 Bf4 e6 e3 Nf6 Bd3 Be7 Nd2 O-O h4 c5 c3 Nc6 Ngf3 Bd6 Ne5 Qc7 Ndf3 b6 Ng5 Bb7"),
    ("گامبی شاه · موتسیو", "قربانی اسب f3 برای حملهٔ برق‌آسا در ستون f و مرکز", (5, 14), chess.WHITE,
     "e4 e5 f4 exf4 Nf3 g5 Bc4 g4 O-O gxf3 Qxf3 Qf6 e5 Qxe5 d3 Bh6 Nc3 Ne7 Bd2 Nbc6 Rae1 Qf5 Nd5 Kd8 Bc3 Re8 Nf6"),
    ("گامبی دانمارکی", "واگذاری دو پیاده برای جفت فیل ضربدری و حملهٔ سریع", (3, 12), chess.WHITE,
     "e4 e5 d4 exd4 c3 dxc3 Bc4 cxb2 Bxb2 Nf6 Nc3 Bb4 Nge2 O-O O-O d6 Nd5 Nxd5 exd5"),
    ("گامبی اسمیت–مورا", "واگذاری پیادهٔ c برای ستون‌های باز c و d و قربانی در d5/f7", (3, 13), chess.WHITE,
     "e4 c5 d4 cxd4 c3 dxc3 Nxc3 Nc6 Nf3 d6 Bc4 e6 O-O Nf6 Qe2 a6 Rd1 Qc7 Bf4 Be7 Rac1 O-O Bb3"),
    ("گامبی وین", "اهرم تهاجمی f4 و کنترل ستون f علیه مرکز سیاه", (3, 12), chess.WHITE,
     "e4 e5 Nc3 Nf6 f4 d5 fxe5 Nxe4 Nf3 Bc5 d4 Bb4 Bd2 c5 Bb5+ Nc6 O-O O-O"),
    ("کاروکان · شاخهٔ تال", "طوفان h4–h5 و حملهٔ مستقیم به ساختار شاه حریف", (4, 13), chess.WHITE,
     "e4 c6 d4 d5 e5 Bf5 h4 h5 Bd3 Bxd3 Qxd3 e6 Bg5 Qb6 Nd2 c5 c4 Qxb2 Rb1 Qxd4 Qxd4 cxd4 Rxb7"),
    ("سیسیلی اژدها · حملهٔ یوگسلاوی", "قلعهٔ بلند و طوفان h4 با قربانی کیفیت در c3", (9, 14), chess.WHITE,
     "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6 Be3 Bg7 f3 O-O Qd2 Nc6 Bc4 Bd7 O-O-O Rc8 Bb3 Ne5 h4 h5 Bh6 Bxh6 Qxh6 Rxc3 bxc3"),
    ("سیسیلی نایدورف · حملهٔ انگلیسی", "طوفان پیاده‌ای g4–g5 و f4 پس از قلعهٔ بلند", (6, 14), chess.WHITE,
     "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be3 e5 Nb3 Be6 f3 Be7 Qd2 O-O O-O-O Nbd7 g4 b5 g5 b4 Ne2 Ne8 f4"),
    ("فرانسوی ویناور · یورش جناح شاه", "ورود وزیر به g4/h5 و فشار مستقیم به جناح شاه", (7, 14), chess.WHITE,
     "e4 e6 d4 d5 Nc3 Bb4 e5 c5 a3 Bxc3+ bxc3 Ne7 Qg4 O-O Bd3 Nbc6 Qh5 Ng6 Nf3 Qc7 Be3"),
    ("فرانسوی کلاسیک · هدیهٔ یونانی", "طوفان h4 و قربانی اسب در d5 برای ویرانی مرکز", (7, 14), chess.WHITE,
     "e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7 e5 Nfd7 h4 Bxg5 hxg5 Qxg5 Nh3 Qe7 Nf4 a6 Qg4 g6 O-O-O c5 Ncxd5 exd5 Nxd5"),
    ("لندن جوباوا", "ورود تهاجمی Nc3–Nb5 و فشار به c7 و جناح شاه", (3, 11), chess.WHITE,
     "d4 d5 Nc3 Nf6 Bf4 e6 Nb5 Na6 e3 c6 Nc3 Bb4 Bd3 O-O Nf3 c5 O-O c4 Be2"),
    ("ضدحملهٔ تراکسلر", "قربانی درخشان Bxf2+ و کشاندن شاه سفید به مرکز", (4, 12), chess.BLACK,
     "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 Bc5 Nxf7 Bxf2+ Kxf2 Nxe4+ Kg1 Qh4 g3 Nxg3 hxg3 Qxg3+ Kf1 Rf8"),
    ("گامبی بوداپست", "ضدحملهٔ سریع در مرکز با فشار فیل b4 و اسب e5", (2, 12), chess.BLACK,
     "d4 Nf6 c4 e5 dxe5 Ng4 Bf4 Nc6 Nf3 Bb4+ Nbd2 Qe7 a3 Ngxe5 Nxe5 Nxe5 e3 Bxd2+ Qxd2 d6"),
    ("گامبی بنکو", "واگذاری پیاده برای ستون‌های نیمه‌باز a و b و ابتکار پایدار", (3, 13), chess.BLACK,
     "d4 Nf6 c4 c5 d5 b5 cxb5 a6 bxa6 Bxa6 Nc3 d6 e4 Bxf1 Kxf1 g6 Nf3 Bg7 g3 O-O Kg2 Nbd7"),
    ("هندی شاه · مار دل پلاتا", "طوفان پیاده‌ای f5–f4–g5 و قربانی روی جناح شاه سفید", (8, 14), chess.BLACK,
     "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5 O-O Nc6 d5 Ne7 Ne1 Nd7 Be3 f5 f3 f4 Bf2 g5"),
    ("حملهٔ مارشال · اسپانیایی", "قربانی پیادهٔ d5 برای حملهٔ سهمگین به شاه سفید", (8, 14), chess.BLACK,
     "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 O-O c3 d5 exd5 Nxd5 Nxe5 Nxe5 Rxe5 c6 d4 Bd6 Re1 Qh4 g3 Qh3"),
    ("گامبی استافورد", "رهاسازی پیاده برای خطوط باز و حملهٔ زودهنگام به شاه سفید", (3, 12), chess.BLACK,
     "e4 e5 Nf3 Nf6 Nxe5 Nc6 Nxc6 dxc6 d3 Bc5 Be2 h5 c3 Ng4 d4 Qh4 g3 Qf6 f3 h4"),
    ("گامبی ناخمانسون", "قربانی دوگانهٔ Nc3 و Bxf7+ برای شکار شاه در مرکز", (4, 13), chess.WHITE,
     "e4 e5 Nf3 Nc6 Bc4 Nf6 d4 exd4 O-O Nxe4 Nc3 dxc3 Bxf7+ Kxf7 Qd5+ Ke8 Re1 Be7 Rxe4 d6 Bg5"),
    ("حملهٔ ماکس لانگه", "اهرم e5 و حملهٔ مستقیم به شاه سیاه در گشایش ایتالیایی", (5, 14), chess.WHITE,
     "e4 e5 Nf3 Nc6 Bc4 Nf6 d4 exd4 O-O Bc5 e5 d5 exf6 dxc4 Re1+ Be6 Ng5 Qd5 Nc3 Qf5 Nce4 O-O-O"),
    ("گامبی هالووین", "قربانی اسب در e5 برای بلعیدن مرکز با دو پیادهٔ پیشرو", (4, 12), chess.WHITE,
     "e4 e5 Nf3 Nc6 Nc3 Nf6 Nxe5 Nxe5 d4 Ng6 e5 Ng8 Bc4 d5 Bxd5 c6 Bb3 Bb4 O-O"),
    ("سیسیلی · حملهٔ کرس", "یورش زودهنگام g4–g5 برای عقب‌راندن اسب f6 و حمله به جناح شاه", (6, 14), chess.WHITE,
     "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 e6 g4 h6 h4 Nc6 Rg1 d5 Bb5 Bd7 exd5 Nxd5 Nxd5 exd5"),
    ("سیسیلی · گامبی بال", "قربانی پیادهٔ b4 برای مرکز قدرتمند و ابتکار زودهنگام", (2, 12), chess.WHITE,
     "e4 c5 b4 cxb4 a3 d5 exd5 Qxd5 Nf3 e5 axb4 Bxb4 c3 Bc5 d4 exd4 cxd4 Bb4+ Bd2"),
    ("کاروکان · شاخهٔ فانتزی", "ساختار مرکز f3–e4 و گشودن ستون f برای حمله به شاه", (3, 13), chess.WHITE,
     "e4 c6 d4 d5 f3 dxe4 fxe4 e5 Nf3 Bg4 Bc4 Nd7 O-O Ngf6 c3 Bd6 Qb3 O-O"),
    ("کاروکان · حملهٔ پانوف", "اهرم مرکزی c4 و فشار هماهنگ فیل‌ها بر f7 و جناح شاه", (4, 14), chess.WHITE,
     "e4 c6 d4 d5 exd5 cxd5 c4 Nf6 Nc3 e6 Nf3 Bb4 cxd5 Nxd5 Qc2 Nc6 Bd3 Be7 a3 O-O O-O"),
    ("فرانسوی · حملهٔ آلخین–شاتارد", "قربانی پیادهٔ h4 برای بازکردن ستون h علیه شاه سیاه", (6, 14), chess.WHITE,
     "e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7 e5 Nfd7 h4 Bxg5 hxg5 Qxg5 Nh3 Qe7 Nf4 a6 Qg4 g6 O-O-O"),
    ("نیمه‌اسلاو · شاخهٔ بوتوینیک", "نبرد فوق‌العاده تیز با قربانی پیاده و پیچیدگی‌های تاکتیکی", (5, 14), chess.WHITE,
     "d4 d5 c4 c6 Nf3 Nf6 Nc3 e6 Bg5 dxc4 e4 b5 e5 h6 Bh4 g5 Nxg5 hxg5 Bxg5 Nbd7 exf6 Bb7 g3 c5 d5"),
    ("اسلاو · گامبی مارشال", "واگذاری پیادهٔ مرکزی برای برتری رشد و حملهٔ سریع", (4, 13), chess.WHITE,
     "d4 d5 c4 c6 Nc3 e6 e4 dxe4 Nxe4 Bb4+ Bd2 Qxd4 Bxb4 Qxe4+ Be2 Na6 Bd6 Qxg2 Bf3 Qg6"),
    ("حملهٔ کُل–زوکرتورت", "باتری فیل b2 و اسب e5 برای قربانی هدیهٔ یونانی در h7", (5, 14), chess.WHITE,
     "d4 d5 Nf3 Nf6 e3 e6 Bd3 c5 b3 Nc6 Bb2 Bd6 O-O O-O Nbd2 b6 Ne5 Bb7 f4 Qe7 Rf3"),
    ("دفاع پیرک · حملهٔ اتریشی", "سه‌پیادهٔ تهاجمی e4–d4–f4 و ضربهٔ e5 علیه شاه سیاه", (4, 14), chess.WHITE,
     "e4 d6 d4 Nf6 Nc3 g6 f4 Bg7 Nf3 O-O Bd3 Na6 O-O c5 d5 Nc7 Qe1 e6 dxe6 fxe6"),
    ("سیسیلی سوشنیکوف", "ضدحملهٔ پویا با ...b5 و ...f5 علیه مرکز سفید", (5, 14), chess.BLACK,
     "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 Nf6 Nc3 e5 Ndb5 d6 Bg5 a6 Na3 b5 Nd5 Be7 Bxf6 Bxf6 c3 O-O"),
    ("سیسیلی اژدها · قربانی کیفیت", "ورود اسب به c4 و قربانی کلاسیک ...Rxc3 روی ستون c", (9, 14), chess.BLACK,
     "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6 Be3 Bg7 f3 O-O Qd2 Nc6 Bc4 Bd7 O-O-O Rc8 Bb3 Ne5 h4 h5 Kb1 Nc4 Bxc4 Rxc4"),
    ("دفاع بنونی مدرن", "بازی نامتقارن با اکثریت جناح وزیر و ضربه‌های ...b5 و ...f5", (3, 14), chess.BLACK,
     "d4 Nf6 c4 c5 d5 e6 Nc3 exd5 cxd5 d6 e4 g6 Nf3 Bg7 Be2 O-O O-O Re8 Nd2 Na6 f3 Nc7 a4"),
    ("دفاع هلندی لنینگراد", "اهرم ...e5 و حملهٔ متقابل جناح شاه با فیل g7", (4, 14), chess.BLACK,
     "d4 f5 g3 Nf6 Bg2 g6 Nf3 Bg7 O-O O-O c4 d6 Nc3 Qe8 d5 Na6 Rb1 Bd7 b4 c6"),
    ("گامبی ایسلندی اسکاندیناوی", "قربانی پیادهٔ e6 برای گسترش سریع و حمله به شاه سفید", (3, 12), chess.BLACK,
     "e4 d5 exd5 Nf6 c4 e6 dxe6 Bxe6 d4 Bb4+ Nc3 Ne4 Nge2 Qf6 Be3 O-O"),
    ("گامبی روسو", "ضدحملهٔ تیز ...f5 در گشایش ایتالیایی برای بازکردن ستون f", (3, 12), chess.BLACK,
     "e4 e5 Nf3 Nc6 Bc4 f5 d3 Nf6 Ng5 Bc5 Nf7 Qe7 Nxh8 d6 Nc3"),
)


@dataclass(frozen=True)
class Example:
    pv: tuple
    title: str
    idea: str
    distance: int | None = None
    motif: str = ""
    window: tuple = (6, 14)


def collect_game(positions, board, moves, title, result, *, theme=None):
    replay = board.copy()
    offers = []
    for ply, move in enumerate(moves[:54]):
        if ply + 1 < len(moves) and result != ("0-1" if replay.turn else "1-0"):
            after = replay.copy(stack=False)
            after.push(move)
            take = moves[ply + 1]
            if after.is_capture(take) and after.piece_type_at(take.to_square) in (
                    chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
                witness = sacrifice_plan(replay, moves[ply:])
                if witness and witness.ply == 0:
                    number = f"{replay.fullmove_number}{'.' if replay.turn else '...'}"
                    idea = f"در خط ثبت‌شده، {number}{witness.offer} با {witness.acceptance} پذیرفته شد."
                    offers.append((ply, replay.turn, idea, witness.offer, replay.fullmove_number))
        replay.push(move)
    for ply, move in enumerate(moves):
        if board.fullmove_number > BOOK_MOVES:
            break
        offer = next(((index - ply, idea, name, (number, number)) for index, color, idea, name, number in offers
                      if color == board.turn and ply <= index <= ply + 26), None)
        distance, idea, motif, window = offer if offer else (None, "", "", (6, 14))
        if theme and theme[0] == board.turn:
            _, motif, window = theme
        positions[board.epd()][move].append(Example(moves[ply:ply + 20], title, idea, distance, motif, window))
        board.push(move)


def sources():
    positions = defaultdict(lambda: defaultdict(list))
    with (BOOK_PATH.parent / "historical_games.pgn").open(encoding="utf-8-sig") as file:
        while (game := chess.pgn.read_game(file)) is not None:
            if game.errors:
                raise ValueError(game.errors)
            collect_game(positions, game.board(), tuple(game.mainline_moves()),
                         game.headers["Title"], game.headers["Result"])
    for item in ATTACK_EXAMPLES.values():
        result = ("1-0" if item.attacker else "0-1") if item.ends_in_mate else "*"
        if item.key.startswith("albin-") or item.key in {"attack12", "attack13", "attack14", "attack15", "attack16"}:
            theme = (chess.BLACK, "رهاسازی فیل و ترفیع به اسب در دام لاسکر", (5, 7))
        elif "دامیانو" in item.title:
            theme = (chess.WHITE, "قربانی Nxe5 و گشودن راه وزیر به h5", (3, 12))
        else:
            theme = None
        collect_game(positions, chess.Board(), item.moves, item.title, result, theme=theme)
    for title, motif, window, color, notation in THEMES:
        board = chess.Board()
        pv = tuple(board.push_san(token) for token in notation.split())
        collect_game(positions, chess.Board(), pv, title, "*", theme=(color, motif, window))
    # Include the replies in teaching lines, including plies which do not
    # carry a separate annotation for the defender in the repertoire panel.
    lessons = [(name, tuple(line)) for name, line in _REPERTOIRE]
    for name, before, san, reason in (*_OPENING_BRANCHES, *WHITE_LINES):
        lessons.append((name, (*((token, "") for token in before.split()), (san, reason))))
    for name, line in lessons:
        board = chess.Board()
        pv = tuple(board.push_san(san) for san, _ in line)
        board = chess.Board()
        for ply, move in enumerate(pv[:2 * BOOK_MOVES]):
            positions[board.epd()][move].append(Example(pv[ply:], name, line[ply][1]))
            board.push(move)
    return positions


def screen(engine, epd, choices):
    board = chess.Board(epd + " 0 1")
    leader, = engine.analyse(board, DEPTH, 1)
    roots = tuple(dict.fromkeys((leader.move, *choices)))
    frame = engine.analyse(board, DEPTH, len(roots), root_moves=roots)
    anchor = max(item.score.pov(board.turn) for item in frame)
    return {item.move: item.score.pov(board.turn).score(mate_score=100000) for item in frame
            if item.depth >= DEPTH and item.move in choices and playable_score(anchor, item.score.pov(board.turn))
            and (item.move == leader.move or playable_score(leader.score.pov(board.turn), item.score.pov(board.turn)))}


def playable_prefix(board, pv, screened):
    position = board.copy(stack=False)
    for index, move in enumerate(pv):
        if position.fullmove_number > BOOK_MOVES:
            return index
        if move not in screened.get(position.epd(), {}):
            return index
        position.push(move)
    return len(pv)


def encode_position(epd, choices, screened):
    board = chess.Board(epd + " 0 1")
    entries = []
    for move, examples in choices.items():
        good = move in screened[epd]
        if not good and not any(example.motif for example in examples):
            continue
        score = screened[epd].get(move, -100000)

        def priority(example):
            prefix = playable_prefix(board, example.pv, screened)
            return (bool(example.motif), prefix, example.distance is not None, -(example.distance or 0), bool(example.idea))

        example = max(examples, key=priority)
        rank = (good, bool(example.motif), len({x.title for x in examples}), score, priority(example))
        pv = " ".join(m.uci() for m in example.pv)
        entries.append((rank, [pv, example.title, example.idea, example.motif, example.window, good]))
    return [row for _, row in sorted(entries, reverse=True)]


def main():
    positions = sources()
    engine = EngineSession(ROOT, repeatable=True)
    try:
        print(f"Screening {len(positions)} positions with {engine.start().name}, depth {DEPTH}", flush=True)
        screened = {epd: screen(engine, epd, choices) for epd, choices in positions.items()}
    finally:
        engine.close()
    index = {epd: entries for epd, choices in positions.items()
             if (entries := encode_position(epd, choices, screened))}
    BOOK_PATH.write_text(json.dumps(index, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Saved {sum(map(len, index.values()))} opening moves at {len(index)} positions.", flush=True)


if __name__ == "__main__":
    main()
