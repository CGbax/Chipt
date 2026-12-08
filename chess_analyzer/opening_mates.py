"""Replay quick mating patterns and prove short mates from the current board."""

from dataclasses import dataclass
from time import monotonic

import chess

from .engine import AnalysisInterrupted


@dataclass(frozen=True, slots=True)
class MateExample:
    key: str
    title: str
    moves: tuple[chess.Move, ...]
    notation: str
    finish: int
    explanation: str
    source: str
    setup: int
    attacker: chess.Color
    ends_in_mate: bool
    group: str

    @property
    def outcome_label(self) -> str:
        return f"مات در حرکت {self.finish}" if self.ends_in_mate else f"پایان ثبت در حرکت {self.finish}"


@dataclass(frozen=True, slots=True)
class MateExampleLine:
    example: MateExample
    moves: tuple[chess.Move, ...]
    reply: str
    finish: int


_EXAMPLES = (
    ("keres", "خفه‌مات کاروکان · کرس",
     "e4 c6 Nc3 d5 Nf3 dxe4 Nxe4 Nd7 Qe2 Ngf6 Nd6#", 8,
     "با …Ngf6، اسب سفید روی d6 مات می‌کند. وزیر e2 پیادهٔ e7 را میخکوب کرده. سیاه با …Ndf6 می‌تواند d7 را برای شاه باز کند.",
     "https://chesszz.com/games/smothered.html"),
    ("legal", "مات لگال · واگذاری وزیر",
     "e4 e5 Nf3 d6 Bc4 Bg4 Nc3 g6 Nxe5 Bxd1 Bxf7+ Ke7 Nd5#", 8,
     "پس از …g6، اسب می‌تواند از میخکوبی خارج شود. اگر سیاه با …Bxd1 وزیر را بگیرد، دو اسب و یک فیل مات می‌کنند. با …dxe5 خط فوریِ مات پیش نمی‌آید.",
     "https://www.chessranger.com/learn/games/legals-mate"),
    ("rossolimo", "خفه‌مات روسولیمو",
     "e4 c5 Nf3 Nc6 Bb5 e6 O-O Nge7 Na3 a6 Nc4 axb5 Nd6#", 10,
     "در این بازی، …axb5 فیل را می‌گیرد و به Nd6# می‌بازد. اسب با جهش به d6 مات می‌کند چون مهره‌های سیاه راه شاه را بسته‌اند.",
     "https://lichess.org/okbWfkn7"),
    ("philidor", "فیلیدور · کشاندن شاه به مرکز",
     "e4 e5 Nf3 d6 Bc4 Bg4 d4 exd4 Bxf7+ Kxf7 Ng5+ Kg6 Qxg4 Kf6 Qe6#", 8,
     "فیل برای کشاندن شاه به f7 واگذار می‌شود. در بازی ثبت‌شده، شاه پس از …Kg6 و …Kf6 در معرض Qe6# قرار گرفت.",
     "https://lichess.org/IRisGD3T"),
    ("haxo", "گامبی هاکسو · حمله به h7",
     "e4 e5 d4 exd4 Nf3 Nc6 Bc4 Bc5 e5 Nge7 Qd3 O-O Ng5 d5 Qxh7#", 10,
     "وزیر d3 و اسب g5 روی h7 فشار می‌آورند. در بازی ثبت‌شده، …d5 تهدید را متوقف نکرد و Qxh7# بازی را به پایان رساند.",
     "https://lichess.org/MvmKtHhj"),
    ("stafford", "گامبی استافورد · مات سیاه",
     "e4 e5 Nf3 Nf6 Nxe5 Nc6 Nxc6 dxc6 d3 Bc5 Bg5 Nxe4 Bxd8 Bxf2+ Ke2 Bg4#", 11,
     "سیاه با …Nxe4 وزیر را در معرض گرفتن می‌گذارد. سفید در نمونه Bxd8 زد و سیاه با دو فیل مات کرد. شاخه به گرفتن وزیر وابسته است.",
     "https://lichess.org/DpTC7ldM"),
    ("mason", "حملهٔ میسون · قربانی فیل در g6",
     "f4 d5 d4 Nc6 e3 Bd7 Bd3 f6 Qh5+ g6 Bxg6+ hxg6 Qxg6#", 6,
     "پیشروی …f6 قطر h5–e8 را باز می‌کند. پس از Qh5+ g6، سفید فیل را در g6 واگذار می‌کند و با Qxg6# مات می‌دهد.",
     "https://lichess.org/FiHoR9GZ"),
    ("vienna", "گشایش وین · مات روی d8",
     "e4 e5 Nc3 c6 Nf3 d5 d3 dxe4 dxe4 Qf6 Bg5 Qg6 Qd8#", 10,
     "فیل با Bg5 به وزیر حمله می‌کند و از خانهٔ d8 پشتیبانی می‌کند. عقب‌نشینی …Qg6 اجازه می‌دهد وزیر سفید از ستون باز d به d8 برسد و مات کند.",
     "https://lichess.org/TBIIvmEH"),
    ("owen", "دفاع اوون · مات فیل روی f7",
     "e4 b6 Nc3 Bb7 Nf3 Nf6 Bc4 d6 e5 dxe5 Nxe5 Bxg2 Bxf7#", 10,
     "اسب سفید پس از Nxe5 از خانهٔ f7 پشتیبانی می‌کند. سیاه در بازی …Bxg2 زد و سفید با Bxf7# مات کرد.",
     "https://lichess.org/MhP3eM5p"),
    ("cfile", "مات با رخ · نفوذ از ستون c",
     "d4 Nf6 Bf4 c5 c3 Qb6 dxc5 Qxb2 Nd2 Qxc3 Nf3 Qxc5 Rc1 Qf5 Rxc8#", 12,
     "سفید با Rc1 به وزیر روی c5 حمله می‌کند. پس از …Qf5 راه رخ در ستون c باز می‌شود و گرفتن فیل در c8 به مات در عرض هشتم می‌رسد.",
     "https://lichess.org/PNnXpcID"),
    ("blackburne", "دام بلکبرن–کوستیچ",
     "e4 e5 Nf3 Nc6 Bc4 Nd4 Nxe5 Qg5 Nxf7 Qxg2 Rf1 Qxe4+ Be2 Nf3#", 7,
     "وزیر با …Qg5 به اسب e5 و پیادهٔ g2 فشار می‌آورد. پس از Nxf7، وزیر وارد جناح شاه می‌شود و میخکوبی فیل e2 امکان …Nf3# را فراهم می‌کند.",
     "https://lichess.org/Vq5HZVOY"),
    ("englund", "گامبی انگلوند · مات روی c1",
     "d4 e5 dxe5 Nc6 Nf3 Qe7 Bf4 Qb4+ Bd2 Qxb2 Bc3 Bb4 Qd3 Bxc3+ Qxc3 Qc1#", 11,
     "سیاه با …Bb4 فیل c3 را به شاه میخکوب می‌کند. در ادامهٔ بازی، پس از تعویض در c3، وزیر از b2 به c1 می‌رسد و در عرض اول مات می‌کند.",
     "https://lichess.org/SmxToguG"),
)


_STUDIES = (
    ('attack01', 'دامیانو · تعقیب شاه · شاخهٔ 01', 'e4 e5 Nf3 f6 Nxe5 fxe5 Qh5+ Ke7 Qxe5+ Kf7 Bc4+ d5 Bxd5+ Kg6 h4 h5 Bxb7 Bxb7 Qf5+ Kh6 d4+ g5 Qf7 Bb4+ c3 Bxc3+ bxc3 Bxe4 hxg5+ Qxg5 Rxh5#', 4, 'نمونهٔ طراحی\u200cشده از دامیانو · تعقیب شاه. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Rxh5# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack02', 'دامیانو · تعقیب شاه · شاخهٔ 02', 'e4 e5 Nf3 f6 Nxe5 fxe5 Qh5+ Ke7 Qxe5+ Kf7 Bc4+ d5 Bxd5+ Kg6 h4 h5 Bxb7 Bxb7 Qf5+ Kh6 d4+ Qg5 hxg5#', 4, 'نمونهٔ طراحی\u200cشده از دامیانو · تعقیب شاه. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با hxg5# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack03', 'دامیانو · تعقیب شاه · شاخهٔ 03', 'e4 e5 Nf3 f6 Nxe5 fxe5 Qh5+ Ke7 Qxe5+ Kf7 Bc4+ d5 Bxd5+ Kg6 h4 h5 Bxb7 Bxb7 Qf5+ Kh6 d4+ g5 Qf7 Bg7 hxg5+ Kh7 g6#', 4, 'نمونهٔ طراحی\u200cشده از دامیانو · تعقیب شاه. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با g6# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack04', 'دامیانو · تعقیب شاه · شاخهٔ 04', 'e4 e5 Nf3 f6 Nxe5 fxe5 Qh5+ Ke7 Qxe5+ Kf7 Bc4+ d5 Bxd5+ Kg6 h4 h5 Bxb7 Bxb7 Qf5+ Kh6 d4+ g5 Qf7 Bxe4 hxg5+ Qxg5 Rxh5#', 4, 'نمونهٔ طراحی\u200cشده از دامیانو · تعقیب شاه. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Rxh5# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack05', 'گامبی انگلوند · میخکوبی · شاخهٔ 05', 'd4 e5 dxe5 Nc6 Nf3 Qe7 Bf4 Qb4+ Bd2 Qxb2 Bc3 Bb4 Qd3 Bxc3+ Nfd2 Qc1#', 11, 'نمونهٔ طراحی\u200cشده از گامبی انگلوند · میخکوبی. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Qc1# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack06', 'گامبی انگلوند · میخکوبی · شاخهٔ 06', 'd4 e5 dxe5 Nc6 Nf3 Qe7 Bf4 Qb4+ Bd2 Qxb2 Bc3 Bb4 Qd3 Bxc3+ Qd2 Qc1#', 11, 'نمونهٔ طراحی\u200cشده از گامبی انگلوند · میخکوبی. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Qc1# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack07', 'گامبی انگلوند · میخکوبی · شاخهٔ 07', 'd4 e5 dxe5 Nc6 Nf3 Qe7 Bf4 Qb4+ Bd2 Qxb2 Bc3 Bb4 Qd3 Bxc3+ Nbd2 Qxa1#', 11, 'نمونهٔ طراحی\u200cشده از گامبی انگلوند · میخکوبی. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Qxa1# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack08', 'گامبی هاکسو · حمله به h7 · شاخهٔ 08', 'e4 e5 d4 exd4 Nf3 Nc6 Bc4 Bc5 e5 Nge7 Qd3 O-O Ng5 Re8 Qxh7+ Kf8 Qh8+ Ng8 Nh7+ Ke7 Bg5+ Nf6 Bxf6+ gxf6 Qxf6#', 12, 'نمونهٔ طراحی\u200cشده از گامبی هاکسو · حمله به h7. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Qxf6# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack09', 'گامبی هاکسو · حمله به h7 · شاخهٔ 09', 'e4 e5 d4 exd4 Nf3 Nc6 Bc4 Bc5 e5 Nge7 Qd3 O-O Ng5 h6 Qh7#', 12, 'نمونهٔ طراحی\u200cشده از گامبی هاکسو · حمله به h7. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Qh7# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack10', 'گامبی هاکسو · حمله به h7 · شاخهٔ 10', 'e4 e5 d4 exd4 Nf3 Nc6 Bc4 Bc5 e5 Nge7 Qd3 O-O Ng5 h5 Qh7#', 12, 'نمونهٔ طراحی\u200cشده از گامبی هاکسو · حمله به h7. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Qh7# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack11', 'گامبی هاکسو · حمله به h7 · شاخهٔ 11', 'e4 e5 d4 exd4 Nf3 Nc6 Bc4 Bc5 e5 Nge7 Qd3 O-O Ng5 a6 Qxh7#', 12, 'نمونهٔ طراحی\u200cشده از گامبی هاکسو · حمله به h7. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Qxh7# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ("attack12", "آلبین · قربانی اسب و نفوذ رخ · شاخهٔ 12",
     "d4 d5 c4 e5 dxe5 d4 e3 Bb4+ Bd2 dxe3 Bxb4 exf2+ Ke2 fxg1=N+ Ke1 Qh4+ Kd2 Nc6 Bc3 Bg4 Qc2 O-O-O+ Kc1 Nd4 Qxh7 Nb3+ axb3 Rd1+ Kc2 Qxh7+ Bd3 Qxd3#", 13,
     "گرفتن پیاده با Qxh7، کیش Nb3+ را ممکن می‌کند. پس از axb3، رخ با Rd1+ مسیر شاه را محدود می‌کند و وزیر از h7 وارد شبکهٔ مات می‌شود.",
     "Attacking-Studies.pgn"),
    ('attack13', 'آلبین · گرفتن وزیر · شاخهٔ 13', 'd4 d5 c4 e5 dxe5 d4 e3 Bb4+ Bd2 dxe3 Bxb4 exf2+ Ke2 fxg1=N+ Rxg1 Bg4+ Ke1 Qxd1+ Kf2 Qd4+ Kg3 Qe3+ Kh4 g5+ Kxg4 Qf4+ Kh3 Qh4#', 13, 'نمونهٔ طراحی\u200cشده از آلبین · گرفتن وزیر. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Qh4# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack14', 'آلبین · گرفتن وزیر · شاخهٔ 14', 'd4 d5 c4 e5 dxe5 d4 e3 Bb4+ Bd2 dxe3 Bxb4 exf2+ Ke2 fxg1=N+ Rxg1 Bg4+ Ke1 Qxd1+ Kf2 Qd4+ Kg3 Nh6 h3 Qxe5+ Kf2 Qf4+ Ke1 Qe3+ Be2 Qxe2#', 13, 'نمونهٔ طراحی\u200cشده از آلبین · گرفتن وزیر. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Qxe2# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack15', 'آلبین · گرفتن وزیر · شاخهٔ 15', 'd4 d5 c4 e5 dxe5 d4 e3 Bb4+ Bd2 dxe3 Bxb4 exf2+ Ke2 fxg1=N+ Rxg1 Bg4+ Ke1 Qxd1+ Kf2 Qd4+ Kg3 h5 h3 Qxe5+ Kf2 Qf4+ Ke1 Qe3+ Be2 Qxe2#', 13, 'نمونهٔ طراحی\u200cشده از آلبین · گرفتن وزیر. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Qxe2# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack16', 'آلبین · گرفتن وزیر · شاخهٔ 16', 'd4 d5 c4 e5 dxe5 d4 e3 Bb4+ Bd2 dxe3 Bxb4 exf2+ Ke2 fxg1=N+ Rxg1 Bg4+ Ke1 Qxd1+ Kf2 Qd4+ Kg3 Qe3+ Kh4 h5 Be7 Nxe7 Bd3 g5#', 13, 'نمونهٔ طراحی\u200cشده از آلبین · گرفتن وزیر. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با g5# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack17', 'دامیانو · بازکردن ستون رخ · شاخهٔ 17', 'e4 e5 Nf3 f6 Nxe5 fxe5 Qh5+ Ke7 Qxe5+ Kf7 Bc4+ d5 Bxd5+ Kg6 h4 h5 Bxb7 Bxb7 Qf5+ Kh6 d4+ g5 Qf7 Na6 hxg5+ Qxg5 Rxh5#', 4, 'نمونهٔ طراحی\u200cشده از دامیانو · بازکردن ستون رخ. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Rxh5# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack18', 'دامیانو · بازکردن ستون رخ · شاخهٔ 18', 'e4 e5 Nf3 f6 Nxe5 fxe5 Qh5+ Ke7 Qxe5+ Kf7 Bc4+ d5 Bxd5+ Kg6 h4 h5 Bxb7 Bxb7 Qf5+ Kh6 d4+ g5 Qf7 Nc6 hxg5+ Qxg5 Rxh5#', 4, 'نمونهٔ طراحی\u200cشده از دامیانو · بازکردن ستون رخ. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Rxh5# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack19', 'دامیانو · بازکردن ستون رخ · شاخهٔ 19', 'e4 e5 Nf3 f6 Nxe5 fxe5 Qh5+ Ke7 Qxe5+ Kf7 Bc4+ d5 Bxd5+ Kg6 h4 h5 Bxb7 Bxb7 Qf5+ Kh6 d4+ g5 Qf7 Nd7 hxg5+ Qxg5 Rxh5#', 4, 'نمونهٔ طراحی\u200cشده از دامیانو · بازکردن ستون رخ. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Rxh5# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
    ('attack20', 'دامیانو · بازکردن ستون رخ · شاخهٔ 20', 'e4 e5 Nf3 f6 Nxe5 fxe5 Qh5+ Ke7 Qxe5+ Kf7 Bc4+ d5 Bxd5+ Kg6 h4 h5 Bxb7 Bxb7 Qf5+ Kh6 d4+ g5 Qf7 Bd5 hxg5+ Qxg5 Rxh5#', 4, 'نمونهٔ طراحی\u200cشده از دامیانو · بازکردن ستون رخ. این ادامه به پاسخ\u200cهای ثبت\u200cشده وابسته است و با Rxh5# تمام می\u200cشود.', 'Attacking-Studies.pgn'),
)
_REFERENCES = (
    ("albin-supplied-1", "آلبین · ترفیع به اسب و ورود وزیر",
     "d4 d5 c4 e5 dxe5 d4 e3 Bb4+ Bd2 dxe3 Bxb4 exf2+ Ke2 fxg1=N+ Ke1 Qh4+ g3 Qe4+", 7,
     "کیش Bb4+ و گرفتن روی f2 شاه را از مرکز بیرون می‌آورند. ترفیع به اسب در g1 با کیش تمپو می‌گیرد. خط اصلی پس از Qe4+ پایان می‌یابد. شاخهٔ Kd2 با قلعهٔ بلندِ سیاه و Qxd1# در PGN آمده است.",
     "خط ارسالی"),
    ("albin-supplied-2", "آلبین · پیشنهاد اسب و گرفتن وزیر",
     "d4 d5 c4 e5 dxe5 d4 e3 Bb4+ Bd2 dxe3 Bxb4 exf2+ Ke2 fxg1=N+ Rxg1 Bg4+ Ke1 Qxd1+ Kf2 Qd2+", 7,
     "بعد از Rxg1، کیش Bg4+ هم فیل را توسعه می‌دهد و هم راه وزیر را در ستون d باز می‌کند. خط ارسالی تا Qd2+ ثبت شده است.",
     "خط ارسالی"),
    ("damiano-supplied", "دامیانو · قربانی اسب و مات رخ",
     "e4 e5 Nf3 f6 Nxe5 fxe5 Qh5+ Ke7 Qxe5+ Kf7 Bc4+ d5 Bxd5+ Kg6 h4 h5 Bxb7 Bxb7 Qf5+ Kh6 d4+ g5 Qf7 Qe7 hxg5+ Qxg5 Rxh5#", 4,
     "با پذیرش Nxe5، قطر وزیر به h5 باز می‌شود. سفید شاه را با کیش به جناح می‌کشاند و با باز کردن ستون h، رخ در h5 مات می‌دهد.",
     "خط ارسالی"),
)
_REFERENCE_VARIATIONS = (
    ("albin-supplied-1", "آلبین · قلعهٔ بلند با کیش",
     "d4 d5 c4 e5 dxe5 d4 e3 Bb4+ Bd2 dxe3 Bxb4 exf2+ Ke2 fxg1=N+ Ke1 Qh4+ Kd2 Nc6 Bc3 Bg4 Qc2 O-O-O+ Kc1 Nd4 Bxd4 Qe1+ Qd1 Qxd1#", 16,
     "پس از Kd2، سیاه رخ را با قلعهٔ بلند وارد حمله می‌کند. گرفتن اسب با Bxd4 راه Qe1+ و مات وزیر در d1 را باز می‌کند.",
     "شاخهٔ خط ارسالی"),
)
_PARTIAL = frozenset(("albin-supplied-1", "albin-supplied-2"))


def _build_examples():
    examples, index = {}, {}
    catalog = (("reference", _REFERENCES, True), ("study", _STUDIES, True),
               ("classic", _EXAMPLES, True), ("reference", _REFERENCE_VARIATIONS, False))
    for group, records, listed in catalog:
        for key, title, sequence, setup, explanation, source in records:
            board = chess.Board()
            san = sequence.split()
            moves = tuple(board.push_san(token) for token in san)
            ends_in_mate = board.is_checkmate()
            if ends_in_mate != (not listed or key not in _PARTIAL) or not 1 <= setup < len(moves):
                raise ValueError(f"Invalid opening mate example: {key}")
            finish = (len(moves) + 1) // 2
            notation = "   ".join(f"{ply // 2 + 1}. {' '.join(san[ply:ply + 2])}" for ply in range(0, len(san), 2))
            example = MateExample(key, title, moves, notation, finish, explanation, source,
                                  setup, not board.turn, ends_in_mate, group)
            if listed:
                examples[key] = example
            board = chess.Board()
            for ply, move in enumerate(moves):
                if ply >= setup:
                    index.setdefault(board.epd(), []).append((example, ply))
                board.push(move)
    return examples, index


ATTACK_EXAMPLES, _EXAMPLE_POSITIONS = _build_examples()
MATE_EXAMPLES = {key: item for key, item in ATTACK_EXAMPLES.items() if item.ends_in_mate}


def matching_examples(board):
    if board.chess960 or not (matches := _EXAMPLE_POSITIONS.get(board.epd())) or board.is_game_over():
        return ()
    return tuple(dict.fromkeys(item.key for item, _ in matches))


def _attack_positions(board):
    if board.chess960 or not (matches := _EXAMPLE_POSITIONS.get(board.epd())) or board.is_game_over():
        return ()
    return tuple((example, ply) for example, ply in matches if example.attacker == board.turn)


def attacking_examples(board: chess.Board) -> tuple[MateExampleLine, ...]:
    """Find continuations from an exact position for the attacking side."""
    choices = []
    for example, ply in _attack_positions(board):
        moves = example.moves[ply:]
        position = board.copy()
        reply = ""
        for offset, move in enumerate(moves):
            if position.is_game_over() or not position.is_legal(move):
                break
            if offset == 1:
                reply = position.san(move)
            position.push(move)
        else:
            choices.append(MateExampleLine(example, moves, reply, board.fullmove_number + len(moves) // 2))
    return tuple(sorted(choices, key=lambda line: (not line.example.ends_in_mate, len(line.moves))))


def mating_examples(board: chess.Board, *, lines=None) -> tuple[MateExampleLine, ...]:
    """Return the existing automatic overlays outside the guided styles."""
    if lines is None:
        lines = attacking_examples(board)
    choices = (line for line in lines if line.example.ends_in_mate and line.example.group != "reference"
               and len(line.moves) >= 3 and (line.finish <= 8 or line.example.group == "study"))
    by_move = {}
    for line in sorted(choices, key=lambda line: (line.example.group == "study", line.finish, line.example.key)):
        by_move.setdefault(line.moves[0], line)
    return tuple(by_move.values())


def study_roots(board):
    """Nominate the attacking side only, even when the recorded line ends in mate in one."""
    return tuple(dict.fromkeys(example.moves[ply] for example, ply in _attack_positions(board)
                               if example.group != "classic"))


def guide_roots(board):
    return tuple(dict.fromkeys(example.moves[ply] for example, ply in _attack_positions(board)))


def mate_examples_for_phone():
    return [{"id": item.key, "title": item.title, "moves": item.notation,
             "finish": item.finish, "outcome": item.outcome_label, "group": item.group,
             "reason": item.explanation} for item in ATTACK_EXAMPLES.values()]


def short_opening_mates(board, engine_lines, cancelled):
    """Prove checking lines ending by move 8. Every legal defense is covered."""
    limit = min(3, 9 - board.fullmove_number)
    if limit <= 0 or board.is_game_over():
        return ()
    position = board.copy()
    check_roots = [move for move in position.legal_moves if position.gives_check(move)]
    nominated = []
    for line in engine_lines:
        mate = line.score.pov(board.turn).mate()
        if mate is not None and 0 < mate <= limit:
            nominated.append(line.move)
    roots = tuple(dict.fromkeys((*check_roots, *nominated)))
    deadline = monotonic() + 0.065
    remaining = 960

    def line_after(move, distance):
        nonlocal remaining
        if cancelled.is_set():
            raise AnalysisInterrupted
        if remaining <= 0 or monotonic() >= deadline:
            return None
        remaining -= 1
        position.push(move)
        try:
            if position.is_checkmate():
                return (move,)
            may_claim = position.halfmove_clock >= 99 or (
                position.halfmove_clock >= 7 and len(position.move_stack) >= 7)
            if distance == 1 or position.is_game_over(claim_draw=may_claim):
                return None

            longest = ()
            for reply in tuple(position.legal_moves):
                position.push(reply)
                try:
                    continuation = None
                    if not position.is_game_over():
                        continuation = next((found for check in tuple(position.legal_moves)
                                             if position.gives_check(check)
                                             and (found := line_after(check, distance - 1))), None)
                finally:
                    position.pop()
                if continuation is None:
                    return None
                branch = (reply, *continuation)
                if len(branch) > len(longest):
                    longest = branch
            return (move, *longest)
        finally:
            position.pop()

    for distance in range(1, limit + 1):
        proofs = tuple(proof for move in roots if (proof := line_after(move, distance)))
        if proofs:
            return proofs
    return ()
