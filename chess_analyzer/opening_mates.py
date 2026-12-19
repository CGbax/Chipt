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
        if self.ends_in_mate:
            return f"مات در حرکت {self.finish}"
        if self.group == "classic":
            return f"دام گشایشی · حرکت {self.finish}"
        return f"پایان ثبت در حرکت {self.finish}"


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
    ('budapest-smothered', 'گامبی بوداپست · خفه\u200cمات کینینگر', 'd4 Nf6 c4 e5 dxe5 Ng4 Bf4 Nc6 Nf3 Bb4+ Nbd2 Qe7 a3 Ngxe5 axb4 Nd3#', 13, 'سیاه با …Ngxe5 فیل b4 را طعمه می\u200cگذارد. چون وزیر e7 پیادهٔ e2 را میخکوب کرده، گرفتن فیل با axb4 بلافاصله به خفه\u200cمات …Nd3# می\u200cرسد.', 'دام گشایشی'),
    ('from-bg3', 'گامبی فروم · مات فیل در g3', 'f4 e5 fxe5 d6 exd6 Bxd6 Nf3 g5 h3 Bg3#', 7, 'ضعف قطر h4–e1 در گشایش برد به سیاه اجازه می\u200cدهد پس از …Bxd6 و …g5، با حرکت اشتباه h3 حریف را فوری با …Bg3# مات کند.', 'دام گشایشی'),
    ('from-qxg3', 'گامبی فروم · قربانی وزیر روی g3', 'f4 e5 fxe5 d6 exd6 Bxd6 Nc3 Qh4+ g3 Qxg3+ hxg3 Bxg3#', 7, 'پس از 4.Nc3، کیش …Qh4+ و قربانی وزیر در g3 سپر پیاده\u200cای شاه سفید را از میان می\u200cبرد تا فیل در g3 مات بدهد.', 'دام گشایشی'),
    ('halosar', 'دام هالوسار · قربانی وزیر در بلکمار–دیمر', 'd4 d5 e4 dxe4 Nc3 Nf6 f3 exf3 Qxf3 Qxd4 Be3 Qb4 O-O-O Bg4 Nb5 Bxf3 Nxc7#', 14, 'سفید با 8.Nb5 وزیر میخکوب\u200cشدهٔ خود را رها می\u200cکند. اگر سیاه با …Bxf3 وزیر را بگیرد، رخ d1 راه فرار را می\u200cبندد و Nxc7# مات می\u200cکند.', 'دام گشایشی'),
    ('opera-mate', 'بازی اپرا (مورفی) · قربانی وزیر و مات d8', 'e4 e5 Nf3 d6 d4 Bg4 dxe5 Bxf3 Qxf3 dxe5 Bc4 Nf6 Qb3 Qe7 Nc3 c6 Bg5 b5 Nxb5 cxb5 Bxb5+ Nbd7 O-O-O Rd8 Rxd7 Rxd7 Rd1 Qe6 Bxd7+ Nxd7 Qb8+ Nxb8 Rd8#', 24, 'قربانی رخ در d7 و سپس قربانی وزیر در b8 ستون d را برای مات رخ در عرض هشتم کاملاً خالی می\u200cکند.', 'دام گشایشی'),
    ('reti-caro', 'دام رتی در کاروکان · قربانی وزیر در d8', 'e4 c6 d4 d5 Nc3 dxe4 Nxe4 Nf6 Qd3 e5 dxe5 Qa5+ Bd2 Qxe5 O-O-O Nxe4 Qd8+ Kxd8 Bg5+ Kc7 Bd8#', 16, 'پس از گرفتن طمع\u200cکارانهٔ …Nxe4، سفید با Qd8+ وزیر را قربانی می\u200cدهد و با کیش دوگانهٔ Bg5+ و Bd8# مات می\u200cکند.', 'دام گشایشی'),
    ('scholars', 'مات چوپانی · حملهٔ مستقیم به f7', 'e4 e5 Qh5 Nc6 Bc4 Nf6 Qxf7#', 4, 'وزیر h5 و فیل c4 هم\u200cزمان روی خانهٔ ضعیف f7 فشار می\u200cآورند؛ بی\u200cتوجهی سیاه با …Nf6 به مات فوری Qxf7# می\u200cانجامد.', 'دام گشایشی'),
    ('fools', 'مات احمق · ضعف قطر e1–h4', 'f3 e5 g4 Qh4#', 3, 'پیشروی هم\u200cزمان پیاده\u200cهای f و g قطر شاه سفید را کاملاً بی\u200cدفاع می\u200cگذارد و وزیر سیاه در حرکت دوم مات می\u200cدهد.', 'دام گشایشی'),
    ('dutch-qxh5', 'دام دفاع هلندی · قربانی وزیر در h5', 'd4 f5 Bg5 h6 Bh4 g5 Bg3 f4 e3 h5 Bd3 Rh6 Qxh5+ Rxh5 Bg6#', 10, 'وقتی سیاه برای شکار فیل g3 جناح شاه را باز می\u200cکند، 6.Bd3 و قربانی وزیر Qxh5+ رخ مدافع h6 را منحرف می\u200cکند تا Bg6# مات بدهد.', 'دام گشایشی'),
    ('dutch-fools-mate', 'دام دفاع هلندی · مات سریع وزیر روی h5', 'd4 f5 Bg5 h6 Bh4 g5 e4 gxh4 Qh5#', 6, 'پس از تعقیب فیل با …h6 و …g5، سفید با 4.e4 قطر وزیر را باز می\u200cکند و پذیرش فیل با …gxh4 به مات فوری Qh5# می\u200cرسد.', 'دام گشایشی'),
    ('caro-d4-smothered', 'کاروکان شاخهٔ اصلی · خفه\u200cمات d6', 'e4 c6 d4 d5 Nc3 dxe4 Nxe4 Nd7 Qe2 Ngf6 Nd6#', 8, 'وزیر روی e2 پیادهٔ e7 را میخکوب می\u200cکند؛ اگر سیاه با …Ngf6 اسب دیگر را گسترش دهد، Nd6# فوراً خفه\u200cمات می\u200cکند.', 'دام گشایشی'),
    ('sicilian-nb5-smothered', 'سیسیلی · خفه\u200cمات اسب در d6', 'e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 e5 Nb5 Nge7 Nd6#', 8, 'حفرهٔ d6 پس از …e5 آسیب\u200cپذیر می\u200cشود؛ گسترش اشتباه …Nge7 راه فرار شاه را می\u200cبندد و Nd6# در حرکت ششم مات می\u200cدهد.', 'دام گشایشی'),
    ('smith-morra-smothered', 'گامبی اسمیت–مورا · خفه\u200cمات d6', 'e4 c5 d4 cxd4 c3 dxc3 Nxc3 Nc6 Nf3 e6 Bc4 Nge7 Bg5 h6 Nb5 hxg5 Nd6#', 14, 'سفید فیل g5 را با 8.Nb5 رها می\u200cکند؛ پذیرش فیل با …hxg5 به خفه\u200cمات فوری Nd6# ختم می\u200cشود.', 'دام گشایشی'),
    ('fishing-pole', 'دام چوب ماهی\u200cگیری · اسپانیایی', 'e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Ng4 h3 h5 hxg4 hxg4 Ne1 Qh4 f3 g3 Rf2 Qh1#', 9, 'سیاه با …Ng4 و …h5 اسب را طعمه می\u200cگذارد تا پس از hxg4 ستون h را برای رخ و وزیر بگشاید و شبکهٔ مات بسازد.', 'دام گشایشی'),
    ('siberian', 'دام سیبری · گامبی اسمیت–مورا', 'e4 c5 d4 cxd4 c3 dxc3 Nxc3 Nc6 Nf3 e6 Bc4 Qc7 O-O Nf6 Qe2 Ng4 h3 Nd4 Nxd4 Qh2#', 15, 'اسب سیاه روی g4 و وزیر c7 به h2 چشم دارند؛ حرکت …Nd4 مدافع اصلی (Nf3) را منحرف می\u200cکند تا …Qh2# مات دهد.', 'دام گشایشی'),
    ('bodens-mate', 'مات بودن · قربانی وزیر و جفت فیل ضربدری', 'e4 e5 Nf3 d6 c3 f5 Bc4 Nf6 d4 fxe4 dxe5 exf3 exf6 Qxf6 gxf3 Nc6 f4 Bd7 Be3 O-O-O Nd2 Re8 Qf3 Bf5 O-O-O d5 Bxd5 Qxc3+ bxc3 Ba3#', 27, 'سیاه با …Qxc3+ وزیر را قربانی می\u200cدهد تا قطر a3–c1 باز شود و دو فیل در a3 و f5 شاه سفید را به شیوهٔ بودن مات کنند.', 'دام گشایشی'),
    ('traxler-qf2', 'ضدحملهٔ تراکسلر · قربانی فیل در f2', 'e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 Bc5 Nxf7 Bxf2+ Kxf2 Nxe4+ Kg1 Qh4 Nxh8 Qf2#', 9, 'سیاه در پاسخ به Nxf7 با قربانی درخشان …Bxf2+ شاه سفید را بیرون می‌کشد؛ طمع سفید با Nxh8 بلافاصله به مات …Qf2# می‌رسد.', 'دام گشایشی'),
    ('greek-gift-rh8', 'هدیهٔ یونانی · قربانی فیل h7 و رخ h8', 'e4 e6 d4 d5 Nc3 Nf6 e5 Nfd7 Nf3 Be7 Bd3 O-O h4 f6 Bxh7+ Kxh7 Ng5+ fxg5 hxg5+ Kg8 Rh8+ Kxh8 Qh5+ Kg8 g6 Rf5 Qh7+ Kf8 Qh8#', 14, 'قربانی کلاسیک Bxh7+ و سپس قربانی رخ در h8 حریم شاه سیاه را فرو می‌ریزد تا وزیر در h8 مات بدهد.', 'دام گشایشی'),
    ('philidor-legal-h3', 'مات لگال با h3 · قربانی وزیر', 'e4 e5 Nf3 Nc6 Bc4 d6 Nc3 Bg4 h3 Bh5 Nxe5 Bxd1 Bxf7+ Ke7 Nd5#', 10, 'سفید با Nxe5 وزیر خود را رها می‌کند تا با دو اسب و فیل شاه سیاه را در مرکز مات کند.', 'دام گشایشی'),
    ('greek-gift-qh8', 'هدیهٔ یونانی کلاسیک · مات وزیر روی h8', 'e4 e6 d4 d5 Nc3 Nf6 e5 Nfd7 Nf3 Be7 Bd3 O-O Bxh7+ Kxh7 Ng5+ Kg8 Qh5 Re8 Qh7+ Kf8 Qh8#', 12, 'قربانی فیل در h7 و ورود Ng5+ و Qh5 دفاع سیاه را در هم می‌شکند و به مات Qh8# می‌رسد.', 'دام گشایشی'),
)

_MATERIAL_TRAPS = (
    ('fried-liver', 'حملهٔ جگر سرخ · شکار وزیر سیاه', 'e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Nxd5 Nxf7 Kxf7 Qf3+ Kg8 Bxd5+ Qxd5 Qxd5+', 10, 'قربانی اسب در f7 شاه سیاه را بیرون می\u200cکشد. عقب\u200cنشینی اشتباه …Kg8 به سفید اجازه می\u200cدهد با Bxd5+ وزیر سیاه را شکار کند.', 'دام گشایشی'),
    ('stafford-queen-trap', 'گامبی استافورد · شکار وزیر با Bxf2+', 'e4 e5 Nf3 Nf6 Nxe5 Nc6 Nxc6 dxc6 e5 Ne4 d3 Bc5 dxe4 Bxf2+ Ke2 Bg4+ Kxf2 Qxd1', 11, 'سیاه اسب e4 را رها می\u200cکند تا پس از dxe4 با …Bxf2+ و …Bg4+ وزیر سفید را روی d1 شکار کند.', 'دام گشایشی'),
    ('french-advance-trap', 'دفاع فرانسوی پیشروی · دام Bb5+', 'e4 e6 d4 d5 e5 c5 c3 Nc6 Nf3 Qb6 Bd3 cxd4 cxd4 Nxd4 Nxd4 Qxd4 Bb5+', 12, 'پیادهٔ d4 مسموم است؛ اگر سیاه آن را با …Nxd4 و …Qxd4 بزند، کیش کشفی Bb5+ وزیر سیاه را می\u200cگیرد.', 'دام گشایشی'),
    ('noahs-ark', 'دام کشتی نوح · به دام انداختن فیل در اسپانیایی', 'e4 e5 Nf3 Nc6 Bb5 a6 Ba4 d6 d4 b5 Bb3 Nxd4 Nxd4 exd4 Qxd4 c5 Qd5 Be6 Qc6+ Bd7 Qd5 c4', 15, 'پس از گرفتن پیاده با 8.Qxd4، پیشروی\u200cهای …c5 و …c4 فیل سفید را روی b3 کاملاً در محاصره می\u200cاندازند.', 'دام گشایشی'),
    ('tarrasch-ruy', 'دام تاراش در اسپانیایی · میخکوبی ستون d', 'e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Nxe4 d4 b5 Bb3 d5 dxe5 Be6 c3 Be7 Re1 O-O Nd4 Qd7 Nxe6 fxe6 Rxe4', 22, 'پس از 11…Qd7، سفید با تعویض در e6 و سپس Rxe4 یک سوار کامل می\u200cبرد چون پیادهٔ d5 به وزیر میخکوب است.', 'دام گشایشی'),
    ('mortimer', 'دام مورتیمر · چنگال وزیر در اسپانیایی', 'e4 e5 Nf3 Nc6 Bb5 Nf6 d3 Ne7 Nxe5 c6 Ba4 Qa5+ Nc3 Qxe5', 9, 'پیادهٔ e5 در حرکت پنجم مسموم است؛ …c6 و سپس …Qa5+ هم\u200cزمان به شاه و اسب e5 حمله کرده و سوار می\u200cبرد.', 'دام گشایشی'),
    ('petrov-nc6', 'دفاع پتروف · کیش کشفی Nc6+', 'e4 e5 Nf3 Nf6 Nxe5 Nxe4 Qe2 Nf6 Nc6+', 6, 'کپی\u200cکاری سیاه با 3…Nxe4 پس از 4.Qe2 به دام می\u200cافتد؛ عقب\u200cنشینی …Nf6 با کیش کشفی Nc6+ وزیر سیاه را از دست می\u200cدهد.', 'دام گشایشی'),
    ('elephant-qgd', 'دام فیل · گامبی وزیر ردشده', 'd4 d5 c4 e6 Nc3 Nf6 Bg5 Nbd7 cxd5 exd5 Nxd5 Nxd5 Bxd8 Bb4+ Qd2 Bxd2+ Kxd2 Kxd8', 11, 'سیاه با …Nxd5 میخکوبی را نادیده می\u200cگیرد؛ پس از Bxd8، کیش …Bb4+ وزیر را پس می\u200cگیرد و سیاه یک سوار جلو می\u200cافتد.', 'دام گشایشی'),
    ('cambridge-springs', 'دام کمبریج اسپرینگز · شکار فیل g5', 'd4 d5 c4 e6 Nc3 Nf6 Bg5 Nbd7 e3 c6 Nf3 Qa5 Nd2 Bb4 Qc2 O-O Bd3 dxc4 Nxc4 Qxg5', 17, 'وزیر سیاه روی a5 با پیادهٔ d5 خطی پنهان به سوی فیل g5 دارد؛ …dxc4 هم به فیل d3 حمله می\u200cکند و هم فیل g5 را می\u200cگیرد.', 'دام گشایشی'),
    ('tennison-icbm', 'دام تنیسون (ICBM) · شکار وزیر سیاه', 'Nf3 d5 e4 dxe4 Ng5 Nf6 d3 exd3 Bxd3 h6 Nxf7 Kxf7 Bg6+ Kxg6 Qxd8', 10, 'قربانی اسب در f7 و سپس کیش فیل در g6 شاه سیاه را از دفاع وزیر d8 جدا می\u200cکند و وزیر را می\u200cبرد.', 'دام گشایشی'),
    ('vienna-rook-trap', 'گشایش وین · شکار رخ در a8', 'e4 e5 Nc3 Nf6 Bc4 Nxe4 Qh5 Nd6 Bb3 Nc6 Nb5 g6 Qf3 f5 Qd5 Qe7 Nxc7+ Kd8 Nxa8', 10, 'فشار هماهنگ وزیر و اسب روی c7 و f7 دفاع سیاه را می\u200cشکند و سفید با Nxc7+ رخ گوشه را تصاحب می\u200cکند.', 'دام گشایشی'),
    ('scandinavian-bishop-trap', 'دفاع اسکاندیناوی · محاصرهٔ فیل g6', 'e4 d5 exd5 Qxd5 Nc3 Qa5 d4 c6 Nf3 Bg4 h3 Bh5 g4 Bg6 Ne5 e6 h4 Bb4 Bd2 Nd7 Nc4 Qc7 h5', 16, 'پس از عقب\u200cراندن فیل سیاه به g6، پیشروی h4 و h5 همراه با کنترل خانه\u200cهای فرار، فیل سیاه را به دام می\u200cاندازد.', 'دام گشایشی'),
    ('qga-rook-trap', 'گامبی وزیر پذیرفته\u200cشده · شکار رخ روی قطر بلند', 'd4 d5 c4 dxc4 e3 b5 a4 c6 axb5 cxb5 Qf3', 8, 'اصرار سیاه بر نگه داشتن پیادهٔ c4 با …b5 و …c6 قطر h1–a8 را باز می\u200cکند تا 6.Qf3 رخ یا سوار ببرد.', 'دام گشایشی'),
    ('sicilian-dragon-bb5', 'سیسیلی اژدها · دام کیش Bb5+', 'e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6 Be3 Ng4 Bb5+ Bd7 Qxg4', 12, 'حملهٔ زودهنگام …Ng4 به فیل e3 با کیش میانجی Bb5+ پاسخ داده می\u200cشود و سفید اسب بی\u200cدفاع g4 را می\u200cبرد.', 'دام گشایشی'),
    ('sicilian-kan-bh6', 'سیسیلی · دام Bh6 پس از قلعه', 'e4 c5 Nf3 e6 d4 cxd4 Nxd4 Nf6 Nc3 Bb4 e5 Nd5 Qg4 O-O Bh6 g6 Bxf8', 12, 'وقتی سیاه زیر فشار Qg4 قلعه می\u200cرود، 8.Bh6 با تهدید مات در g7 سیاه را مجبور به …g6 کرده و رخ f8 را می\u200cبرد.', 'دام گشایشی'),
    ('pirc-queen-trap', 'دفاع پیرک · شکار وزیر سیاه با Ne6', 'e4 d6 d4 Nf6 Nc3 Nbd7 Bc4 g6 Nf3 Bg7 Bxf7+ Kxf7 Ng5+ Ke8 Ne6', 10, 'ترکیب کلاسیک Bxf7+ و Ng5+ شاه سیاه را به e8 برمی\u200cگرداند تا اسب در e6 وزیر سیاه را کاملاً به دام بیندازد.', 'دام گشایشی'),
    ('stafford-rook-trap', 'گامبی استافورد · شکار رخ h1', 'e4 e5 Nf3 Nf6 Nxe5 Nc6 Nxc6 dxc6 f3 Bc5 c3 Nxe4 fxe4 Qh4+ g3 Qxe4+ Be2 Qxh1', 11, 'سیاه با …Nxe4 پیادهٔ f3 را می\u200cشکند؛ پس از fxe4 کیش\u200cهای …Qh4+ و …Qxe4+ رخ سفید در h1 را می\u200cبرند.', 'دام گشایشی'),
    ('two-knights-qf3', 'دفاع دو اسب · دام Qf3 روی قطر بلند', 'e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Na5 Bb5+ c6 dxc6 bxc6 Qf3 cxb5 Qxa8', 14, 'سفید با 8.Qf3 فیل b5 را طعمه می\u200cگذارد؛ اگر سیاه با …cxb5 فیل را بزند، رخ a8 را از دست می\u200cدهد.', 'دام گشایشی'),
    ('fajarowicz-queen', 'گامبی فاجاروویچ · شکار وزیر سفید', 'd4 Nf6 c4 e5 dxe5 Ne4 a3 d6 exd6 Bxd6 g3 Nxf2 Kxf2 Bxg3+ hxg3 Qxd1', 11, 'قربانی دوتایی …Nxf2 و …Bxg3+ شاه سفید را از دفاع وزیر d1 منحرف می\u200cکند و وزیر سفید را شکار می\u200cکند.', 'دام گشایشی'),
    ('scotch-gambit-nxf7', 'گامبی اسکاتلندی · قربانی Nxf7 و Bxf7+', 'e4 e5 Nf3 Nc6 d4 exd4 Bc4 Bc5 Ng5 Nh6 Nxf7 Nxf7 Bxf7+ Kxf7 Qh5+ g6 Qxc5', 8, 'قربانی دوتایی در f7 شاه سیاه را به مرکز می‌کشاند و پس از Qh5+ فیل c5 با برتری موقعیتی پس گرفته می‌شود.', 'دام گشایشی'),
    ('french-milner-barry', 'دفاع فرانسوی · گامبی میلنر–بری', 'e4 e6 d4 d5 e5 c5 c3 Nc6 Nf3 Qb6 Bd3 cxd4 cxd4 Bd7 O-O Nxd4 Nxd4 Qxd4 Nc3 Qxe5 Re1 Qd6 Nb5 Bxb5 Bxb5+', 14, 'سفید پیادهٔ d4 را قربانی می‌دهد تا با گشودن ستون e و کیش Bxb5+ شاه سیاه را در مرکز به دام بیندازد.', 'دام گشایشی'),
    ('nakhmanson-trap', 'گامبی ناخمانسون · قربانی Nc3 و Bxf7+', 'e4 e5 Nf3 Nc6 Bc4 Nf6 d4 exd4 O-O Nxe4 Nc3 dxc3 Bxf7+ Kxf7 Qd5+ Ke8 Re1 Be7 Rxe4 d6 Bg5', 10, 'پس از قربانی اسب در c3 و فیل در f7، رخ e1 و وزیر d5 شاه سیاه را در مرکز فلج می‌کنند.', 'دام گشایشی'),
    ('sicilian-dragon-rxc3', 'سیسیلی اژدها · قربانی کیفیت Rxc2', 'e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6 Be3 Bg7 f3 O-O Qd2 Nc6 Bc4 Bd7 O-O-O Rc8 Bb3 Ne5 h4 h5 Kb1 Nc4 Bxc4 Rxc4 Nde2 b5 Bh6 Bxh6 Qxh6 b4 Nd5 Nxd5 Rxd5 Rxc2', 25, 'سیاه با قربانی کیفیت در جناح وزیر سپر شاه سفید را می‌شکند و ضدحملهٔ سهمگینی می‌سازد.', 'دام گشایشی'),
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
    catalog = (("reference", _REFERENCES, True, False), ("study", _STUDIES, True, False),
               ("classic", _EXAMPLES, True, False), ("classic", _MATERIAL_TRAPS, True, True),
               ("reference", _REFERENCE_VARIATIONS, False, False))
    for group, records, listed, material_trap in catalog:
        for key, title, sequence, setup, explanation, source in records:
            board = chess.Board()
            san = sequence.split()
            moves = tuple(board.push_san(token) for token in san)
            ends_in_mate = board.is_checkmate()
            expected_mate = False if material_trap else (not listed or key not in _PARTIAL)
            if ends_in_mate != expected_mate or not 1 <= setup < len(moves):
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
