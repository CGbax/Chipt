"""Read legal moves from a user-selected chessboard on the host's primary display."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import monotonic
import tkinter as tk

import chess


CELL = 24
MARGIN = 2
PIXELS = (CELL - 2 * MARGIN) ** 2
EMPTY = bytes(PIXELS)
CHANGE = 0.043
SCAN_INTERVAL = 0.30
PROMOTIONS = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)


def _signature(image, column, row):
    """Keep the piece silhouette and colors, excluding the square's background."""
    get = image.getpixel
    left, top = column * CELL, row * CELL
    corners = [get((left + x, top + y)) for x in (2, 3, CELL - 4, CELL - 3)
               for y in (2, 3, CELL - 4, CELL - 3)]
    background = tuple(median(channel) for channel in zip(*corners))
    result = bytearray()
    for y in range(MARGIN, CELL - MARGIN):
        for x in range(MARGIN, CELL - MARGIN):
            # Coordinate glyphs and move badges often occupy the corners.
            if (x < 8 or x >= CELL - 8) and (y < 8 or y >= CELL - 8):
                result.append(0)
                continue
            r, g, b = get((left + x, top + y))
            if max(abs(r - background[0]), abs(g - background[1]), abs(b - background[2])) < 25:
                result.append(0)
            else:
                result.append(1 + (77 * r + 150 * g + 29 * b) // 258)
    return bytes(result)


def _distance(before, after):
    if before == after:
        return 0.0
    if before == EMPTY:
        return (PIXELS - after.count(0)) / PIXELS
    if after == EMPTY:
        return (PIXELS - before.count(0)) / PIXELS
    return sum(1 if not a or not b else abs(a - b) / 340
               for a, b in zip(before, after) if a != b) / PIXELS


def _snap_axis(image, start, end, cross_start, cross_end, *, horizontal):
    """Find a regular grid near the dragged edges from color changes between squares."""
    get = image.getpixel
    extent = image.width if horizontal else image.height
    tile = (end - start) / 8
    cross = (cross_end - cross_start) / 8
    sample_points = [round(cross_start + (cell + fraction) * cross)
                     for cell in range(8) for fraction in (0.25, 0.75)]
    radius = max(3, round(tile * 0.4))
    stride = max(1, round(tile / 28))
    edges = []
    for cell in range(1, 8):
        middle = round(start + tile * cell)
        candidates = []
        for point in range(max(stride, middle - radius), min(extent - stride, middle + radius + 1)):
            near, far = point - stride, point + stride
            contrasts = []
            for sample in sample_points:
                first = get((near, sample) if horizontal else (sample, near))
                last = get((far, sample) if horizontal else (sample, far))
                contrasts.append(max(abs(a - b) for a, b in zip(first, last)))
            candidates.append((median(contrasts), point))
        if not candidates or (contrast := max(score for score, _ in candidates)) < 18:
            continue
        peaks = [point for score, point in candidates if score >= 0.9 * contrast]
        standard = median(peaks)
        if max(peaks) - min(peaks) <= max(4, stride * 3):
            edges.append((cell, standard))
    if len(edges) < 5:
        return start, end
    spacing = median((b - a) / (j - i) for index, (i, a) in enumerate(edges)
                     for j, b in edges[index + 1:])
    origin = median(coordinate - cell * spacing for cell, coordinate in edges)
    if sum(abs(coordinate - origin - cell * spacing) <= max(2, 0.07 * tile)
           for cell, coordinate in edges) < 5:
        return start, end
    first, last = round(origin), round(origin + spacing * 8)
    if (0 <= first < last <= extent and 0.88 * tile <= spacing <= 1.12 * tile
            and max(abs(first - start), abs(last - end)) <= radius):
        return first, last
    return start, end


def _calibrated_region(image, box, tracker, board):
    image = image.convert("RGB")
    left, top, right, bottom = box
    x1, x2 = _snap_axis(image, left, right, top, bottom, horizontal=True)
    y1, y2 = _snap_axis(image, top, bottom, left, right, horizontal=False)
    for region in dict.fromkeys(((x1, y1, x2, y2), box)):
        if tracker.calibrate(image.crop(region), board):
            return region
    return None


class BoardTracker:
    """Infer a single stable legal move using the actual board's piece images."""

    def __init__(self, *, flipped=False):
        self.flipped = flipped
        self.reference = None
        self.templates = defaultdict(list)
        self.pending = None
        self.mismatches = 0

    def _frame(self, image):
        from PIL import Image

        image = image.convert("RGB").resize((CELL * 8, CELL * 8), Image.Resampling.BILINEAR)
        return tuple(_signature(image, 7 - file if self.flipped else file, rank if self.flipped else 7 - rank)
                     for rank in range(8) for file in range(8))

    def _remember(self, frame, pieces):
        for square, piece in pieces.items():
            images = self.templates[piece]
            sample = frame[square]
            if not any(_distance(sample, saved) < 0.027 for saved in images):
                images.append(sample)
                del images[:-4]

    def calibrate(self, image, board):
        frame = self._frame(image)
        pieces = board.piece_map()
        self.mismatches = sum((_distance(EMPTY, sample) > CHANGE) != (square in pieces)
                              for square, sample in enumerate(frame))
        if self.mismatches:
            return False
        self.reference = frame
        self._remember(frame, pieces)
        return True

    def observe(self, image, board):
        """Return (confirmed move, aligned), waiting for two matching captures."""
        frame = self._frame(image)
        pieces = board.piece_map()
        changes = {square for square, sample in enumerate(frame)
                   if _distance(self.reference[square], sample) > CHANGE
                   and not any(_distance(sample, saved) < 0.075
                               for saved in self.templates.get(pieces.get(square), ()))}
        if not changes or len(changes) > 4:
            self.pending = None
            return None, not changes

        before = board.copy(stack=False)
        matches = []
        for move in board.legal_moves:
            if move.promotion and any(chess.Piece(kind, board.turn) not in self.templates for kind in PROMOTIONS):
                continue
            before.push(move)
            after = before.piece_map()
            before.pop()
            if changes != {sq for sq in pieces.keys() | after.keys() if pieces.get(sq) != after.get(sq)}:
                continue
            distances = []
            for square in changes:
                piece = after.get(square)
                alternatives = self.templates.get(piece, ()) if piece else (EMPTY,)
                distance = min((_distance(frame[square], ref) for ref in alternatives), default=1.0)
                # Require the old square to be visibly empty after a move.
                if distance > (0.17 if piece else 0.035):
                    break
                distances.append(distance)
            else:
                matches.append((sum(distances), move, after))

        matches.sort(key=lambda result: result[0])
        if not matches or (len(matches) > 1 and matches[1][0] - matches[0][0] < 0.023):
            self.pending = None
            return None, False
        _, move, after = matches[0]
        if self.pending != move:
            self.pending = move
            return None, True
        self.pending = None
        self.reference = frame
        self._remember(frame, after)
        return move, True


class _RegionPicker:
    """A temporary host-only window for explicitly bounding the board."""

    def __init__(self, image):
        from PIL import Image, ImageTk

        self.window = tk.Tk()
        self.window.title("Chipt — انتخاب محدودهٔ صفحهٔ شطرنج")
        self.window.configure(bg="#121722")
        self.window.resizable(False, False)
        self.rectangle = None
        self.origin = None
        self.region = None
        self.closed = False
        self.snapshot = image
        display = image.copy()
        display.thumbnail((max(320, min(1080, self.window.winfo_screenwidth() - 70)),
                           max(220, min(670, self.window.winfo_screenheight() - 180))), Image.Resampling.LANCZOS)
        self.scaling = image.width / display.width, image.height / display.height
        self.preview = ImageTk.PhotoImage(display, master=self.window)
        self.caption = tk.StringVar(master=self.window, value="از گوشهٔ بیرونی خانهٔ اول تا گوشهٔ خانهٔ آخر بکش.")
        tk.Label(self.window, textvariable=self.caption, bg="#121722", fg="#E9EFFF", padx=12, pady=10).pack(fill="x")
        self.canvas = tk.Canvas(self.window, width=display.width, height=display.height,
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack()
        self.canvas.create_image(0, 0, image=self.preview, anchor="nw")
        tk.Button(self.window, text="انصراف", command=self.close, padx=14).pack(pady=8)
        self.canvas.bind("<ButtonPress-1>", self._begin)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._finish)
        self.window.bind("<Escape>", lambda _event: self.close())
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.lift()
        self.window.attributes("-topmost", True)

    def _point(self, event):
        return (max(0, min(self.preview.width(), event.x)), max(0, min(self.preview.height(), event.y)))

    def _begin(self, event):
        self.origin = self._point(event)
        self.region = None
        if self.rectangle is not None:
            self.canvas.delete(self.rectangle)
        self.rectangle = self.canvas.create_rectangle(*self.origin, *self.origin, outline="#C3EA79", width=2)

    def _drag(self, event):
        if self.origin is not None:
            self.canvas.coords(self.rectangle, *self.origin, *self._point(event))

    def _finish(self, event):
        if self.origin is None:
            return
        x, y = self._point(event)
        left, right = sorted((x, self.origin[0]))
        top, bottom = sorted((y, self.origin[1]))
        self.origin = None
        sx, sy = self.scaling
        left, top, right, bottom = round(left * sx), round(top * sy), round(right * sx), round(bottom * sy)
        width, height = right - left, bottom - top
        if min(width, height) < 160 or abs(width - height) > 0.075 * max(width, height):
            self.caption.set("فقط مربع ۸×۸ را انتخاب کن. حاشیه، ساعت و فهرست حرکت‌ها بیرون کادر بمانند.")
            return
        self.region = (left, top, right, bottom)

    def close(self):
        if not self.closed:
            self.closed = True
            self.window.destroy()


def _grab(region):
    from PIL import ImageGrab

    return ImageGrab.grab(bbox=region)


class ScreenSync:
    """Keep captures local and report only a status and confirmed legal moves."""

    def __init__(self, *, grab=_grab, picker=_RegionPicker, clock=monotonic):
        self.grab = grab
        self.picker_factory = picker
        self.clock = clock
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="board-screen")
        self.future = self.picker = self.region = self.tracker = None
        self.next_frame = 0.0
        self.mode = "idle"
        self.message = ""
        self.unmatched = 0

    @property
    def active(self):
        return self.mode in ("preparing", "selecting", "watching")

    def begin(self, *, flipped):
        if self.active:
            return
        self.tracker = BoardTracker(flipped=flipped)
        self.unmatched = 0
        self.mode = "preparing"
        self.message = "پنجرهٔ انتخاب محدوده روی کامپیوتر باز می‌شود."
        self.future = self.pool.submit(self.grab, None)

    def stop(self, message="خواندن صفحه متوقف شد."):
        if self.picker is not None:
            self.picker.close()
        if self.future is not None:
            self.future.cancel()
        self.future = self.picker = self.region = self.tracker = None
        self.mode = "idle"
        self.message = message

    def close(self):
        self.stop("")
        self.pool.shutdown(wait=False, cancel_futures=True)

    def _poll_selection(self, board):
        picker = self.picker
        if not picker.closed:
            picker.window.update()
        if picker.closed:
            self.stop("انتخاب محدوده لغو شد.")
            return
        box, picker.region = picker.region, None
        if box is None:
            return
        # Use the same image the user selected. A move made while the
        # preview is open must be observed as a move, rather than a bad setup.
        region = _calibrated_region(picker.snapshot, box, self.tracker, board)
        if region is None:
            self.message = f"کادر تأیید نشد ({self.tracker.mismatches} خانهٔ متفاوت). جهت و چیدمان گوشی را بررسی کن و دوباره کادر بکش."
            picker.caption.set(self.message)
            return
        picker.close()
        self.picker = None
        self.region = region
        self.mode = "watching"
        self.message = "کادر تأیید شد. منتظر حرکت روی صفحهٔ کامپیوتر."
        self.next_frame = self.clock() + SCAN_INTERVAL

    def _consume_frame(self, image, board):
        if self.mode == "preparing":
            self.picker = self.picker_factory(image)
            self.mode = "selecting"
            self.message = "روی کامپیوتر، فقط مربع صفحهٔ شطرنج را مشخص کن."
        elif self.mode == "watching":
            move, aligned = self.tracker.observe(image, board)
            self.unmatched = 0 if aligned else self.unmatched + 1
            if aligned:
                self.message = "در حال خواندن حرکت‌ها از صفحهٔ کامپیوتر."
            elif self.unmatched >= 4:
                self.message = "حرکت قابل تشخیص نیست. اگر چیدمان عوض شده، تحلیلگر را همگام کن و دوباره شروع کن."
            return move
        return None

    def poll(self, board):
        if not self.active:
            return None
        try:
            if self.picker is not None:
                self._poll_selection(board)
                return None
            if self.future is not None:
                if not self.future.done():
                    return None
                future, self.future = self.future, None
                self.next_frame = self.clock() + SCAN_INTERVAL
                return self._consume_frame(future.result(), board)
            if self.clock() >= self.next_frame:
                self.future = self.pool.submit(self.grab, self.region)
        except (ImportError, OSError, RuntimeError, ValueError, tk.TclError):
            self.stop("دریافت تصویر کامپیوتر ممکن نشد. صفحهٔ اصلی را باز نگه دار و دوباره شروع کن.")
        return None
