from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, RLock, Timer

import chess
import chess.engine


MIB = 1024 * 1024
ENGINE_TIMEOUT = 5.0
ANALYSIS_INFO = chess.engine.INFO_SCORE | chess.engine.INFO_PV


class EngineUnavailable(RuntimeError):
    """No usable local UCI process could be started."""


class AnalysisInterrupted(Exception):
    """The requested position has been superseded."""


@dataclass(frozen=True)
class EngineInfo:
    name: str
    path: Path
    threads: int
    hash_mb: int
    elo_min: int | None
    elo_max: int | None


@dataclass(frozen=True)
class Candidate:
    move: chess.Move
    score: chess.engine.PovScore
    pv: tuple[chess.Move, ...]
    depth: int


@dataclass(frozen=True, slots=True)
class ScoutLines:
    name: str | None = None
    lines: tuple[Candidate, ...] = ()


def scout_lines(engine, board, cancelled, *, detailed=False):
    """Get an unrestricted reference in the second engine's own scoring scale."""
    if cancelled.is_set():
        raise AnalysisInterrupted
    try:
        info = engine.start()
        lines = engine.analyse(
            board, depth=20 if detailed else 17,
            multipv=min(6 if detailed else 4, board.legal_moves.count()),
            time_limit=1.0 if detailed else 0.5, cancel_event=cancelled,
        )
    except (OSError, EngineUnavailable, chess.engine.EngineError):
        return ScoutLines()
    return ScoutLines(info.name, tuple(lines)) if lines else ScoutLines()


def _is_executable(path: Path) -> bool:
    if not path.is_file():
        return False
    if os.name == "nt":
        if path.suffix.casefold() != ".exe":
            return False
        binary_type = ctypes.c_uint32()
        is_binary = ctypes.windll.kernel32.GetBinaryTypeW(ctypes.c_wchar_p(str(path)), ctypes.byref(binary_type))
        # Restrict the launcher to Windows executables. CreateProcess can block
        # on a system dialog for DOS or damaged files with an .exe name.
        return bool(is_binary) and binary_type.value in {0, 6}  # SCS_32BIT_BINARY, SCS_64BIT_BINARY
    return not path.suffix and os.access(path, os.X_OK)


def _build_priority(path: Path, machine: str, avx2: bool, sse41: bool) -> tuple[int, int]:
    name = path.name.casefold()
    arm_build = any(part in name for part in ("arm64", "aarch64", "apple-silicon"))
    x86_build = any(part in name for part in ("x86-64", "x64", "avx", "bmi2", "sse"))
    arch_mismatch = (arm_build and machine in {"amd64", "x86_64"}) or (
        x86_build and machine in {"arm64", "aarch64"}
    )
    if "universal" in name:
        variant = 0
    elif "avx2" in name and avx2:
        variant = 1
    elif ("sse41" in name or "sse4.1" in name) and sse41:
        variant = 2
    elif any(part in name for part in ("avx", "vnni", "bmi2", "sse", "dotprod")):
        variant = 4
    else:
        variant = 3
    return int(arch_mismatch), variant


def _processor_features() -> tuple[str, bool, bool]:
    machine = os.environ.get("PROCESSOR_ARCHITEW6432", platform.machine()).casefold()
    avx2 = sse41 = False
    if os.name == "nt":
        feature_available = ctypes.windll.kernel32.IsProcessorFeaturePresent
        avx2 = bool(feature_available(40))  # PF_AVX2_INSTRUCTIONS_AVAILABLE
        sse41 = bool(feature_available(38))  # SSE4.2 also implies SSE4.1 and POPCNT.
    elif Path("/proc/cpuinfo").is_file():
        with suppress(OSError):
            flags = Path("/proc/cpuinfo").read_text(encoding="utf-8").split()
            avx2 = "avx2" in flags
            sse41 = "sse4_1" in flags and "popcnt" in flags
    return machine, avx2, sse41


def _engine_candidates(root: Path, name: str = "Stockfish") -> list[Path]:
    machine, avx2, sse41 = _processor_features()
    engine_folder = root / "engine"
    if name == "Berserk":
        search_paths = (*engine_folder.glob("berserk*"), *(engine_folder / "bundled-berserk").glob("berserk*"))
        paths = (path for path in search_paths if _is_executable(path))
        return sorted(paths, key=lambda path: (*_build_priority(path, machine, avx2, sse41), path.name))

    entries = list(root.iterdir())
    bundled_folder = engine_folder / "bundled-stockfish"
    launchers = {(root / filename).resolve() for filename in ("Stockfish Studio.exe", "Stockfish Phone.exe")}
    if getattr(sys, "frozen", False):
        launchers.add(Path(sys.executable).resolve())
    paths = [path for path in entries if "stockfish" in path.name.casefold()]
    for folder in [engine_folder, *(path for path in paths if path.is_dir())]:
        if folder.is_dir():
            paths.extend(folder.rglob("*"))

    candidates = {
        path for path in paths
        if _is_executable(path) and path.resolve() not in launchers
        and not path.name.casefold().startswith(("stockfish studio", "stockfish phone")) and (
            "stockfish" in path.name.casefold()
            or (path.is_relative_to(engine_folder) and path.stem.casefold() == "engine")
        )
    }
    return sorted(candidates, key=lambda path: (
        path.is_relative_to(bundled_folder),
        *_build_priority(path, machine, avx2, sse41),
        not path.is_relative_to(engine_folder),
        len(path.parts),
        str(path).casefold(),
    ))


def _available_memory() -> int | None:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_uint32),
                ("memory_load", ctypes.c_uint32),
                ("total_physical", ctypes.c_uint64),
                ("available_physical", ctypes.c_uint64),
                ("total_pagefile", ctypes.c_uint64),
                ("available_pagefile", ctypes.c_uint64),
                ("total_virtual", ctypes.c_uint64),
                ("available_virtual", ctypes.c_uint64),
                ("available_extended_virtual", ctypes.c_uint64),
            ]

        memory = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            return memory.available_physical
    else:
        with suppress(OSError, ValueError):
            pages = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return pages * page_size
    return None


def _bounded_option(option: chess.engine.Option, preferred: int) -> int:
    value = max(preferred, option.min) if option.min is not None else preferred
    return min(value, option.max) if option.max is not None else value


def _configure(engine: chess.engine.SimpleEngine, *, repeatable=False, secondary=False) -> tuple[int, int]:
    # Leave a logical CPU for the GUI. Very high thread counts diminish returns
    # for interactive searches and need more memory for each engine thread.
    detect_cpus = getattr(os, "process_cpu_count", os.cpu_count)
    cpu_count = detect_cpus() or 1
    reserve = 2 if cpu_count >= 4 else 1
    preferred_threads = max(1, min(10, cpu_count - reserve))
    memory = _available_memory()
    preferred_hash = 128 if memory is None else max(16, min(512, memory // (24 * MIB)))
    if repeatable:
        preferred_threads, preferred_hash = 1, 32
    elif secondary:
        preferred_threads, preferred_hash = min(2, preferred_threads), min(48, preferred_hash)

    thread_option = engine.options.get("Threads")
    hash_option = engine.options.get("Hash")
    threads = _bounded_option(thread_option, preferred_threads) if thread_option else 1
    hash_mb = _bounded_option(hash_option, preferred_hash) if hash_option else 0
    options: dict[str, int | bool] = {}
    if thread_option:
        options["Threads"] = threads
    if hash_option:
        options["Hash"] = hash_mb
    if "UCI_LimitStrength" in engine.options:
        options["UCI_LimitStrength"] = False
    engine.configure(options)
    return threads, hash_mb


def _open_engine(path: Path, *, name="Stockfish", repeatable=False, background=False) -> tuple[chess.engine.SimpleEngine, EngineInfo]:
    popen_options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    engine = chess.engine.SimpleEngine.popen_uci(
        [str(path)], timeout=ENGINE_TIMEOUT, cwd=path.parent, **popen_options
    )
    try:
        reported_name = engine.id.get("name", "")
        if name.casefold() not in reported_name.casefold():
            raise EngineUnavailable(f"این فایل خودش را به‌عنوان {name} معرفی نکرد: {path.name}")
        threads, hash_mb = _configure(engine, repeatable=repeatable, secondary=name == "Berserk" or background)
        # A real search verifies the CPU build and any external NNUE files,
        # which older versions may only check at their first `go` command.
        warmup = engine.analyse(chess.Board(), chess.engine.Limit(depth=1, time=0.80), info=ANALYSIS_INFO)
        if not warmup.get("pv"):
            raise EngineUnavailable(f"این موتور برای موقعیت آغازین حرکتی پیدا نکرد: {path.name}")
        elo = engine.options.get("UCI_Elo")
        return engine, EngineInfo(reported_name, path, threads, hash_mb, elo.min if elo else None, elo.max if elo else None)
    except BaseException:
        engine.close()
        raise


def _candidates(lines: list[chess.engine.InfoDict], board: chess.Board) -> list[Candidate]:
    candidates: list[Candidate] = []
    seen: set[chess.Move] = set()
    for line in lines:
        pv = tuple(line.get("pv", ()))
        score = line.get("score")
        if not pv or score is None or line.get("lowerbound") or line.get("upperbound") or pv[0] in seen:
            continue
        position = board.copy(stack=False)
        for move in pv:
            if not position.is_legal(move):
                break
            position.push(move)
        else:
            # A claimed mate in one must be checkmate on the board.
            if score.pov(board.turn).mate() == 1 and (len(pv) != 1 or not position.is_checkmate()):
                continue
            seen.add(pv[0])
            candidates.append(Candidate(pv[0], score, pv, line.get("depth", 0)))
    return candidates


def _search_result(updates, board, count, *, first_frame=None):
    """Keep score, PV and depth from the same UCI report and compare a single iteration."""
    frames = {}
    first_depth, publish = first_frame or (0, None)
    for info in updates:
        depth = info.get("depth", 0)
        rank = info.get("multipv", 1)
        if (depth > 0 and 1 <= rank <= count and info.get("pv") and info.get("score") is not None
                and not info.get("lowerbound") and not info.get("upperbound")):
            frame = frames.setdefault(depth, {})
            frame[rank] = info
            if publish is not None and depth >= first_depth and len(frame) == count:
                lines = _candidates([frame[rank] for rank in sorted(frame)], board)
                if len(lines) == count:
                    publish(lines)
                    publish = None

    partial = []
    for depth in sorted(frames, reverse=True):
        frame = frames[depth]
        if 1 not in frame:
            continue
        lines = _candidates([frame[rank] for rank in sorted(frame)], board)
        if not lines or lines[0].move != frame[1]["pv"][0]:
            continue
        if len(lines) == count:
            return lines
        if not partial:
            partial = lines
    return partial


class EngineSession:
    """Keep one local UCI process alive across positions."""

    def __init__(self, root: Path, *, repeatable: bool = False, name: str = "Stockfish", background: bool = False) -> None:
        self.root = Path(root).resolve()
        self._name = name
        self._repeatable = repeatable
        self._background = background
        self._operation_lock = RLock()
        self._state_lock = Lock()
        self._engine: chess.engine.SimpleEngine | None = None
        self._info: EngineInfo | None = None
        self._active: chess.engine.SimpleAnalysisResult | None = None
        self._generation = 0
        self._closed = False

    def start(self) -> EngineInfo:
        """Find, validate and configure the engine on the caller's worker thread."""
        with self._operation_lock:
            with self._state_lock:
                if self._closed:
                    raise EngineUnavailable("این نشست موتور بسته شده است.")
                if self._engine is not None and self._info is not None and not self._engine.returncode.done():
                    return self._info
                self._engine, self._info = None, None

            failures = []
            for path in _engine_candidates(self.root, self._name):
                with self._state_lock:
                    if self._closed:
                        raise EngineUnavailable("این نشست موتور بسته شده است.")
                try:
                    engine, info = _open_engine(path, name=self._name, repeatable=self._repeatable, background=self._background)
                except (OSError, chess.engine.EngineError, EngineUnavailable) as exc:
                    failures.append(f"{path.name}: {exc or type(exc).__name__}")
                    continue
                with self._state_lock:
                    if self._closed:
                        engine.close()
                        raise EngineUnavailable("این نشست موتور بسته شده است.")
                    self._engine, self._info = engine, info
                    return info

            if failures:
                raise EngineUnavailable(f"بارگذاری {self._name} انجام نشد.\n" + "\n".join(failures))
            raise EngineUnavailable(f"فایل اجرایی {self._name} را در پوشهٔ engine بگذارید.")

    def build_signature(self):
        """Detect a scout installed or replaced since the last attempt."""
        builds = []
        for path in _engine_candidates(self.root, self._name):
            with suppress(OSError):
                metadata = path.stat()
                builds.append((path, metadata.st_size, metadata.st_mtime_ns))
        return tuple(builds)

    def _is_interrupted(self, generation: int, cancel_event: Event | None) -> bool:
        return self._generation != generation or (cancel_event is not None and cancel_event.is_set())

    def _reset_engine(self, engine: chess.engine.SimpleEngine | None) -> None:
        with self._state_lock:
            if engine is None or self._engine is engine:
                engine = self._engine
                self._engine, self._info = None, None
        if engine is not None:
            with suppress(Exception):
                engine.close()

    def analyse(
        self,
        board: chess.Board,
        depth: int,
        multipv: int = 5,
        *,
        root_moves: tuple[chess.Move, ...] | None = None,
        time_limit: float | None = None,
        cancel_event: Event | None = None,
        first_frame: tuple[int, Callable[[list[Candidate]], None]] | None = None,
    ) -> list[Candidate]:
        """Return scored lines and optionally publish an earlier complete iteration."""
        if depth < 1 or multipv < 1 or (time_limit is not None and time_limit <= 0):
            raise ValueError("عمق، تعداد خط‌ها و زمان تحلیل باید مثبت باشند.")
        if not board.is_valid():
            raise ValueError("موقعیت صفحه برای تحلیل معتبر نیست.")
        if board.is_game_over() or root_moves == ():
            return []
        if root_moves is not None and any(not board.is_legal(move) for move in root_moves):
            raise ValueError("یکی از حرکت‌های درخواستی در این موقعیت قانونی نیست.")

        for attempt in range(2):
            with self._operation_lock:
                with self._state_lock:
                    generation = self._generation
                    if self._is_interrupted(generation, cancel_event):
                        raise AnalysisInterrupted
                self.start()
                with self._state_lock:
                    engine = self._engine
                    if engine is None or self._is_interrupted(generation, cancel_event):
                        raise AnalysisInterrupted

                available_moves = len(root_moves) if root_moves is not None else board.legal_moves.count()
                multipv_option = engine.options.get("MultiPV")
                line_count = _bounded_option(multipv_option, min(multipv, available_moves)) if multipv_option else None
                watchdog = None
                timed_out = Event()

                def close_unresponsive_engine() -> None:
                    timed_out.set()
                    self._reset_engine(engine)

                try:
                    analysis = engine.analysis(
                        board,
                        chess.engine.Limit(depth=depth, time=time_limit),
                        multipv=line_count,
                        root_moves=root_moves,
                        info=ANALYSIS_INFO,
                        game=object() if self._repeatable else None,
                    )
                    with self._state_lock:
                        self._active = analysis
                        if self._is_interrupted(generation, cancel_event):
                            analysis.stop()
                    if time_limit is not None:
                        # Keep the UCI time limit for production searches and only
                        # discard the process if it stops responding altogether.
                        watchdog = Timer(time_limit + ENGINE_TIMEOUT, close_unresponsive_engine)
                        watchdog.daemon = True
                        watchdog.start()
                    candidates = _search_result(analysis, board, line_count or 1, first_frame=first_frame)
                    analysis.wait()
                except (chess.engine.EngineError, OSError):
                    self._reset_engine(engine)
                    with self._state_lock:
                        if self._is_interrupted(generation, cancel_event):
                            raise AnalysisInterrupted from None
                    if attempt == 0:
                        continue
                    if timed_out.is_set():
                        raise TimeoutError(f"{self._name} در زمان تعیین‌شده پاسخ نداد.") from None
                    raise
                finally:
                    if watchdog is not None:
                        watchdog.cancel()
                    with self._state_lock:
                        self._active = None

                with self._state_lock:
                    if self._is_interrupted(generation, cancel_event):
                        raise AnalysisInterrupted
                return candidates
        return []

    def play_at_elo(
        self,
        board: chess.Board,
        target_elo: int,
        *,
        time_limit: float = 0.18,
        cancel_event: Event | None = None,
    ) -> chess.Move | None:
        """Ask the engine for one move calibrated to target_elo, then restore full strength."""
        if board.is_game_over() or not board.is_valid():
            return None
        with self._operation_lock:
            with self._state_lock:
                generation = self._generation
                if self._is_interrupted(generation, cancel_event):
                    raise AnalysisInterrupted
            self.start()
            with self._state_lock:
                engine = self._engine
                if engine is None or self._is_interrupted(generation, cancel_event):
                    raise AnalysisInterrupted

            limit_opt = engine.options.get("UCI_LimitStrength")
            elo_opt = engine.options.get("UCI_Elo")
            skill_opt = engine.options.get("Skill Level")
            apply_opts: dict[str, int | bool] = {}
            restore: dict[str, int | bool] = {}
            depth_cap: int | None = None

            if limit_opt is not None and elo_opt is not None and target_elo >= elo_opt.min:
                apply_opts["UCI_LimitStrength"] = True
                apply_opts["UCI_Elo"] = _bounded_option(elo_opt, target_elo)
                restore["UCI_LimitStrength"] = False
            elif skill_opt is not None:
                if limit_opt is not None:
                    apply_opts["UCI_LimitStrength"] = False
                    restore["UCI_LimitStrength"] = False
                skill = max(0, min(20, round((target_elo - 600) / 95)))
                apply_opts["Skill Level"] = _bounded_option(skill_opt, skill)
                restore["Skill Level"] = _bounded_option(skill_opt, 20)
                depth_cap = max(3, min(10, (target_elo - 400) // 130))
            else:
                return None

            try:
                engine.configure(apply_opts)
                result = engine.play(
                    board,
                    chess.engine.Limit(time=time_limit, depth=depth_cap),
                    game=object() if self._repeatable else None,
                )
                move = result.move
                with self._state_lock:
                    if self._is_interrupted(generation, cancel_event):
                        raise AnalysisInterrupted
                return move if move is not None and board.is_legal(move) else None
            except (chess.engine.EngineError, OSError):
                self._reset_engine(engine)
                with self._state_lock:
                    if self._is_interrupted(generation, cancel_event):
                        raise AnalysisInterrupted from None
                return None
            finally:
                if restore and self._engine is engine:
                    try:
                        engine.configure(restore)
                    except (chess.engine.EngineError, OSError):
                        self._reset_engine(engine)

    def interrupt(self) -> None:
        """Stop the active search. Safe to call from the GUI thread."""
        with self._state_lock:
            self._generation += 1
            active = self._active
        if active is not None:
            with suppress(RuntimeError, chess.engine.EngineError, OSError):
                active.stop()

    def close(self) -> None:
        """Terminate the process, including any analysis in progress."""
        with self._state_lock:
            self._closed = True
            self._generation += 1
            engine, self._engine, self._info = self._engine, None, None
        if engine is not None:
            engine.close()
