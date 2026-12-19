"""Keep all engine searches off the Tk event loop."""

from collections import OrderedDict
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from queue import SimpleQueue
from threading import Condition, Event, Thread
from time import monotonic

import chess
import chess.engine

from .check_pressure import CHECK_PRESSURE, INITIATIVE_PLAN, PressureReport, analyze_check_pressure, preview_check_pressure
from .creative_search import continuation_hint
from .engine import AnalysisInterrupted, Candidate, EngineSession, EngineUnavailable, ScoutLines, scout_lines
from .coach import (BRILLIANT_DEPTH, MIN_REVIEW_DEPTH, MIN_SUGGESTIONS, MoveReview, drop_special_grade, needs_tactical_confirmation,
                    review_played_move)
from .defense import DefenseReport, analyze_defense, is_hopeless, needs_defense
from .fair_play import GameContext, ReplaySearchCache, review_game
from .mixed import LocalCandidate, compare_local, from_archive
from .move_database import MoveDatabase
from .initiative_book import opening_lines
from .opening_forecast import OpeningForecast, position_key
from .opening_mates import guide_roots, short_opening_mates
from .style_search import PlanReport, preview_plan, search_plan
from .tactics import TacticalScan, scan_tactics
from .training import FREE_OPENING


LOGGER = logging.getLogger(__name__)


@dataclass
class Job:
    revision: int
    board: chess.Board
    cancelled: Event = field(default_factory=Event)
    tactical: bool = False
    creative: bool = True
    check_pressure: bool = False
    berserk_tactics: bool = False
    verified_played: MoveReview | None = None
    white_opening: str = FREE_OPENING
    black_opening: str = FREE_OPENING
    target_elo: int | None = None

    @property
    def plan(self):
        if self.creative and self.berserk_tactics:
            return CHECK_PRESSURE if self.check_pressure else INITIATIVE_PLAN
        return None


@dataclass
class FairPlayJob(Job):
    context: GameContext | None = None


class AnalysisWorker:
    def __init__(self, root: Path):
        self.engine = EngineSession(root)
        self.berserk = EngineSession(root, name="Berserk")
        self.fair_play_engine = EngineSession(root, repeatable=True)
        self.forecast = OpeningForecast(root)
        self.events = SimpleQueue()
        self._condition = Condition()
        self._pending: Job | None = None
        self._active: Job | None = None
        self._closing = False
        self._cache: OrderedDict[tuple, list[Candidate]] = OrderedDict()
        self._preview_cache: OrderedDict[tuple, list[Candidate]] = OrderedDict()
        self._preview_labels: OrderedDict[tuple, str] = OrderedDict()
        self._played_cache: OrderedDict[tuple, tuple[Candidate, ...]] = OrderedDict()
        self._tactical_cache: OrderedDict[tuple, TacticalScan] = OrderedDict()
        self._defense_cache: OrderedDict[tuple, DefenseReport] = OrderedDict()
        self._pressure_cache: OrderedDict[tuple, PressureReport] = OrderedDict()
        self._plans: OrderedDict[tuple, PlanReport] = OrderedDict()
        self._plan_previews: OrderedDict[tuple, PlanReport] = OrderedDict()
        self._local_cache: OrderedDict[tuple, tuple[LocalCandidate, ...]] = OrderedDict()
        self._fair_play_cache: ReplaySearchCache = OrderedDict()
        self._failed_scout_build = None
        self._scout_retry_at = 0.0
        self._fallback_to_berserk = False
        self._primary_retry_at = 0.0
        self._database = None
        self._thread = Thread(target=self._run, name="board-analysis", daemon=True)
        self._thread.start()

    def submit(self, job: Job):
        with self._condition:
            self._interrupt_active()
            self._pending = job
            self._condition.notify()
        # Cancel any background forecast while live analysis is active so two
        # Stockfish processes never compete for 100% CPU during move input.
        self.forecast.cancel()

    def _interrupt_active(self):
        if self._active:
            self._active.cancelled.set()
            self.engine.interrupt()
            self.berserk.interrupt()
            self.fair_play_engine.interrupt()

    def cancel(self):
        self.forecast.cancel()
        with self._condition:
            self._pending = None
            self._interrupt_active()

    def close(self):
        self.forecast.close()
        with self._condition:
            self._closing = True
            self._pending = None
            self._interrupt_active()
            self._condition.notify()

    def is_alive(self):
        return self._thread.is_alive() or self.forecast.is_alive()

    def _emit(self, job, kind, payload):
        if not job.cancelled.is_set():
            self.events.put((job.revision, kind, payload))

    def _run(self):
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._closing or self._pending is not None)
                    if self._closing:
                        break
                    job = self._active = self._pending
                    self._pending = None
                try:
                    self._process(job)
                except AnalysisInterrupted:
                    pass
                except (OSError, RuntimeError, ValueError, chess.engine.EngineError) as error:
                    kind = "fair_play_error" if isinstance(job, FairPlayJob) else "error"
                    self._emit(job, kind, str(error))
                except Exception as error:
                    LOGGER.exception("Unexpected worker error")
                    kind = "fair_play_error" if isinstance(job, FairPlayJob) else "error"
                    self._emit(job, kind, str(error) or type(error).__name__)
                finally:
                    with self._condition:
                        self._active = None
        finally:
            self.engine.close()
            self.berserk.close()
            self.fair_play_engine.close()

    def _primary_engine(self):
        if getattr(self, "_fallback_to_berserk", False) and monotonic() >= getattr(self, "_primary_retry_at", 0.0):
            self._fallback_to_berserk = False
        return self.berserk if getattr(self, "_fallback_to_berserk", False) else self.engine

    def _scout_engine(self):
        if getattr(self, "_fallback_to_berserk", False):
            return None
        return getattr(self, "berserk", None)

    def _activate_fallback(self, job):
        backup = getattr(self, "berserk", None)
        if backup is None or getattr(self, "_fallback_to_berserk", False) or job.cancelled.is_set():
            return None
        try:
            info = backup.start()
        except (OSError, RuntimeError, chess.engine.EngineError):
            return None
        self._fallback_to_berserk = True
        self._primary_retry_at = monotonic() + 30.0
        self._emit(job, "engine", info)
        return info

    def _start_primary(self, job):
        active = self._primary_engine()
        try:
            return active.start()
        except (OSError, RuntimeError, chess.engine.EngineError):
            info = self._activate_fallback(job)
            if info is not None:
                return info
            raise

    def _search(self, job, board, *, depth, seconds, count=5, moves=None, first_frame=None):
        active = self._primary_engine()
        try:
            return active.analyse(
                board, depth, count, root_moves=moves, time_limit=seconds, cancel_event=job.cancelled,
                first_frame=first_frame,
            )
        except (OSError, EngineUnavailable, chess.engine.EngineError):
            if self._activate_fallback(job) is None:
                raise
            return self.berserk.analyse(
                board, depth, count, root_moves=moves, time_limit=seconds, cancel_event=job.cancelled,
                first_frame=first_frame,
            )

    @staticmethod
    def _key(board):
        # A proof of a draw can depend on the reversible history and the
        # fifty-move counter. Fresh opening transpositions share results.
        reversible = board.halfmove_clock
        history = (reversible, tuple(board.move_stack[-reversible:])) if reversible >= 4 else ()
        return position_key(board), min(board.fullmove_number, 15), history

    def _publish_lines(self, job, board, lines):
        if job.plan == INITIATIVE_PLAN:
            key = self._plan_key(self._key(board), job.plan, job.target_elo)
            report = self._plans.get(key)
            if report is None:
                report = preview_plan(board, lines, job.plan, job.cancelled)
                self._remember_plan_preview(key, report)
            self._emit(job, "style_preview_lines", (lines, report))
        else:
            self._emit(job, "early_lines", lines)
            if job.plan == CHECK_PRESSURE:
                report = self._pressure_cache.get(self._key(board))
                self._emit(job, "check_pressure_partial", report or preview_check_pressure(board, lines))

    def _lines(self, job, board, *, publish_early=False):
        key = self._key(board)
        if key in self._cache:
            self._cache.move_to_end(key)
            lines = self._cache[key]
            if publish_early and job.plan:
                self._publish_lines(job, board, lines)
            return lines
        count = min(MIN_SUGGESTIONS, board.legal_moves.count())
        first_frame = None
        if publish_early:
            def publish(lines):
                self._preview_cache[key] = lines
                self._preview_cache.move_to_end(key)
                if len(self._preview_cache) > 64:
                    self._preview_cache.popitem(last=False)
                self._publish_lines(job, board, lines)

            first_frame = (MIN_REVIEW_DEPTH, publish)
        lines = self._search(job, board, depth=17, seconds=2, first_frame=first_frame)
        if publish_early:
            ready = sum(line.depth >= MIN_REVIEW_DEPTH for line in lines)
            if ready < count:
                # Retry with fewer lines only when the first search could not reach review depth.
                retry = self._search(job, board, depth=15, seconds=1.1, count=count, first_frame=first_frame)
                if sum(line.depth >= MIN_REVIEW_DEPTH for line in retry) > ready:
                    lines = retry
        if needs_tactical_confirmation(board, lines):
            deeper = self._search(job, board, depth=BRILLIANT_DEPTH + 1, seconds=1.4, count=len(lines))
            if len(deeper) == len(lines) and min(line.depth for line in deeper) > min(line.depth for line in lines):
                lines = deeper
        if (not getattr(self, "_fallback_to_berserk", False)
                and lines and sum(line.depth >= MIN_REVIEW_DEPTH for line in lines) >= count):
            self._cache[key] = lines
            self._preview_cache.pop(key, None)
            if len(self._cache) > 64:
                old_key, _ = self._cache.popitem(last=False)
                self._local_cache.pop(old_key, None)
        return lines

    def _grade(self, job, previous, move, *, cached_only=False):
        key = self._key(previous)
        baseline = self._cache.get(key) if cached_only else self._lines(job, previous)
        if not baseline:
            return False
        bad_preview = self._preview_labels.get((key, move)) in ("Inaccuracy", "Mistake", "Blunder")
        reversal_reason = ("در ارزیابی اولیه اشتباه به نظر می‌رسید. محاسبهٔ عمیق‌تر جبران "
                           "و ایدهٔ قربانی این حرکت را تأیید کرد.")
        defense_option = None
        for detailed in (True, False):
            defense = self._defense_cache.get((key, detailed))
            if defense:
                option = next((item for item in defense.options if item.review.move == move), None)
                if option:
                    defense_option = option
                    break
        ordinary = refuted = False
        tactical_review = scout_review = plan_option = None
        for mode in ((True, True, True), (True, True, False), (False, True, True),
                     (False, True, False), (False, False, False)):
            tactical_result = self._tactical_cache.get((key, *mode))
            if tactical_result:
                scout_review = next((review for review in tactical_result.scout_brilliants if review.move == move), None)
                if scout_review:
                    break
                if move in tactical_result.refuted_offers:
                    ordinary = refuted = True
                    break
                verified = next((line for line in tactical_result.special_moves if line.move == move), None)
                if tactical_review is None and not ordinary:
                    tactical_review = verified
                ordinary |= move in tactical_result.ordinary_moves
        # A player can make a verified offer as soon as its card appears,
        # before the remaining optional branches finish.
        if not scout_review:
            plans = (INITIATIVE_PLAN, CHECK_PRESSURE) if not job.check_pressure else (CHECK_PRESSURE, INITIATIVE_PLAN)
            for plan in plans:
                report = self._cached_plan(key, plan, job.target_elo, any_elo=True)
                if report and move in report.refuted:
                    ordinary = True
                    tactical_review = None
                    break
                if report:
                    plan_option = next((o for o in report.options if o.review.move == move and (
                                        getattr(o, "speculative", False)
                                        or (not refuted and o.review.sacrifice
                                            and (o.review.label == "Brilliant" or getattr(o, "counterintuitive", False))))), None)
                    if plan_option:
                        scout_review = plan_option.review
                        break
        mate_proof = scout_review and scout_review.chain and scout_review.chain.forced_mate_in
        if defense_option and (not scout_review or defense_option.priority == 4 and not mate_proof):
            self._emit(job, "played_confirmed", replace(defense_option.review, reason=defense_option.reason))
            return True
        verified = scout_review or tactical_review
        if verified:
            confirmed = replace(verified, is_best=move == baseline[0].move)
            if (bad_preview and (confirmed.label == "Brilliant" or getattr(plan_option, "counterintuitive", False))
                    and "اشتباه به نظر می‌رسید" not in confirmed.reason):
                confirmed = replace(confirmed, reason=f"{reversal_reason} {confirmed.reason}")
            self._emit(job, "played_confirmed", confirmed)
            return True
        local_result = self._local_cache.get(key, ())
        local_review = next((item.review for item in local_result if item.move == move and item.review), None)
        if local_review:
            self._emit(job, "played_confirmed", replace(local_review, is_best=move == baseline[0].move))
            return True
        peers = baseline
        if all(line.move != move for line in baseline):
            played_key = key, move
            peers = self._played_cache.get(played_key, ())
            if peers and peers[0].depth >= MIN_REVIEW_DEPTH:
                self._played_cache.move_to_end(played_key)
            elif cached_only:
                return False
            else:
                depth = max(BRILLIANT_DEPTH, baseline[0].depth)
                peers = self._compare_played(job, previous, move, baseline, depth, 1.5, MIN_REVIEW_DEPTH)
                if peers:
                    self._played_cache[played_key] = peers
                    self._played_cache.move_to_end(played_key)
                    if len(self._played_cache) > 64:
                        self._played_cache.popitem(last=False)
        played = next((line for line in peers if line.move == move), None)
        if not played:
            return False
        certain = previous.legal_moves.count() == 1 or played.score.pov(previous.turn).mate() == 1
        if min(played.depth, peers[0].depth) < MIN_REVIEW_DEPTH and not certain:
            return False
        runner_up = peers[1] if len(peers) > 1 else None
        if ordinary:
            review = review_played_move(previous, peers[0], played, runner_up=runner_up)
            self._emit(job, "played_confirmed", drop_special_grade(review))
        else:
            review = review_played_move(previous, peers[0], played, runner_up=runner_up) if bad_preview else None
            if review and review.label == "Brilliant":
                self._emit(job, "played_confirmed", replace(review, reason=f"{reversal_reason} {review.reason}"))
            else:
                self._emit(job, "played", (previous, peers[0], played, runner_up))
        return True

    def _compare_played(self, job, board, move, controls, depth, seconds, minimum):
        roots = tuple(dict.fromkeys((*(line.move for line in controls[:2]), move)))
        lines = self._search(job, board, depth=depth, seconds=seconds, count=len(roots), moves=roots)
        if {line.move for line in lines} != set(roots):
            return ()
        depths = [line.depth for line in lines]
        if min(depths) < minimum or max(depths) - min(depths) > 1:
            return ()
        return tuple(lines)

    def _preview_grade(self, job, board, move, *, cached_only=False):
        key = self._key(board)
        lines = self._cache.get(key) or self._preview_cache.get(key)
        if not lines:
            if cached_only:
                return False
            lines = self._search(job, board, depth=13, seconds=0.55, count=min(3, board.legal_moves.count()))
        if lines and not cached_only and all(line.move != move for line in lines):
            lines = self._compare_played(job, board, move, lines, 13, 0.55, MIN_REVIEW_DEPTH)
        played = next((line for line in lines if line.move == move), None) if lines else None
        if not played or min(played.depth, lines[0].depth) < MIN_REVIEW_DEPTH:
            return False
        runner_up = lines[1] if len(lines) > 1 else None
        review = drop_special_grade(review_played_move(board, lines[0], played, runner_up=runner_up))
        identity = key, move
        self._preview_labels[identity] = review.label
        self._preview_labels.move_to_end(identity)
        if len(self._preview_labels) > 64:
            self._preview_labels.popitem(last=False)
        self._emit(job, "played_preview", review)
        return True

    def _process(self, job):
        if isinstance(job, FairPlayJob):
            result = review_game(self.fair_play_engine, job.board, job.context, job.cancelled,
                                 cache=self._fair_play_cache)
            self._emit(job, "fair_play", result)
            return
        board = job.board
        terminal = board.outcome()
        key = self._key(board)
        if not terminal and job.plan == INITIATIVE_PLAN:
            prepared = self.forecast.lookup(board)
            if prepared:
                preview_lines, preview_report = prepared
                self._emit(job, "style_preview_lines", (preview_lines, preview_report or PlanReport(job.plan, ())))
        mates = short_opening_mates(board, (), job.cancelled) if not terminal else ()
        if mates:
            self._emit(job, "opening_mates", mates)
        info = self._start_primary(job)
        self._emit(job, "engine", info)
        if job.cancelled.is_set():
            return

        if job.plan:
            cached = (self._tactical_cache.get((key, True, True, True))
                      or self._tactical_cache.get((key, False, True, True)))
            evidence = self._plan_evidence(key)
            if cached:
                cached = cached.retain_scout_brilliants(board, evidence)
            if cached or evidence:
                self._emit(job, "tactics_partial", cached or evidence)

        previous = None
        graded = False
        preview = False
        if board.move_stack:
            previous = board.copy()
            move = previous.pop()
            if job.verified_played and job.verified_played.move == move:
                self._emit(job, "played_confirmed", job.verified_played)
                graded = True
            else:
                graded = self._grade(job, previous, move, cached_only=True)
            if not graded:
                preview = self._preview_grade(job, previous, move, cached_only=True)

        lines = [] if terminal else self._lines(job, board, publish_early=True)
        if not terminal and not lines and not job.cancelled.is_set():
            lines = self._lines(job, board, publish_early=True)
        self._emit(job, "lines", lines)
        if not terminal and not mates and board.fullmove_number <= 8 and any(
                (mate := line.score.pov(board.turn).mate()) is not None
                and 0 < mate <= min(3, 9 - board.fullmove_number) for line in lines):
            mates = short_opening_mates(board, lines, job.cancelled)
            if mates:
                self._emit(job, "opening_mates", mates)
        if previous is not None and not graded and not preview and not job.cancelled.is_set():
            try:
                preview = self._preview_grade(job, previous, move)
            except (OSError, RuntimeError, ValueError, chess.engine.EngineError):
                pass
        if lines and not job.cancelled.is_set():
            baseline = tuple(lines)
            if job.plan:
                skip_auto_tactics = False
                lead = baseline[0].score.pov(board.turn)
                hopeless = is_hopeless(board, baseline)
                defense_report = None
                if hopeless and not job.cancelled.is_set():
                    defense_report = self._run_defense(job, key, baseline)
                    skip_auto_tactics = True
                has_proven_draw = isinstance(defense_report, DefenseReport) and any(o.priority >= 4 for o in defense_report.options)
                if has_proven_draw:
                    report = None
                elif job.plan == INITIATIVE_PLAN:
                    report = self._run_plan(job, key, baseline, job.plan)
                else:
                    report = self._run_check_pressure(job, key, baseline)
                if (not job.cancelled.is_set() and defense_report is None
                        and needs_defense(board, baseline)):
                    self._run_defense(job, key, baseline)
                already_brilliant = (job.plan == INITIATIVE_PLAN and report is not None and any(
                    o.sacrifice_ply == 0 and not o.speculative and (
                        o.review.label == "Brilliant" or (o.review.chain and o.review.chain.forced_mate_in)
                    ) for o in report.options
                ))
                if not job.cancelled.is_set() and (job.tactical or not (mates or skip_auto_tactics or already_brilliant)):
                    self._run_tactical_scan(job, baseline=None if job.tactical else baseline,
                                            survey=report.survey if report else ScoutLines(), use_scout=True)
            else:
                historical = ()
                if needs_defense(board, lines):
                    self._run_defense(job, key, baseline)
                else:
                    archive = self._archive(board)
                    historical = tuple(item.move for item in archive)
                    self._compare_local(job, key, lines, archive)
                    self._run_tactical_scan(job, baseline=baseline, historical=historical)
                if job.tactical and not job.cancelled.is_set():
                    self._run_tactical_scan(job, historical=historical)
            self._emit(job, "analysis_done", None)
        if previous is not None and not graded and not job.cancelled.is_set():
            try:
                graded = self._grade(job, previous, move)
            except (OSError, RuntimeError, ValueError, chess.engine.EngineError):
                graded = False
            if not graded and not preview:
                self._emit(job, "played", None)
        if (not terminal and job.plan == INITIATIVE_PLAN and not job.cancelled.is_set()
                and getattr(self, "_pending", None) is None
                and getattr(self, "forecast", None) is not None):
            self.forecast.prepare(board, job.white_opening, job.black_opening)

    @staticmethod
    def _plan_key(position, style, target_elo=None):
        return position, style, target_elo

    def _cached_plan(self, position, style, target_elo=None, *, any_elo=False):
        key = self._plan_key(position, style, target_elo)
        legacy = position, style
        for store in (getattr(self, "_plans", {}), getattr(self, "_plan_previews", {})):
            if key in store:
                return store[key]
            if target_elo is None and legacy in store:
                return store[legacy]
            if any_elo:
                for entry_key in reversed(store):
                    if len(entry_key) >= 2 and entry_key[0] == position and entry_key[1] == style:
                        return store[entry_key]
        return None

    def _plan_evidence(self, position, target_elo=None):
        report = self._cached_plan(position, INITIATIVE_PLAN, target_elo, any_elo=True)
        if not report or not report.survey.name:
            return None
        verified = tuple(option.review for option in report.options if option.nominated
                         and option.review.label == "Brilliant" and option.review.sacrifice)
        if verified:
            return TacticalScan((), (), verified, scout_name=report.survey.name,
                                scout_moves=frozenset(r.move for r in verified))
        return None

    def _continuation(self, board, style, *, lines=None, target_elo=None):
        if len(board.move_stack) < 2:
            return None
        parent = board.copy()
        parent.pop()
        played = parent.pop()
        if style == INITIATIVE_PLAN:
            cache = getattr(self, "_cache", {})
            previews = getattr(self, "_preview_cache", {})
            current = lines or cache.get(self._key(board)) or previews.get(self._key(board))
            prior = cache.get(self._key(parent)) or previews.get(self._key(parent))
            if current and (needs_defense(board, current) or prior and
                    prior[0].score.pov(parent.turn).score(mate_score=10000) -
                    current[0].score.pov(board.turn).score(mate_score=10000) > 100):
                return None
        key = self._key(parent), style
        if style == INITIATIVE_PLAN:
            report = self._cached_plan(key[0], style, target_elo, any_elo=True)
            options = (opt for opt in report.options if opt.sacrifice_ply is not None or opt.control) if report else ()
        elif style == CHECK_PRESSURE:
            report = self._pressure_cache.get(key[0])
            options = (opt for opt in report.options if not opt.proven) if report else ()
        else:
            return None
        hints = (continuation_hint(parent, board, opt.review.pv) for opt in options if opt.review.move == played)
        return max((hint for hint in hints if hint), key=lambda hint: hint.exact_move is not None, default=None)

    def _scout_survey(self, job, cached):
        if getattr(self, "_fallback_to_berserk", False):
            return ScoutLines()
        if cached and cached.has_scout and (not job.tactical or cached.detailed):
            return cached.survey
        builds = self.berserk.build_signature()
        if not builds or (builds == self._failed_scout_build and monotonic() < self._scout_retry_at):
            return ScoutLines()
        survey = scout_lines(self.berserk, job.board, job.cancelled, detailed=job.tactical)
        self._failed_scout_build = None if survey.name else builds
        self._scout_retry_at = monotonic() + 30
        return survey

    @staticmethod
    def _cache_usable(report, job, survey):
        return report and (not job.tactical or report.detailed) and (report.has_scout or not survey.name)

    def _remember_plan_preview(self, key, report):
        self._plan_previews[key] = report
        self._plan_previews.move_to_end(key)
        if len(self._plan_previews) > 24:
            self._plan_previews.popitem(last=False)

    def _run_plan(self, job, position, lines, style):
        key = self._plan_key(position, style, job.target_elo)
        def publish(result, *, partial=True):
            self._remember_plan_preview(key, result)
            self._emit(job, "style_plan_partial" if partial else "style_plan", result)

        cached = self._plans.get(key)
        survey = self._scout_survey(job, cached)
        if self._cache_usable(cached, job, survey):
            report = cached
            self._plans.move_to_end(key)
        else:
            try:
                book = tuple(dict.fromkeys((*(item.move for item in opening_lines(job.board)), *guide_roots(job.board))))
                report = search_plan(self._primary_engine(), self._scout_engine(), job.board, lines, style, job.cancelled,
                                     followup=self._continuation(job.board, style, lines=lines, target_elo=job.target_elo), on_progress=publish,
                                     book_roots=book, detailed=job.tactical, survey=survey, target_elo=job.target_elo)
            except (OSError, RuntimeError, ValueError, chess.engine.EngineError) as err:
                self._emit(job, "style_plan_error", str(err))
                return self._plan_previews.get(key)
            if job.cancelled.is_set():
                raise AnalysisInterrupted
            if position in self._cache:
                self._plans[key] = report
                if len(self._plans) > 24:
                    self._plans.popitem(last=False)
                self._plan_previews.pop(key, None)
            else:
                publish(report, partial=False)
                return report
        self._emit(job, "style_plan", report)
        return report

    def _run_check_pressure(self, job, key, lines):
        cached = self._pressure_cache.get(key)
        survey = self._scout_survey(job, cached)
        if self._cache_usable(cached, job, survey):
            report = cached
            self._pressure_cache.move_to_end(key)
        else:
            def publish(report):
                self._emit(job, "check_pressure_partial", report)

            try:
                report = analyze_check_pressure(self._primary_engine(), self._scout_engine(), job.board, lines, job.cancelled,
                                                survey=survey, followup=self._continuation(job.board, CHECK_PRESSURE),
                                                detailed=job.tactical, on_progress=publish)
            except (OSError, RuntimeError, ValueError, chess.engine.EngineError) as err:
                self._emit(job, "style_plan_error", str(err))
                return cached
            if job.cancelled.is_set():
                raise AnalysisInterrupted
            if key in self._cache:
                self._pressure_cache[key] = report
                self._pressure_cache.move_to_end(key)
                if len(self._pressure_cache) > 24:
                    self._pressure_cache.popitem(last=False)
        self._emit(job, "check_pressure", report)
        return report

    def _run_defense(self, job, key, lines):
        cache_key = key, job.tactical
        report = self._defense_cache.get(cache_key)
        if report is None:
            report = analyze_defense(self._primary_engine(), job.board, lines, job.cancelled, detailed=job.tactical)
            if job.cancelled.is_set():
                return None
            self._defense_cache[cache_key] = report
            if len(self._defense_cache) > 16:
                self._defense_cache.popitem(last=False)
        else:
            self._defense_cache.move_to_end(cache_key)
        self._emit(job, "defense", report)
        return report

    def _archive(self, board):
        examples = tuple(LocalCandidate(move, ()) for move in guide_roots(board))
        if self._database is None:
            try:
                self._database = MoveDatabase()
            except (OSError, ValueError):
                return examples
        archive = from_archive(self._database.lookup(board))
        indexed = {item.move: item for item in (*examples, *archive)}
        return tuple(indexed.values())

    def _compare_local(self, job, key, lines, archive):
        if key in self._local_cache:
            self._local_cache.move_to_end(key)
            self._emit(job, "compared", self._local_cache[key])
            return
        available = archive

        def publish(candidates):
            nonlocal available
            available = candidates
            self._emit(job, "compared_partial", candidates)

        try:
            result = compare_local(self._primary_engine(), job.board, lines, archive, job.cancelled, on_progress=publish)
        except (OSError, RuntimeError, ValueError, chess.engine.EngineError):
            self._emit(job, "comparison_unavailable", available)
            return
        if job.cancelled.is_set():
            return
        engine_moves = {line.move for line in lines}
        if key in self._cache and all(item.move in engine_moves or item.review for item in result):
            self._local_cache[key] = result
        self._emit(job, "compared", result)

    def _run_tactical_scan(self, job, *, baseline=None, historical=(), survey=None, use_scout=False):
        detailed = baseline is None
        discover = detailed or job.creative
        position = self._key(job.board)
        scout = self._scout_engine() if use_scout and (survey is None or survey.name) else None
        key = position, detailed, discover, use_scout
        previous = self._tactical_cache.get((position, False, discover, use_scout)) if detailed and use_scout else None
        plan_evidence = self._plan_evidence(position) if use_scout else None
        if key in self._tactical_cache and (not scout or self._tactical_cache[key].scout_name):
            self._tactical_cache.move_to_end(key)
            result = self._tactical_cache[key].retain_scout_brilliants(job.board, plan_evidence)
        else:
            def publish(result):
                result = result.retain_scout_brilliants(job.board, previous)
                result = result.retain_scout_brilliants(job.board, plan_evidence)
                self._emit(job, "tactics_partial", result)

            try:
                result = scan_tactics(self._primary_engine(), job.board, job.cancelled, baseline=baseline, historical=historical,
                                      discover=discover, scout=scout, survey=survey,
                                      chains=use_scout, offers_and_mates=bool(job.plan), on_progress=publish)
            except (OSError, RuntimeError, ValueError, chess.engine.EngineError) as err:
                if detailed:
                    self._emit(job, "tactics_error", str(err))
                return
            if job.cancelled.is_set():
                return
            result = result.retain_scout_brilliants(job.board, previous)
            result = result.retain_scout_brilliants(job.board, plan_evidence)
            if not scout or result.scout_name or result.chains:
                self._tactical_cache[key] = result
                if len(self._tactical_cache) > 16:
                    self._tactical_cache.popitem(last=False)
        self._emit(job, "tactics" if detailed else "tactics_auto", result)
