"""Acceptance positions for the two attacking styles, with the bundled Stockfish."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
from threading import Event
from time import monotonic
from unittest.mock import Mock, patch

import chess
import chess.engine
import pytest

from chess_analyzer.check_pressure import (CHECK_PRESSURE, INITIATIVE_PLAN, PressureReport, _check_sequence,
                                           analyze_check_pressure, ordered_pressure, preview_check_pressure)
from chess_analyzer.coach import DEFAULT_BAND, review_played_move
from chess_analyzer.defense import analyze_defense, needs_defense, prove_perpetual_checks
from chess_analyzer.engine import Candidate, EngineSession, EngineUnavailable, ScoutLines
from chess_analyzer.initiative_book import BOOK_MOVES, opening_lines
from chess_analyzer.initiative_features import FEATURE_NAMES, extract_features, mirror_move
from chess_analyzer.initiative_model import MODEL_PATH, score_setup, score_strike
from chess_analyzer.opening_forecast import position_key
from chess_analyzer.practice import material
from chess_analyzer.sacrifice_chains import describe_chain, prove_mate
from chess_analyzer.sacrifice_plans import sacrifice_plan, tactical_acceptances
from chess_analyzer.sacrifice_verification import verify_sacrifice
from chess_analyzer.session import AnalysisSession
from chess_analyzer.style_search import PlanReport, _direct_option, _recheck_recovery, preview_plan, search_plan
from chess_analyzer.tactics import TacticalScan
from chess_analyzer.worker import AnalysisWorker, Job
from tools.train_initiative_model import CORPUS_PATH, load_games, split_games


ROOT = Path(__file__).resolve().parents[1]
ALBIN = "d4 d5 c4 e5 dxe5 d4 e3 Bb4+ Bd2"
LASKER = ALBIN + " dxe3 Bxb4 exf2+ Ke2"
DAMIANO = "e4 e5 Nf3 f6"
KING_HUNT = DAMIANO + " Nxe5 fxe5 Qh5+ Ke7 Qxe5+ Kf7 Bc4+ d5 Bxd5+ Kg6"
HUNT_FINISH = " h4 h5 Bxb7 Bxb7 Qf5+ Kh6 d4+ g5 Qf7 Qe7 hxg5+ Qxg5 Rxh5#"
STEINITZ_DEVELOPMENT = "e4 e5 Nf3 Nc6 Bb5 d6 d4 exd4 Nxd4 Ne7 Nc3 Bd7"
STEINITZ = STEINITZ_DEVELOPMENT + " Be3 a6 Bc4 Na5"
LONDON = (
    "d4 d5 Bf4 e6 e3 Nf6 Bb5+ c6 Be2 b5 Nd2 Nbd7 Ngf3 h6 a4 Qb6 a5 Qd8 O-O Ne4 Nxe4 Nf6 "
    "Nc3 Ba6 Ne5 Nd7 Nxc6 b4 Nxd8 Kxd8 Bxa6 Bc5 Nxd5 Bxd4 Bc7+ Ke8 Qxd4 Nf6 "
    "Nxf6+ Kf8 Rfd1 gxf6 Qxf6 Rg8 Bd6+ Ke8 Qe7#"
)
QUEENS_GAMBIT = (
    "d4 d5 c4 dxc4 Nc3 Nf6 Qa4+ b5 Qxb5+ Bd7 Qxc4 Be6 Qc5 c6 Bf4 Qb6 Na4 Qa6 Qc2 Qb5 Nc5 Bd5 "
    "e4 Qb4+ Bd2 Bxe4 Nxe4 Qb6 Nxf6+ exf6 O-O-O Nd7 Bc4 O-O-O Nf3 Re8 Bh6 Rd8 Bg5 Kb7 Bf4 Be7 "
    "d5 Nb8 Qa4 Rd6 Bxd6 Bxd6 dxc6+ Kc8 Rxd6 Rf8 Ng5 Qc7 Ba6+ Qb7 cxb7+ Kc7 Ne6+ Kxd6 Rd1+ Kxe6 Qe4#"
)
BISHOPS_OPENING = (
    "e4 e5 Bc4 Bc5 d3 d6 Nf3 Nf6 Bg5 Nc6 h3 Be6 Bxe6 fxe6 Nc3 O-O Na4 Bb4+ c3 Ba5 b4 Bb6 "
    "Nxb6 axb6 Qb3 Qe7 O-O Rad8 a3 Rde8 Rfe1 h6 Bh4 g5 Bg3 b5 d4 exd4 cxd4 Nh5 Bh2 Rf4 "
    "Bxf4 Nxf4 d5 Nd4 Nxd4 Qf6 Nxb5 Ne2+ Rxe2 Qxa1+ Kh2 Qe5+ g3 Qa1 dxe6 Qf1 e7+ Kh7 "
    "Qf7+ Kh8 Qxe8+ Kg7 Qf8+ Kh7 Qf7+ Kh8 e8=Q#"
)
CARO_KANN = (
    "e4 c6 Nc3 d5 Qf3 d4 Bc4 Nf6 e5 dxc3 exf6 cxd2+ Bxd2 Qd4 Bxf7+ Kxf7 fxg7+ Kxg7 Bc3 c5 "
    "Qg3+ Kf7 Qf3+ Qf6 Bxf6 exf6 Qe4 Bd6 O-O-O Be7 Nf3 Nc6 Rhe1 Kf8 Qc4 Rg8 Rxe7 Nxe7 Rd8+ "
    "Kg7 Rxg8+ Nxg8 Qe4 a5 Qe8 b6 Qc6 h5 Nh4 Ne7 Qxa8 Be6 Qe8 Bxa2 Qxe7+ Bf7 Nf5+ Kg6 Nd6 Bd5 "
    "f4 h4 Ne8 Bxg2 Qxf6+ Kh7 Qg7#"
)
SCANDINAVIAN = (
    "e4 d5 exd5 Qxd5 Nc3 Qe5+ Be2 Bg4 d4 Bxe2 Qxe2 Qxe2+ Kxe2 Nc6 Nf3 Nf6 Bf4 O-O-O "
    "Rhd1 e5 Nxe5 Nxd4+ Kf1 Bb4 Nxf7 Nf3 Rxd8+ Rxd8 Nxd8 Nd2+ Bxd2 Kxd8 "
    "a3 Bc5 b4 Bd4 Rd1 Ng4 Be3 Nxe3+ fxe3 c5 bxc5 Ke7 Rxd4 Kf6 Rd7 h5 "
    "Rxb7 g6 c6 h4 c7 h3 c8=Q hxg2+ Kxg2 g5 Rxa7 g4 Qxg4 Ke5 Qd4+ Kf5 "
    "Ra5+ Kg6 Qb6+ Kf7 Ra7+ Ke8 Qb8#"
)


def position(notation):
    board = chess.Board()
    play(board, notation)
    return board


def play(board, notation):
    return tuple(board.push_san(san) for san in notation.split())


def candidate(board, notation, cp):
    pv = play(board.copy(), notation)
    return Candidate(pv[0], chess.engine.PovScore(chess.engine.Cp(cp), board.turn), pv, 17)


def london_before(number):
    return position(" ".join(LONDON.split()[:2 * (number - 1)]))


def before(notation, number, color=chess.WHITE):
    return position(" ".join(notation.split()[:2 * (number - 1) + (color == chess.BLACK)]))


@pytest.fixture(scope="module")
def stockfish():
    engine = EngineSession(ROOT, repeatable=True)
    try:
        engine.start()
    except EngineUnavailable as error:
        pytest.skip(str(error))
    try:
        yield engine
    finally:
        engine.close()


@pytest.fixture
def independent_search():
    with ExitStack() as stack:
        for source in ("opening_mates.attacking_examples", "session.attacking_examples",
                       "style_search.opening_lines", "initiative_book.opening_lines"):
            stack.enter_context(patch(f"chess_analyzer.{source}", return_value=()))
        yield


@pytest.fixture(params=(False, True), ids=("normal", "without_study_data"))
def study_sources(request):
    if request.param:
        request.getfixturevalue("independent_search")


def actual(engine, board):
    return tuple(engine.analyse(board, depth=20, multipv=4, time_limit=2.0))


def initiative(engine, board, baseline):
    return search_plan(engine, None, board, baseline, INITIATIVE_PLAN, Event())


def pressure(engine, board, baseline):
    return analyze_check_pressure(engine, None, board, baseline, Event(), survey=ScoutLines())


def rendered(board, baseline, report, plan, *, scan=None, defense=None, return_cards=False):
    with patch("chess_analyzer.session.AnalysisWorker"):
        session = AnalysisSession(ROOT)
        try:
            session.worker.forecast.lookup.return_value = None
            session._install_main_line(board.root(), board.move_stack, "benchmarks", cursor=len(board.move_stack))
            session.creative_plan_value.set(plan)
            session._preferences_changed(None)
            session.lines = baseline
            session.analysis_status = "ready"
            session.tactical_result = scan
            session.defense_result = defense
            if plan == INITIATIVE_PLAN:
                session.plan_result = report
            else:
                session.pressure_result = report
            session._draw_lines()
            assert len(session.arrows) == len(session.card_rows)
            return (session.display_moves if return_cards else session.card_rows), session.pressure_label
        finally:
            session.close()


def test_tc01_lasker_underpromotion_wins_the_queen(stockfish, study_sources):
    board = position(LASKER)
    baseline = actual(stockfish, board)
    for mode, search in ((INITIATIVE_PLAN, initiative), (CHECK_PRESSURE, pressure)):
        rows, _ = rendered(board, baseline, search(stockfish, board, baseline), mode)
        first = rows[0]
        assert first["san"] == "fxg1=N+"
        assert first["grade"] == "Brilliant"
        assert first["sacrifice"]["material_cost"] == 600
        assert "Rxg1" in first["pv"] and "Bg4+" in first["pv"] and "Qxd1+" in first["pv"]
        assert all(row["san"] != "fxg1=Q" for row in rows)


def test_underpromotion_rechecks_a_shallow_live_frame():
    board = position(LASKER)
    promoted = candidate(board, "fxg1=N+ Ke1 Qh4+ g3 Qe4+", 760)
    queen = candidate(board, "fxg1=Q Qxd8+ Kxd8 Rxg1", 0)
    initial = Candidate(promoted.move, promoted.score, promoted.pv, 13)
    with patch.object(EngineSession, "analyse", side_effect=[(promoted, queen), ()]) as search:
        offer, rejected = verify_sacrifice(EngineSession(ROOT), board, initial, initial, {}, Event())
    assert not rejected and offer.review.label == "Brilliant"
    assert offer.review.sacrifice.material_cost == 600
    assert search.call_args_list[0].kwargs["root_moves"] == (promoted.move, queen.move)
    assert search.call_args_list[0].kwargs["time_limit"] >= 2.2
    empty = PlanReport(INITIATIVE_PLAN, ())
    scan = TacticalScan((), (), (offer.review,))
    rows, _ = rendered(board, (initial,), empty, INITIATIVE_PLAN, scan=scan)
    assert rows[0]["san"] == "fxg1=N+" and rows[0]["grade"] == "Brilliant"
    assert rows[0]["sacrifice"]["material_cost"] == 600


def test_tc02_lasker_releases_the_attacked_bishop(stockfish, study_sources):
    board = position(ALBIN)
    move = board.parse_san("dxe3")
    after = board.copy()
    after.push(move)
    assert not board.gives_check(move)
    assert after.parse_san("Bxb4") in tactical_acceptances(board, move, after)
    baseline = actual(stockfish, board)
    for mode, search in ((INITIATIVE_PLAN, initiative), (CHECK_PRESSURE, pressure)):
        rows, _ = rendered(board, baseline, search(stockfish, board, baseline), mode)
        assert [row["san"] for row in rows] == ["dxe3"]
        assert "Bxb4" in rows[0]["lesson"]
        assert "exf2+" in rows[0]["pv"]


def test_tc03_damiano_knight_offer_checks_acceptance_and_decline(stockfish, study_sources):
    board = position(DAMIANO)
    baseline = actual(stockfish, board)
    for mode, search in ((INITIATIVE_PLAN, initiative), (CHECK_PRESSURE, pressure)):
        rows, _ = rendered(board, baseline, search(stockfish, board, baseline), mode)
        first = rows[0]
        assert first["san"] == "Nxe5" and first["grade"] == "Brilliant"
        assert first["sacrifice"]["acceptance"] == "fxe5"
        assert all(san in first["pv"] for san in ("Qh5+", "Qxe5+", "Bc4+", "Bxd5+"))
        assert any(reply in first["lesson"] for reply in ("Qe7", "Ne7", "Nc6"))


def test_tc04_damiano_bridges_preserve_a_conditional_mate(stockfish, study_sources):
    board = position(KING_HUNT)
    pv = play(board.copy(), HUNT_FINISH)
    sequence = _check_sequence(board, pv)
    assert sequence.ends_in_mate and sequence.bridges == 1
    baseline = actual(stockfish, board)
    rows, _ = rendered(board, baseline, pressure(stockfish, board, baseline), CHECK_PRESSURE)
    bridge = next(row for row in rows if row["san"] == "h4")
    assert "h5" in bridge["lesson"] and "h6" in bridge["lesson"]
    assert all(san in bridge["pv"] for san in ("Bxb7", "Qf7", "Rxh5#"))
    for prefix, root in (("h4 h5", "Bxb7"),
                         ("h4 h5 Bxb7 Bxb7 Qf5+ Kh6 d4+ g5", "Qf7")):
        next_board = position(f"{KING_HUNT} {prefix}")
        baseline = actual(stockfish, next_board)
        report = pressure(stockfish, next_board, baseline)
        first = ordered_pressure(next_board, report, DEFAULT_BAND)[0]
        assert first.review.san == root
        if root == "Qf7":
            assert first.sequence.ends_in_mate and (first.review.score.pov(chess.WHITE).mate() or 0) > 0


def test_tc05_live_book_setups_and_lasker_continuation(stockfish):
    assert BOOK_MOVES == 14
    for notation, setup in (("e4 e5 Nf3 Nc6 Bc4 Bc5", "b4"),
                            ("d4 d5 Nf3 Nf6 e3 e6", "Bd3"),
                            ("d4 d5 c4 e5 dxe5 d4 e3", "Bb4+")):
        board = position(notation)
        assert any(entry.move == board.parse_san(setup) and entry.target_motif for entry in opening_lines(board))
        baseline = actual(stockfish, board)
        report = initiative(stockfish, board, baseline)
        rows, _ = rendered(board, baseline, report, INITIATIVE_PLAN)
        assert setup in {row["san"] for row in rows}
        assert all(row["score"] and row["assessment"] in ("initiative_book", "style_plan", "sacrifice_chain")
                   for row in rows)
    board = position(ALBIN + " dxe3 Bxb4")
    baseline = actual(stockfish, board)
    report = initiative(stockfish, board, baseline)
    setup = next(option for option in report.options if option.review.san == "exf2+")
    assert setup.sacrifice_ply == 2 and "7...fxg1=N+" in setup.role
    worker = AnalysisWorker.__new__(AnalysisWorker)
    worker._plans = {(worker._key(board), INITIATIVE_PLAN): report}
    worker._plan_previews = OrderedDict()
    for move in setup.review.pv[:2]:
        board.push(move)
    followup = worker._continuation(board, INITIATIVE_PLAN)
    assert board.san(followup.exact_move) == "fxg1=N+"


def test_initiative_book_fields_are_independently_optional():
    board = chess.Board()
    records = (
        ("e2e4", "A", "A"),
        ("d2d4", "B", "B", "motif"),
        ("c2c4", "C", "C", "motif", [7, 9]),
        ("b2b4", "D", "D", "motif", [7, 10], False),
    )
    with patch("chess_analyzer.initiative_book._positions", return_value={board.epd(): records}):
        assert [(line.target_motif, line.target_window, line.screened) for line in opening_lines(board)] == [
            ("", (6, 14), True), ("motif", (6, 14), True), ("motif", (7, 9), True), ("motif", (7, 10), False)
        ]


def test_tc06_dry_endgame_has_no_cards_in_either_style():
    board = chess.Board("8/5pk1/4p3/8/8/4P3/5PK1/8 w - - 0 43")
    lines = (candidate(board, "Kf3 Kf6 Kg4", 9), candidate(board, "Kg3 Kf6", 6))
    for plan, report in ((INITIATIVE_PLAN, preview_plan(board, lines, INITIATIVE_PLAN, Event())),
                         (CHECK_PRESSURE, preview_check_pressure(board, lines))):
        rows, status = rendered(board, lines, report, plan)
        assert not rows
        assert "مسیر سالمی" in status
    winning = (candidate(board, "Kf3 Kf6 Kg4", 350),)
    assert not preview_plan(board, winning, INITIATIVE_PLAN, Event()).options


def test_tc16a_scandinavian_adapts_after_kf1_without_blunder_or_stall(stockfish):
    board = before(SCANDINAVIAN, 12, chess.BLACK)
    baseline = actual(stockfish, board)
    start = monotonic()
    report = initiative(stockfish, board, baseline)
    elapsed = monotonic() - start
    defense = analyze_defense(stockfish, board, baseline, Event()) if needs_defense(board, baseline) else None
    rows, _ = rendered(board, baseline, report, INITIATIVE_PLAN, defense=defense)
    assert rows and rows[0]["san"] != "Bb4"
    assert elapsed < 4.5
    anchor = max(line.score.pov(board.turn).score(mate_score=10000) for line in baseline)
    cards, _ = rendered(board, baseline, report, INITIATIVE_PLAN, defense=defense, return_cards=True)
    assert all(anchor - card.review.score.pov(board.turn).score(mate_score=10000) <= 75 for card in cards)


@pytest.mark.parametrize("number", [13, 17, 21, 24, 30])
def test_tc16b_scandinavian_pivots_to_defense_without_empty_cards(stockfish, number):
    board = before(SCANDINAVIAN, number, chess.BLACK)
    baseline = actual(stockfish, board)
    report = initiative(stockfish, board, baseline)
    defense = analyze_defense(stockfish, board, baseline, Event()) if needs_defense(board, baseline) else None
    rows, status = rendered(board, baseline, report, INITIATIVE_PLAN, defense=defense)
    assert rows
    assert all("دفاع اولیه" not in row["role"] for row in rows)
    assert "پیدا نشد" not in status
    assert all(row["san"] in {board.san(move) for move in board.legal_moves} for row in rows)


def test_tc16c_continuation_resets_when_opponent_refutes_previous_plan():
    board = position("e4 e5 Nf3 Nc6")
    parent = position("e4 e5")
    parent_line = candidate(parent, "Nf3 Nc6 Bc4", 50)
    worker = AnalysisWorker.__new__(AnalysisWorker)
    worker._plans = {(worker._key(parent), INITIATIVE_PLAN): preview_plan(parent, (parent_line,), INITIATIVE_PLAN, Event())}
    worker._plan_previews = {}
    worker._cache = {worker._key(parent): (parent_line,)}
    worker._preview_cache = {}
    healthy = (candidate(board, "Bc4 Bc5", 40),)
    followup = worker._continuation(board, INITIATIVE_PLAN, lines=healthy)
    assert followup is not None and board.san(followup.exact_move) == "Bc4"
    refuted = (candidate(board, "Bc4 Bc5", -150),)
    assert worker._continuation(board, INITIATIVE_PLAN, lines=refuted) is None


def test_tc16e_deadline_expiry_in_immediate_does_not_raise():
    board = position(DAMIANO)
    offer = replace(candidate(board, "Nxe5 fxe5 Qh5+", 320), depth=14)
    quiet = replace(candidate(board, "Bc4 Nc6", 120), depth=14)
    clock = iter([0.0, 0.0, 0.0, 3.0, 3.6, 3.6, 3.6, 3.6, 3.6, 3.6])
    engine = Mock()
    engine.analyse.return_value = (replace(offer, depth=17), replace(quiet, depth=17))
    with patch("chess_analyzer.style_search.monotonic", side_effect=lambda: next(clock, 10.0)):
        report = search_plan(engine, None, board, (offer, quiet), INITIATIVE_PLAN, Event(), survey=ScoutLines())
    assert report.plan == INITIATIVE_PLAN


def test_tc17a_exchange_sac_and_brilliant_mate_priority():
    board = position("Nf3 c5 g4 d5 Bh3 h5 Ne5 f6 Ng6 Rh6 Nxf8 Kxf8 d4 g5 f4 hxg4 Bg2 g3 Qd3 gxh2 fxg5 fxg5 Bxg5 Rh8 Nc3 c4 Qg6 Qc7 Rf1+ Nf6")
    sac = Candidate(board.parse_san("Rxf6+"), chess.engine.PovScore(chess.engine.Mate(4), chess.WHITE),
                    play(board.copy(), "Rxf6+ exf6 Qxf6+ Kg8 Bxd5+ Kh7 Qh6#"), 18)
    plain = Candidate(board.parse_san("Bxd5"), chess.engine.PovScore(chess.engine.Mate(3), chess.WHITE),
                      play(board.copy(), "Bxd5 Qg3+ Kd2 Nd7 Qf7#"), 18)
    witness = sacrifice_plan(board, sac.pv, verified_compensation=True, sacrifice_ply=0)
    assert witness is not None and witness.piece == chess.ROOK and witness.cost == 80
    after = board.copy()
    after.push(sac.move)
    take = Candidate(after.parse_san("exf6"), chess.engine.PovScore(chess.engine.Mate(-3), chess.BLACK),
                     play(after.copy(), "exf6 Qxf6+ Kg8 Bxd5+ Kh7 Qh6#"), 18)
    engine = Mock()
    engine.analyse.side_effect = [(take,), ()]
    verified, rejected = verify_sacrifice(engine, board, plain, sac, tactical_acceptances(board, sac.move, after), Event())
    assert verified and not rejected and verified.review.label == "Brilliant"
    offer_opt = replace(_direct_option(board, verified), control=plain)
    plain_opt = preview_plan(board, (plain,), INITIATIVE_PLAN, Event()).options[0]
    rows, _ = rendered(board, (plain, sac), PlanReport(INITIATIVE_PLAN, (plain_opt, offer_opt)), INITIATIVE_PLAN)
    assert rows[0]["san"] == "Rxf6+" and rows[0]["grade"] == "Brilliant"


def test_tc17b_scandinavian_bxh2_brilliant_and_phone_launcher(stockfish, independent_search):
    launcher = (ROOT / "Start-Phone.cmd").read_text(encoding="utf-8")
    assert "--phone-only" in launcher
    board = position("e4 d5 exd5 Nf6 c4 c5 Nc3 e6 Qf3 exd5 Nxd5 Nxd5 cxd5 Bd6 Bc4 O-O Ne2 Nd7 O-O")
    baseline = actual(stockfish, board)
    report = initiative(stockfish, board, baseline)
    rows, _ = rendered(board, baseline, report, INITIATIVE_PLAN)
    assert rows and rows[0]["san"] == "Qh4" and all(row["san"] != "Bxh2+" for row in rows)


def test_tc18a_tal_dark_forest_finds_tal_larsen_nd5(stockfish, independent_search):
    board = chess.Board("rqb2rk1/3nbppp/p2pp3/6P1/1p1BPP2/2NB1Q2/PPP4P/2KR3R w - - 0 16")
    baseline = actual(stockfish, board)
    report = initiative(stockfish, board, baseline)
    rows, _ = rendered(board, baseline, report, INITIATIVE_PLAN)
    assert rows and any(row["san"] == "Nd5" for row in rows), [(r["san"], r["role"], r["score"]) for r in rows]
    nd5 = next(row for row in rows if row["san"] == "Nd5")
    assert nd5["grade"] != "Blunder" and ("تال" in nd5["role"] or nd5["grade"] == "Brilliant")


def test_tc18b_tal_dark_forest_finds_botvinnik_tal_nf4(stockfish, independent_search):
    board = chess.Board("2r3k1/pp4bp/3p2p1/3Ppb1n/1qr5/2N1B1PP/PP2QPBK/R1R5 b - - 0 21")
    baseline = actual(stockfish, board)
    report = initiative(stockfish, board, baseline)
    rows, _ = rendered(board, baseline, report, INITIATIVE_PLAN)
    assert rows and rows[0]["san"] == "Nf4", [(r["san"], r["role"], r["score"]) for r in rows]
    assert "تال" in rows[0]["role"] or rows[0]["grade"] == "Brilliant"


def test_tc18c_dark_forest_cliff_desperado_and_flat_blunder_rejection():
    from chess_analyzer.dark_forest import _tal_candidates, search_dark_forest
    from chess_analyzer.style_search import _intentions
    # 1. Tal cliff acceptance vs flat blunder rejection
    board = chess.Board("rqb2rk1/3nbppp/p2pp3/6P1/1p1BPP2/2NB1Q2/PPP4P/2KR3R w - - 0 16")
    quiet = replace(candidate(board, "Ne2 Nc5", 60), depth=16)
    nd5 = board.parse_san("Nd5")
    after = board.copy()
    after.push(nd5)
    r1 = replace(candidate(after, "exd5 exd5 f5", 65), depth=14)
    r2 = replace(candidate(after, "Re8 Qh5", -240), depth=14)
    r3 = replace(candidate(after, "Bd8 Qh5", -310), depth=14)
    engine = Mock()
    engine.analyse.side_effect = [
        (replace(candidate(board, "Nd5 exd5", -65), depth=11),),
        (r1, r2, r3),
        (),
        (),
        (),
        (),
    ]
    intents = _intentions(board, Event(), anchor_cp=60)
    hits = search_dark_forest(engine, None, board, (quiet,), quiet, intents, Event())
    assert hits and hits[0].review.move == nd5 and hits[0].cliff_cp >= 250
    bad1 = replace(candidate(after, "exd5 exd5", 150), depth=14)
    bad2 = replace(candidate(after, "Re8 Qh5", 140), depth=14)
    bad3 = replace(candidate(after, "Bd8 Qh5", 130), depth=14)
    engine.analyse.side_effect = [
        (replace(candidate(board, "Nd5 exd5", -150), depth=10),),
        (bad1, bad2, bad3),
        (),
        (),
        (),
    ]
    assert not search_dark_forest(engine, None, board, (quiet,), quiet, intents, Event())
    # 2. Bortnyk-style desperado detection (leaving hanging knight on c3 while lunging with Qh5)
    desp = chess.Board("r1bq1rk1/ppp2ppp/2np4/2b1p3/1p2P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 9")
    desp_intents = _intentions(desp, Event(), anchor_cp=0)
    cands = _tal_candidates(desp, desp_intents, (), Event())
    assert any(desp.san(m) == "Ng5" and is_desp for _, _, is_desp, _, m in cands)


def test_tc16d_worker_runs_defense_inside_initiative_plan():
    worker = AnalysisWorker.__new__(AnalysisWorker)
    board = chess.Board()
    worker.engine = Mock()
    worker.forecast = Mock()
    worker.forecast.lookup.return_value = None
    worker._tactical_cache = {}
    worker._plan_evidence = Mock(return_value=None)
    worker._emit = Mock()
    worker._lines = Mock(return_value=(candidate(board, "e4 e5", -250),))
    worker._run_plan = Mock(return_value=PlanReport(INITIATIVE_PLAN, ()))
    worker._run_defense = Mock()
    worker._run_tactical_scan = Mock()
    worker._process(Job(1, board, berserk_tactics=True))
    worker._run_defense.assert_called_once()


def test_initiative_book_screens_queen_gambits_and_the_london_pawn_storm():
    white = {line.move: line for line in opening_lines(london_before(2))}
    assert white[chess.Move.from_uci("c2c4")].screened and white[chess.Move.from_uci("c2c4")].target_motif
    assert not white[chess.Move.from_uci("e2e4")].screened and white[chess.Move.from_uci("e2e4")].target_motif
    branch = position("d4 d5 Bf4 e6 e3 Nf6 Bd3 Be7 Nd2 O-O")
    assert any(branch.san(entry.move) == "h4" and entry.target_motif and entry.screened for entry in opening_lines(branch))


def test_healthy_opening_themes_keep_their_repertoire_order():
    board = london_before(2)
    lines = (candidate(board, "Nf3 Nf6 c4", 28), candidate(board, "c4 e6 Nc3", 15),
             candidate(board, "Bf4 c5 e3", 27))
    rows, _ = rendered(board, lines, preview_plan(board, lines, INITIATIVE_PLAN, Event()), INITIATIVE_PLAN)
    assert [row["san"] for row in rows] == ["c4", "Nf3", "Bf4"]


def test_london_attack_can_use_castling_and_a_rook_behind_the_queen():
    cases = ((10, "O-O a6 c3", 100), (21, "Rfd1 gxf6 Qxf6", 450))
    for number, pv, score in cases:
        board = london_before(number)
        line = candidate(board, pv, score)
        option, = preview_plan(board, (line,), INITIATIVE_PLAN, Event()).options
        assert option.review.move == line.move
        assert option.review.label in ("Best", "Excellent", "Good")
        assert option.reason


@pytest.mark.parametrize(("number", "quiet"), [(2, "Bf4"), (4, "Bb5+"), (5, "Be2"), (6, "Nd2"),
                                               (8, "a4"), (9, "a5")])
def test_tc10_london_prefers_attacking_preparation_in_the_opening(stockfish, number, quiet):
    board = london_before(number)
    baseline = actual(stockfish, board)
    report = initiative(stockfish, board, baseline)
    rows, _ = rendered(board, baseline, report, INITIATIVE_PLAN)
    assert rows and rows[0]["san"] != quiet, (rows, report.refuted)
    if number == 2:
        assert rows[0]["san"] == "c4" and rows[0]["assessment"] == "initiative_book"


@pytest.mark.parametrize("number", [10, 14, 15, 16, 18, 21, 23, 24])
def test_tc10_london_keeps_tactics_and_mates_after_the_opening(stockfish, number):
    board = london_before(number)
    baseline = actual(stockfish, board)
    report = initiative(stockfish, board, baseline)
    assert baseline[0].move not in report.refuted
    rows, status = rendered(board, baseline, report, INITIATIVE_PLAN)
    assert rows, (number, status, [(board.san(line.move), str(line.score.pov(board.turn))) for line in baseline])
    if number in (14, 15):
        expected = "Nxc6" if number == 14 else "Nxd8"
        assert any(row["san"] == expected and row["plan"] == "ضربهٔ تاکتیکی · تبدیل برتری به حمله" for row in rows)
    if number == 21:
        assert all(row["san"].endswith("#") for row in rows)
    if number == 23:
        assert rows[0]["san"] == "Bd6+"
        mating_line = next(option.review.pv for option in report.options if option.review.san == "Bd6+")
        for move in mating_line:
            board.push(move)
        assert board.is_checkmate()
    if number == 24:
        assert "Qe7#" in {row["san"] for row in rows}


@pytest.mark.parametrize("number", [11, 12, 13, 17, 19, 20, 22])
def test_tc10_london_shows_early_conversion_cards_between_checkpoints(stockfish, number):
    board = london_before(number)
    lines = actual(stockfish, board)
    report = preview_plan(board, lines, INITIATIVE_PLAN, Event())
    assert rendered(board, lines, report, INITIATIVE_PLAN)[0]


def test_tc09_steinitz_development_trap_sacrifice_and_counterattack(stockfish, independent_search):
    early = position(STEINITZ_DEVELOPMENT)
    baseline = actual(stockfish, early)
    rows, _ = rendered(early, baseline, initiative(stockfish, early, baseline), INITIATIVE_PLAN)
    assert rows and all(row["san"] != "Bxc6" for row in rows)

    before_trap = position(STEINITZ_DEVELOPMENT + " Be3 a6")
    baseline = actual(stockfish, before_trap)
    report = initiative(stockfish, before_trap, baseline)
    rows, _ = rendered(before_trap, baseline, report, INITIATIVE_PLAN)
    assert rows and all(row["san"] != "Bxc6" for row in rows)
    trap = next(row for row in rows if row["san"] == "Bc4")
    assert trap["plan"] == "تدارک دام قربانی"
    assert "Na5" in trap["lesson"] and "Bxf7+" in trap["lesson"]
    assert next(option for option in report.options if option.review.san == "Bc4").conditional

    root = position(STEINITZ)
    baseline = actual(stockfish, root)
    report = initiative(stockfish, root, baseline)
    rows, _ = rendered(root, baseline, report, INITIATIVE_PLAN)
    first = rows[0]
    assert first["san"] == "Bxf7+" and first["grade"] == "Brilliant"
    assert first["sacrifice"]["acceptance"] == "Kxf7"
    assert all(san in first["pv"] for san in ("Qh5+", "Qxa5"))
    assert all(row["san"] != "Ne6" for row in rows)

    for played, expected in (("Ne6 fxe6", "Qh5+"), ("Ne6 fxe6 Qh5+ g6", "Qxa5")):
        board = position(f"{STEINITZ} {played}")
        baseline = actual(stockfish, board)
        rows, _ = rendered(board, baseline, initiative(stockfish, board, baseline), INITIATIVE_PLAN)
        counterattack = next((row for row in rows if row["san"] == expected), None)
        assert counterattack, [(board.san(line.move), str(line.score.pov(board.turn))) for line in baseline]
        assert counterattack["plan"] == "ضدحمله و بازگشت ابتکار"
        assert counterattack["score"].startswith("-") and counterattack["grade"] != "Brilliant"


def test_steinitz_recovery_survives_without_cached_plan(stockfish):
    board = position(STEINITZ + " Bxf7+ Kxf7 Qh5+ g6")
    baseline = actual(stockfish, board)
    empty = PlanReport(INITIATIVE_PLAN, ())
    # Importing at this point must recover the plan from the actual moves
    # and today's engine line, without requiring the earlier position's cache.
    rows, _ = rendered(board, baseline, empty, INITIATIVE_PLAN)
    assert [row["san"] for row in rows] == ["Qxa5"]
    assert rows[0]["grade"] != "Brilliant"
    assert "Bxf7+" in rows[0]["lesson"]
    without_history, _ = rendered(chess.Board(board.fen()), baseline, empty, INITIATIVE_PLAN)
    assert without_history and all("Bxf7+" not in row["lesson"] for row in without_history)


def test_steinitz_single_check_verifies_the_temporary_offer_at_depth_13():
    board = position(STEINITZ)
    line = replace(candidate(board, "Bxf7+ Kxf7 Qh5+ g6 Qxa5 b5", 260), depth=13)
    after = board.copy()
    after.push(line.move)
    take = replace(candidate(after, "Kxf7 Qh5+ g6 Qxa5 b5", -250), depth=13)
    engine = Mock()
    engine.analyse.return_value = (take,)
    offer, rejected = verify_sacrifice(engine, board, line, line, tactical_acceptances(board, line.move, after),
                                       Event())
    assert not rejected and offer.review.label == "Brilliant"
    assert offer.review.depth == 13 and offer.review.sacrifice.acceptance == "Kxf7"


def test_recovery_is_replayed_after_a_different_reply():
    empty = PlanReport(INITIATIVE_PLAN, ())
    board = position(STEINITZ + " Bxf7+ Kxf7 Qh5+ Ng6")
    checked = candidate(board, "Qd5+ Ke8 Qxa5 c5", 253)
    rows, _ = rendered(board, (checked,), empty, INITIATIVE_PLAN)
    assert [row["san"] for row in rows] == ["Qd5+"]
    assert "Qxa5" in rows[0]["lesson"]


def test_focused_recovery_survives_a_shallow_unfavorable_comparison():
    board = position(STEINITZ + " Ne6 fxe6")
    lead = candidate(board, "Bd3 Nac6", -465)
    check = candidate(board, "Qh5+ g6 Qxa5 b5", -560)
    engine = Mock()
    engine.analyse.return_value = (replace(lead, score=chess.engine.PovScore(chess.engine.Cp(-525), chess.WHITE)),
                                   replace(check, score=chess.engine.PovScore(chess.engine.Cp(-538), chess.WHITE)))
    options = _recheck_recovery(engine, board, (lead, check), lead, Event())
    assert engine.analyse.call_args.kwargs["root_moves"] == (lead.move, check.move)
    rows, _ = rendered(board, (lead, check), PlanReport(INITIATIVE_PLAN, options), INITIATIVE_PLAN)
    assert [row["san"] for row in rows] == ["Qh5+"]
    assert rows[0]["plan"] == "ضدحمله و بازگشت ابتکار"


def test_structural_setup_is_available_in_the_middlegame(independent_search):
    board = chess.Board(position(STEINITZ_DEVELOPMENT).fen())
    board.fullmove_number = 22
    lines = (candidate(board, "Be3 Nxd4", 100), candidate(board, "Bxc6 Bxc6", 80))
    rows, _ = rendered(board, lines, preview_plan(board, lines, INITIATIVE_PLAN, Event()), INITIATIVE_PLAN)
    assert [row["san"] for row in rows] == ["Be3"]


def test_tc11a_queens_gambit_excludes_bh6_after_its_legal_acceptance(stockfish, independent_search):
    board = before(QUEENS_GAMBIT, 19)
    baseline = actual(stockfish, board)
    move = board.parse_san("Bh6")
    after = board.copy()
    after.push(move)
    assert after.parse_san("gxh6") in tactical_acceptances(board, move, after)
    assert all(after.san(reply) != "Bxh6+" for reply in after.legal_moves)
    rows, _ = rendered(board, baseline, initiative(stockfish, board, baseline), INITIATIVE_PLAN)
    assert rows and rows[0]["san"] != "Bh6"
    assert not any(row["san"] == "Bh6" and row["grade"] == "Brilliant" for row in rows)


def test_tc11a_acceptance_with_check_rejects_an_expensive_offer():
    board = chess.Board("6k1/5pbp/8/8/5B2/8/8/2KQ4 w - - 0 19")
    control = replace(candidate(board, "Qd2", 720), depth=19)
    offer = replace(candidate(board, "Bh6 Bxh6+ Kb1 Bd2 Qg4+ Kf8 Qc8+ Ke7 Qc7+", 570), depth=19)
    after = board.copy()
    after.push(offer.move)
    take = replace(candidate(after, "Bxh6+ Kb1 Bd2 Qg4+ Kf8 Qc8+ Ke7 Qc7+", -580), depth=19)
    assert after.gives_check(take.move)
    engine = Mock()
    engine.analyse.side_effect = [(take,), ()]
    verified, refuted = verify_sacrifice(engine, board, control, offer, {take.move: 330}, Event())
    assert verified is None and refuted


def test_tc11b_queens_gambit_proves_the_mating_sacrifice(stockfish, independent_search):
    board = before(QUEENS_GAMBIT, 30)
    played = play(board.copy(), "Ne6+ Kxd6 Rd1+ Kxe6 Qe4#")
    chain = describe_chain(board, played)
    assert chain and chain.mate_move == "Qe4#"
    assert [step.piece for step in chain.steps] == [chess.ROOK, chess.KNIGHT]
    assert prove_mate(board, played[0], 3, Event(), hint=played) is None
    baseline = actual(stockfish, board)
    report = initiative(stockfish, board, baseline)
    rows, _ = rendered(board, baseline, report, INITIATIVE_PLAN)
    assert rows and (rows[0]["san"], rows[0]["grade"]) == ("Ne6+", "Brilliant")
    proof = next(option.review for option in report.options if option.review.move == played[0])
    assert proof.chain.forced_mate_in == proof.score.pov(board.turn).mate() == 5
    after = board.copy()
    for move in proof.pv:
        after.push(move)
    assert after.is_checkmate()


def test_tc11c_depth_reversal_controls_rank_and_explains_the_final_grade():
    board = position("e4 e5 Nf3 d6 d4 Bg4 dxe5 Bxf3 Qxf3 dxe5 Bc4 Nf6 Qb3 Qe7 Nc3 c6 Bg5 b5")
    control = replace(candidate(board, "Be2 Qe6", 560), depth=19)
    offer = replace(candidate(board, "Nxb5 cxb5 Bxb5+ Kd8 O-O-O+ Kc8 Rd3 Qc7 Rc3", 550), depth=19)
    after = board.copy()
    after.push(offer.move)
    defense = replace(candidate(after, "cxb5 Bxb5+ Kd8 O-O-O+ Kc8 Rd3 Qc7 Rc3 Bc5 Bxf6 gxf6 Qd5", -590),
                      depth=19)
    initial_offer = replace(offer, score=chess.engine.PovScore(chess.engine.Cp(-140), board.turn), depth=7)
    initial_control = replace(control, score=chess.engine.PovScore(chess.engine.Cp(260), board.turn), depth=7)
    engine = Mock()
    engine.analyse.side_effect = [(defense,), (initial_control, initial_offer)]
    verified, rejected = verify_sacrifice(engine, board, control, offer,
                                         tactical_acceptances(board, offer.move, after), Event())
    assert verified and not rejected and verified.counterintuitive and verified.surprise_cp == 390
    probe = engine.analyse.call_args.kwargs
    assert (probe["depth"], probe["multipv"], probe["time_limit"]) == (7, 2, .12)
    assert set(probe["root_moves"]) == {control.move, offer.move}
    option = replace(_direct_option(board, verified), control=control)
    assert option.review.label == "Brilliant"
    assert option.role == "قربانی ضدشهودی · Brilliant"
    assert "عمق ۷" in option.reason and "عمق 19" in option.reason

    other = replace(candidate(board, "Bxf7+ Qxf7 Bxf6", 560), depth=19)
    alternative = replace(option, review=replace(review_played_move(board, control, other), label="Brilliant"),
                          counterintuitive=False, surprise_cp=0, weight=99)
    report = PlanReport(INITIATIVE_PLAN, (alternative, option))
    rows, _ = rendered(board, (control, other, offer), report, INITIATIVE_PLAN)
    assert rows[0]["san"] == "Nxb5"

    worker = AnalysisWorker.__new__(AnalysisWorker)
    key = worker._key(board)
    worker._cache = {}
    worker._preview_cache = {key: (replace(initial_control, depth=13), replace(initial_offer, depth=13))}
    worker._preview_labels = OrderedDict()
    worker._tactical_cache = worker._defense_cache = {}
    worker._plans = {(key, INITIATIVE_PLAN): report}
    worker._emit = Mock()
    job = Job(1, after, berserk_tactics=True)
    assert worker._preview_grade(job, board, offer.move, cached_only=True)
    assert worker._emit.call_args.args[2].label in ("Inaccuracy", "Mistake", "Blunder")
    worker._cache[key] = (control, other, offer)
    assert worker._grade(job, board, offer.move, cached_only=True)
    _, event, grade = worker._emit.call_args.args
    assert event == "played_confirmed" and grade.label == "Brilliant"
    assert grade.reason == option.review.reason
    assert grade.reason.count("اشتباه به نظر می‌رسید") == 1
    ordinary_reason = replace(option, review=replace(option.review, reason="جبران قربانی تأیید شد."),
                              counterintuitive=False)
    worker._plans[(key, INITIATIVE_PLAN)] = replace(report, options=(ordinary_reason,))
    assert worker._grade(job, board, offer.move, cached_only=True)
    assert worker._emit.call_args.args[2].reason.startswith("در ارزیابی اولیه اشتباه به نظر می‌رسید")


def test_tc12_bishops_opening_keeps_cards_and_arrows_for_all_black_turns(stockfish, independent_search):
    def analyse_turns(numbers):
        engine = EngineSession(ROOT, repeatable=True)
        try:
            engine.start()
            results = []
            for number in numbers:
                board = before(BISHOPS_OPENING, number, chess.BLACK)
                baseline = actual(engine, board)
                results.append((number, board, baseline, initiative(engine, board, baseline)))
            return results
        finally:
            engine.close()

    with ThreadPoolExecutor(max_workers=3) as pool:
        groups = tuple(pool.map(analyse_turns, (range(start, 30, 3) for start in range(13, 16))))
    aligned, counterattacks = [], []
    for number, board, baseline, report in sorted(item for group in groups for item in group):
        rows, _ = rendered(board, baseline, report, INITIATIVE_PLAN)
        assert rows, (number, [(board.san(line.move), str(line.score.relative)) for line in baseline])
        assert all(row["grade"] not in ("Mistake", "Blunder") for row in rows), number
        if 24 <= number <= 28:
            assert any(row["plan"].startswith("ضدحمله") for row in rows), number
        options = {option.review.move: option for option in report.options}
        for row in rows:
            move = board.parse_san(row["san"])
            option = options.get(move)
            reply = option.review.pv[1] if option and len(option.review.pv) > 1 else None
            features = extract_features(board, move, reply, anchor_cp=-100)
            if 14 <= number <= 20 and features["open_king_file_alignment"] > 0:
                aligned.append(number)
            if 24 <= number <= 28 and (features["counterplay_when_behind"] > .5
                                       or features["open_king_file_alignment"] > 0
                                       or features["pawn_storm_king_wing"] > 0):
                counterattacks.append(number)
    assert len(set(aligned)) >= 3, aligned
    assert len(set(counterattacks)) >= 3, counterattacks


@pytest.mark.parametrize(("number", "san", "take"), [(4, "Bc4", "dxc3"), (8, "Bxf7+", "Kxf7")])
def test_tc13_caro_kann_finds_both_brilliants_without_the_book(stockfish, independent_search, number, san, take):
    board = before(CARO_KANN, number)
    baseline = actual(stockfish, board)
    report = initiative(stockfish, board, baseline)
    rows, _ = rendered(board, baseline, report, INITIATIVE_PLAN)
    assert rows and (rows[0]["san"], rows[0]["grade"]) == (san, "Brilliant")
    option = next(option for option in report.options if option.review.san == san)
    assert option.review.sacrifice.acceptance == take
    if number == 4:
        drawn_root = replace(candidate(board, "Bc4 Nf6 e5", -1), depth=18)
        after = board.copy()
        after.push(drawn_root.move)
        accepted = replace(candidate(after, "dxc3 Qxf7+ Kd7 dxc3 Kc7 Bf4+ Kb6 Rd1 Nd7 Be6 a5 Be3+", -488),
                           depth=17)
        engine = Mock()
        engine.analyse.side_effect = [(accepted,), ()]
        verified, refuted = verify_sacrifice(engine, board, drawn_root, drawn_root,
                                             tactical_acceptances(board, drawn_root.move, after), Event())
        assert not refuted and verified.review.label == "Brilliant"
    else:
        play(board, "Bxf7+ Kxf7 fxg7+ Kxg7")
        assert actual(stockfish, board)[0].move == board.parse_san("Bc3")


def test_tc14_initiative_features_match_exactly_after_mirroring_ten_positions():
    positions = (
        chess.Board(), position(LASKER), position(STEINITZ), position(DAMIANO),
        before(QUEENS_GAMBIT, 30), before(CARO_KANN, 8), before(BISHOPS_OPENING, 17, chess.BLACK),
        before(BISHOPS_OPENING, 21, chess.BLACK), before(LONDON, 14), before(BISHOPS_OPENING, 29, chess.BLACK),
    )
    for board in positions:
        for move in board.legal_moves:
            after = board.copy()
            after.push(move)
            reply = next(iter(after.legal_moves), None)
            features = extract_features(board, move, reply, anchor_cp=-120)
            mirrored = extract_features(board.mirror(), mirror_move(move),
                                        mirror_move(reply) if reply is not None else None, anchor_cp=-120)
            assert tuple(features) == FEATURE_NAMES
            assert features == mirrored, (board.fen(), board.san(move))


@pytest.mark.parametrize(("fen", "san", "reply", "name", "expected"), [
    ("4k2r/8/8/8/8/8/7P/R3K3 w k - 0 1", "h3", "O-O", "enemy_king_flights_delta", 0.),
    ("3q2k1/8/8/8/8/8/8/2Q1K3 w - - 0 1", "Qd2", "Qxd2+", "anti_queen_trade", -1.),
    ("6k1/8/7P/8/8/8/8/4K3 w - - 0 1", "h7+", None, "pawn_storm_king_wing", 1.),
])
def test_tc14_reply_geometry_and_seventh_rank_storm(fen, san, reply, name, expected):
    board = chess.Board(fen)
    move = board.parse_san(san)
    after = board.copy()
    after.push(move)
    answer = after.parse_san(reply) if reply else None
    for mirrored in (False, True):
        if mirrored:
            board = board.mirror()
            move = mirror_move(move)
            answer = mirror_move(answer) if answer else None
        assert extract_features(board, move, answer)[name] == expected


def test_tc15_numeric_model_generalizes_to_the_players_held_out_games():
    games = load_games(CORPUS_PATH)
    training, holdout = split_games(games)
    assert len(games) == 50 and sum(game.attacker for game in games) == 25
    assert (len(training), len(holdout)) == (40, 10)
    assert {game.key for game in training}.isdisjoint(game.key for game in holdout)
    corpus = {game.moves for game in games}
    for notation in (LONDON, STEINITZ + " Ne6 fxe6 Qh5+ g6", QUEENS_GAMBIT, BISHOPS_OPENING, CARO_KANN):
        assert tuple(position(notation).move_stack) not in corpus
    assert MODEL_PATH.stat().st_size < 5000
    model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    assert set(model) == {"feature_names", "mean", "std", "setup_weights", "strike_weights", "top1_acc",
                          "top3_acc", "contested_top3_acc"}
    assert tuple(model["feature_names"]) == FEATURE_NAMES
    assert all(len(model[key]) == len(FEATURE_NAMES) and all(isinstance(value, (int, float)) for value in model[key])
               for key in ("mean", "std", "setup_weights", "strike_weights"))
    assert .7 < model["top3_acc"] <= 1
    assert 0 < model["contested_top3_acc"] <= model["top3_acc"]
    for key in ("setup_weights", "strike_weights"):
        coefficients = dict(zip(FEATURE_NAMES, model[key], strict=True))
        assert all(coefficients[name] > 0 for name in ("anti_queen_trade", "anti_sterile_trade",
                                                        "counterplay_when_behind", "king_ring1_delta"))
    for number, san in ((15, "Rde8"), (20, "Nh5"), (21, "Rf4"), (22, "Nxf4")):
        board = before(BISHOPS_OPENING, number, chess.BLACK)
        active, passive = board.parse_san(san), board.parse_san("Kh8")
        assert score_setup(board, active, anchor_cp=-100)[0] > score_setup(board, passive, anchor_cp=-100)[0], san
        if san == "Rf4":
            assert score_strike(board, active, anchor_cp=-100) > score_strike(board, passive, anchor_cp=-100)
            assert extract_features(board, active)["exchange_sac_compensation"] == 1


def test_tc07_perpetual_proves_the_draw_and_restores_the_material_loser():
    board = chess.Board("2k5/pp2n2Q/4q3/P2p4/8/P1p5/2P2PKP/5R2 b - - 0 21")
    check = board.parse_san("Qg4+")
    assert material(board, board.turn) < 0
    start = monotonic()
    proof = prove_perpetual_checks(board, (check,), Event())[check]
    assert monotonic() - start < 0.3
    replay = board.copy()
    for move in proof.moves:
        replay.push(move)
    assert replay.is_repetition(3)
    inferior = candidate(board, "Qg4+ Kh1 Qf3+ Kg1 Qg4+", -170)
    with patch("chess_analyzer.check_pressure._nominate", return_value=((), set())):
        report = analyze_check_pressure(None, None, board, (inferior,), Event(), survey=ScoutLines())
    rescue = ordered_pressure(board, report, DEFAULT_BAND)[0]
    assert rescue.proven and rescue.priority == 5
    assert rescue.review.score.pov(board.turn) == chess.engine.Cp(0)
    # Six responses, including quiet blocks and a countercheck, must not
    # turn an available checking line into a false proof of perpetual.
    wide = chess.Board("1Q4q1/8/8/8/7K/7n/P3r3/1Nk2b1b w - - 0 1")
    root = wide.parse_san("Qc7+")
    after = wide.copy()
    after.push(root)
    assert after.legal_moves.count() == 6 and all(after.is_legal(after.parse_san(s)) for s in ("Rc2", "Bc6"))
    assert root not in prove_perpetual_checks(wide, (root,), Event())


def test_tc08_transpositions_and_switching_styles_clear_old_cards():
    first = position("e4 e5 Nf3 Nc6")
    second = position("Nf3 Nc6 e4 e5")
    assert position_key(first) == position_key(second)
    assert AnalysisWorker._key(first) == AnalysisWorker._key(second)
    repeated = position("Nf3 Nf6 Ng1 Ng8")
    assert position_key(repeated) != position_key(chess.Board())
    with patch("chess_analyzer.session.AnalysisWorker"):
        session = AnalysisSession(ROOT)
        try:
            session.worker.forecast.lookup.return_value = None
            board = session.board = position(KING_HUNT + " h4 h5 Bxb7 Bxb7 Qf5+ Kh6 d4+ g5")
            session.creative_plan_value.set(CHECK_PRESSURE)
            session._preferences_changed(None)
            root = candidate(board, "Qf7 Qe7 hxg5+ Qxg5 Rxh5#", 300)
            session.lines = (root,)
            session.pressure_result = preview_check_pressure(board, (root,))
            session._draw_lines()
            assert session.card_rows[0]["san"] == "Qf7"
            session.tactical_result = object()
            session.plan_result = PlanReport(INITIATIVE_PLAN, ())
            session.creative_plan_value.set(INITIATIVE_PLAN)
            session._preferences_changed(None)
            assert session.plan_result is session.pressure_result is session.tactical_result is None
            card, = session.display_moves
            assert card.move == root.move and card.plan and card.pressure is None
            assert len(session.arrows) == len(session.card_rows)
        finally:
            session.close()


@pytest.mark.parametrize("plan", [INITIATIVE_PLAN, CHECK_PRESSURE])
def test_worker_runs_only_the_selected_search_and_skips_archive_comparison(plan):
    worker = AnalysisWorker.__new__(AnalysisWorker)
    board = chess.Board()
    worker.engine = Mock()
    worker.forecast = Mock()
    worker.forecast.lookup.return_value = None
    worker._tactical_cache = {}
    worker._plan_evidence = Mock(return_value=None)
    worker._emit = Mock()
    worker._lines = Mock(return_value=(candidate(board, "e4 e5", 20),))
    worker._run_plan = Mock(return_value=PlanReport(INITIATIVE_PLAN, ()))
    worker._run_check_pressure = Mock(return_value=PressureReport(()))
    worker._run_tactical_scan = Mock()
    worker._compare_local = Mock()
    worker._archive = Mock()
    worker._process(Job(1, board, check_pressure=plan == CHECK_PRESSURE, berserk_tactics=True))
    assert worker._run_plan.call_count == int(plan == INITIATIVE_PLAN)
    assert worker._run_check_pressure.call_count == int(plan == CHECK_PRESSURE)
    worker._run_tactical_scan.assert_called_once()
    worker._compare_local.assert_not_called()
    worker._archive.assert_not_called()


def test_stockfish_only_plan_cache_is_used_until_a_scout_can_upgrade_it():
    worker = AnalysisWorker.__new__(AnalysisWorker)
    worker.engine = Mock()
    worker.berserk = Mock()
    worker.berserk.build_signature.return_value = ()
    worker._cache = {}
    worker._plans = OrderedDict()
    worker._plan_previews = OrderedDict()
    worker._failed_scout_build = None
    worker._scout_retry_at = 0.0
    worker._emit = Mock()
    board = chess.Board()
    key = worker._key(board)
    lines = (candidate(board, "e4 e5", 20),)
    job = Job(1, board, berserk_tactics=True)
    worker._cache[key] = lines
    plain = PlanReport(INITIATIVE_PLAN, ())
    surveyed = PlanReport(INITIATIVE_PLAN, (), ScoutLines("Berserk", lines))
    with patch("chess_analyzer.worker.search_plan", side_effect=[plain, surveyed]) as search:
        assert worker._run_plan(job, key, lines, INITIATIVE_PLAN) is plain
        assert not plain.has_scout
        assert worker._run_plan(job, key, lines, INITIATIVE_PLAN) is plain
        search.assert_called_once()
        worker.berserk.build_signature.return_value = ("installed",)
        with patch("chess_analyzer.worker.scout_lines", return_value=surveyed.survey):
            assert worker._run_plan(job, key, lines, INITIATIVE_PLAN) is surveyed
        assert search.call_count == 2 and surveyed.has_scout


def test_tc18d_berserk_arbiter_winning_conversion_and_elo_priority():
    from chess_analyzer.coach import review_played_move
    from chess_analyzer.dark_forest import search_dark_forest
    from chess_analyzer.engine import ScoutLines
    from chess_analyzer.style_search import PlanOption, PlanReport, _intentions, _structural_sacrificial_setup

    # 1. Berserk fooled by sacrifice trap boosts tal_score and notes Berserk in reason
    board = chess.Board("rqb2rk1/3nbppp/p2pp3/6P1/1p1BPP2/2NB1Q2/PPP4P/2KR3R w - - 0 16")
    quiet = replace(candidate(board, "Ne2 Nc5", 60), depth=16)
    nd5 = board.parse_san("Nd5")
    after = board.copy()
    after.push(nd5)
    r1 = replace(candidate(after, "exd5 exd5 f5", 75), depth=14)
    r2 = replace(candidate(after, "Re8 Qh5", -210), depth=14)
    r3 = replace(candidate(after, "Bd8 Qh5", -280), depth=14)
    engine = Mock()
    engine.analyse.side_effect = [
        (r1, r2, r3),
        (),
        (),
        (),
        (),
    ]
    scout = Mock()
    scout.analyse.side_effect = [
        (replace(candidate(board, "Nd5 exd5", -75), depth=10),),
        (r2, r1),
    ]
    survey = ScoutLines("Berserk-Test", (quiet,))
    intents = _intentions(board, Event(), anchor_cp=60)
    hits = search_dark_forest(engine, scout, board, (quiet,), quiet, intents, Event(), survey=survey)
    assert hits and hits[0].review.move == nd5 and hits[0].berserk_fooled
    assert hits[0].review.label == "Mistake"
    assert "برزرک" in hits[0].reason

    # 2. Winning-position ranking (>= 350cp) prevents sloppy Inaccuracy outranking Best
    win_board = chess.Board("8/3n4/p2pk1p1/Nb2p3/8/2P2PP1/PP5P/3R2K1 w - - 0 28")
    best_line = replace(candidate(win_board, "Nb7", 900), depth=18)
    sloppy_line = replace(candidate(win_board, "Nc6", 760), depth=18)
    setup = _structural_sacrificial_setup(win_board, (best_line, sloppy_line), {}, best_line)
    assert setup and setup[0].review.move == best_line.move

    # 3. Elo-matched move takes #1 on ordinary position, but real sacrifice still overrides it
    elo_opt = PlanOption(
        review=review_played_move(board, quiet, candidate(board, "Na4", 10)),
        role="حرکت هم‌سطح · Elo 1500",
        reason="انتخاب هم‌سطح",
        demand=hits[0].demand,
        tier=2,
        weight=0.0,
        sacrifice_ply=-1,
        control=quiet,
        elo_matched=True,
    )
    rep_ordinary = PlanReport(INITIATIVE_PLAN, (elo_opt,))
    rows_ord, _ = rendered(board, (quiet, candidate(board, "Na4", 10)), rep_ordinary, INITIATIVE_PLAN)
    assert rows_ord and rows_ord[0]["san"] == "Na4"

    tal_opt = PlanOption(
        hits[0].review, hits[0].role, hits[0].reason, hits[0].demand, 5, hits[0].tal_score,
        sacrifice_ply=0, control=quiet, speculative=True, cliff_cp=hits[0].cliff_cp,
    )
    rep_sac = PlanReport(INITIATIVE_PLAN, (elo_opt, tal_opt))
    rows_sac, _ = rendered(board, (quiet, candidate(board, "Na4", 10)), rep_sac, INITIATIVE_PLAN)
    assert rows_sac and rows_sac[0]["san"] == "Nd5"


def test_tc18e_elo_wiring_plan_cache_and_berserk_direct_verification():
    from unittest.mock import patch as mock_patch
    from chess_analyzer.dark_forest import _berserk_arbiter
    from chess_analyzer.session import AnalysisSession, _band_target_elo
    from chess_analyzer.style_search import preview_plan

    # 4.1: Elo band reaches Job.target_elo and changing band in INITIATIVE_PLAN resubmits
    with mock_patch("chess_analyzer.session.AnalysisWorker") as worker_cls:
        worker_cls.return_value.forecast.lookup.return_value = None
        session = AnalysisSession(ROOT)
        try:
            session._position_changed()
            session.creative_plan_value.set(INITIATIVE_PLAN)
            session._preferences_changed(None)
            for label, expected in (("800–1000", 900), ("1800–2000", 1900)):
                session.band_value.set(label)
                before = session.worker.submit.call_count
                session._band_changed(None)
                assert session.worker.submit.call_count == before + 1
                sent_job = session.worker.submit.call_args.args[0]
                assert sent_job.target_elo == expected == _band_target_elo(session.band_by_label[label])
        finally:
            session.close()

    # 4.2: Plan cache written with (pos, style, target_elo) is read by _continuation and _plan_evidence
    parent = position("e4 e5")
    child = position("e4 e5 Nf3 Nc6")
    parent_line = candidate(parent, "Nf3 Nc6 Bc4", 50)
    child_line = candidate(child, "Bc4 Bc5", 40)
    worker = AnalysisWorker.__new__(AnalysisWorker)
    key = worker._key(parent)
    worker._cache = {key: (parent_line,)}
    worker._preview_cache = {}
    worker._plan_previews = {}
    report = preview_plan(parent, (parent_line,), INITIATIVE_PLAN, Event())
    for cache_key in ((key, INITIATIVE_PLAN), (key, INITIATIVE_PLAN, None), (key, INITIATIVE_PLAN, 1500)):
        worker._plans = {cache_key: report}
        hint = worker._continuation(child, INITIATIVE_PLAN, lines=(child_line,), target_elo=1500)
        assert hint is not None and child.san(hint.exact_move) == "Bc4"

    # 4.3: Unevaluated off-list Berserk reply is never assumed fooled without direct Stockfish verification
    after = position("e4")
    scout = Mock()
    scout.analyse.return_value = (replace(candidate(after, "c6", 0), depth=11),)
    sf_replies = (candidate(after, "e5", 0), candidate(after, "c5", -130))
    verdict_no_engine = _berserk_arbiter(scout, after, chess.WHITE, sf_replies, {}, 0, 0, 1.0, Event())
    assert verdict_no_engine[0] is False

    sf_mock = Mock()
    # Depth-3 probe must NEVER be compared against depth-17 reference
    sf_mock.analyse.return_value = (replace(candidate(after, "c6", -200), depth=3),)
    verdict_shallow = _berserk_arbiter(scout, after, chess.WHITE, sf_replies, {}, 0, 0, 1.0, Event(), engine=sf_mock)
    assert verdict_shallow[0] is False

    sf_mock.analyse.return_value = (replace(candidate(after, "c6", -15), depth=17),)
    verdict_sound = _berserk_arbiter(scout, after, chess.WHITE, sf_replies, {}, 0, 0, 1.0, Event(), engine=sf_mock)
    assert verdict_sound[0] is False

    sf_mock.analyse.return_value = (replace(candidate(after, "c6", -120), depth=17),)
    verdict_refuted = _berserk_arbiter(scout, after, chess.WHITE, sf_replies, {}, 0, 0, 1.0, Event(), engine=sf_mock)
    assert verdict_refuted[0] is True

def test_tc19_sacrifice_prep_outranks_elo_choice_in_initiative():
    from chess_analyzer.style_search import PlanOption, PlanReport
    from chess_analyzer.practice import MoveDemand, Skill

    board = chess.Board("4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2K2R2 w k - 0 16")
    rd1 = candidate(board, "Rd1 h6 Qb8+ Nxb8 Rd8#", 530)
    f3 = candidate(board, "f3 h6", 510)
    prep_opt = PlanOption(
        review=review_played_move(board, rd1, rd1),
        role="تدارک قربانی Brilliant · حرکت 17.Qb8+",
        reason="Rd1 مسیر مات را آماده می‌کند.",
        demand=MoveDemand("تدارک قربانی", "Rd1", Skill.CALCULATION, 5),
        tier=5,
        weight=6.0,
        sacrifice_ply=2,
        control=rd1,
    )
    elo_opt = PlanOption(
        review=review_played_move(board, rd1, f3),
        role="حرکت هم‌سطح · Elo 1500",
        reason="انتخاب هم‌سطح",
        demand=MoveDemand("هم‌سطح", "f3", Skill.PATTERNS, 3),
        tier=2,
        weight=0.0,
        sacrifice_ply=-1,
        control=rd1,
        elo_matched=True,
    )
    rows, _ = rendered(board, (rd1, f3), PlanReport(INITIATIVE_PLAN, (elo_opt, prep_opt), target_elo=1500), INITIATIVE_PLAN)
    assert rows and rows[0]["san"] == "Rd1" and "تدارک قربانی" in rows[0]["role"]

