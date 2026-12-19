"use strict";

const svgNS = "http://www.w3.org/2000/svg";
const files = "abcdefgh";
const grades = {
  Best:       { name: "بهترین",      icon: "★",  tone: "best",       arrow: "#16724a" },
  Great:      { name: "عالی",        icon: "!",  tone: "great",      arrow: "#2147bf" },
  Brilliant:  { name: "درخشان",      icon: "‼",  tone: "brilliant",  arrow: "#66d6f7" },
  Good:       { name: "خوب",         icon: "✓",  tone: "good",       arrow: "#79a73c" },
  Book:       { name: "گشایش",       icon: "◇",  tone: "pending" },
  Example:    { name: "نمونه",       icon: "◇",  tone: "pending" },
  Forced:     { name: "اجباری",      icon: "↦",  tone: "forced",     arrow: "#586a68" },
  Inaccuracy: { name: "اشتباه جزئی", icon: "?!", tone: "inaccuracy", arrow: "#edbd38" },
  Mistake:    { name: "اشتباه جدی",  icon: "?",  tone: "mistake",    arrow: "#d44858" },
  Blunder:    { name: "خطای بزرگ",   icon: "??", tone: "mistake",    arrow: "#b8203c" },
};
const unknownGrade = { name: "در حال ارزیابی", icon: "…", tone: "pending" };
const missingGrade = { name: "ارزیابی در دسترس نیست", icon: "—", tone: "pending" };
const historicalGrade = { name: "نمونهٔ تاریخی", icon: "◇", tone: "pending" };
const unconfirmedGrade = { name: "نیاز به تأیید", icon: "…", tone: "pending" };
const sourceNames = { engine: "موتور", archive: "آرشیو بازی‌ها", lesson: "الگوی آموزشی", scout: "موتور دوم", chatgpt: "ChatGPT" };
const names = { white: "سفید", black: "سیاه" };
const pieces = {
  p: ["pawn", "پیاده"], n: ["knight", "اسب"], b: ["bishop", "فیل"],
  r: ["rook", "رخ"], q: ["queen", "وزیر"], k: ["king", "شاه"],
};
const statusLabels = {
  loading: "در حال اتصال", connected: "متصل به کامپیوتر", lost: "اتصال قطع شد",
};
const moveNumbers = new Intl.NumberFormat("fa");

const byId = (id) => document.getElementById(id);
const board = byId("board");
const arrows = byId("arrows");
const candidates = byId("candidates");
const promotion = byId("promotion");
const band = byId("band");
const style = byId("style");
const creativePlan = byId("creative-plan");
const opening = byId("opening");
const whiteOpening = byId("white-opening");
const newGame = byId("new-game");
const undo = byId("undo");
const redo = byId("redo");
const flip = byId("flip");
const claimButton = byId("claim-draw");
const claimDialog = byId("draw-claim");
const claimMove = byId("claim-move");
const mateButton = byId("mate-examples");
const studyLibrary = byId("study-library");
const mateGallery = byId("mate-gallery");
const mateChoice = byId("mate-example-choice");

let state = null;
let selectedSquare = null;
let selectedCandidate = null;
let focusSquare = "e2";
let flipped = false;
let connected = false;
let submitting = false;
let linkExpired = false;
let pointerOrigin = null;
let suppressClick = false;
let arrowSignature = "";
let lastScreenFlipped = null;

function graphic(tag, attributes = {}) {
  const element = document.createElementNS(svgNS, tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  return element;
}

function textElement(tag, value = "", className = "") {
  const result = document.createElement(tag);
  result.textContent = value;
  if (className) result.className = className;
  return result;
}

function updateText(element, value) {
  if (element.textContent !== value) element.textContent = value;
}

function makePiece() {
  const element = graphic("svg", { class: "piece", viewBox: "0 0 64 64", "aria-hidden": "true" });
  const artwork = graphic("use");
  element.append(artwork);
  return { element, artwork };
}

function paintPiece(piece, symbol) {
  const exists = Boolean(symbol);
  piece.element.toggleAttribute("hidden", !exists);
  if (exists) {
    const name = pieces[symbol.toLowerCase()][0];
    const reference = `assets/pieces.svg#chess-${name}-${pieceColor(symbol)}`;
    if (piece.artwork.getAttribute("href") !== reference) {
      piece.artwork.setAttribute("href", reference);
    }
  }
}

function pieceColor(symbol) {
  return symbol === symbol.toUpperCase() ? "white" : "black";
}

const squares = Array.from({ length: 64 }, () => {
  const tile = textElement("button", "", "square");
  tile.type = "button";
  const piece = makePiece();
  const rankMark = textElement("span", "", "coordinate rank");
  const fileMark = textElement("span", "", "coordinate file");
  rankMark.setAttribute("aria-hidden", "true");
  fileMark.setAttribute("aria-hidden", "true");
  tile.append(rankMark, fileMark, piece.element);
  board.append(tile);
  return { tile, piece, rankMark, fileMark };
});
const moveBadge = textElement("span", "", "move-badge");
moveBadge.setAttribute("aria-hidden", "true");

function squareAt(col, row) {
  return flipped ? `${files[7 - col]}${row + 1}` : `${files[col]}${8 - row}`;
}

function center(square) {
  const file = files.indexOf(square[0]);
  const rank = Number(square[1]);
  const column = flipped ? 7 - file : file;
  const row = flipped ? rank - 1 : 8 - rank;
  return [column * 100 + 50, row * 100 + 50];
}

function arrowPoint([x, y]) {
  return flipped ? [(8 - x) * 100, (8 - y) * 100] : [x * 100, y * 100];
}

function matchingMoves(from, to) {
  const legal = state?.legal_moves ?? [];
  const direct = legal.filter((move) => move.startsWith(from + to));
  if (direct.length) return direct;
  const piece = state?.board?.[from];
  if (!piece || piece.toLowerCase() !== "k") return [];
  const rank = piece === "K" ? "1" : "8";
  if (from[1] !== rank || to[1] !== rank) return [];
  const fromFile = files.indexOf(from[0]);
  const castleMoves = legal.filter((move) => {
    if (move.slice(0, 2) !== from || move[3] !== rank) return false;
    const dest = move.slice(2, 4);
    const destPiece = state?.board?.[dest];
    const isOwnRook = destPiece && destPiece.toLowerCase() === "r" && pieceColor(destPiece) === pieceColor(piece);
    return isOwnRook || Math.abs(files.indexOf(dest[0]) - fromFile) === 2;
  });
  for (const move of castleMoves) {
    const destFile = files.indexOf(move[2]);
    const short = destFile > fromFile;
    const kingDest = (short ? "g" : "c") + rank;
    const rookSq = state?.chess960 ? move.slice(2, 4) : (short ? "h" : "a") + rank;
    if (to === kingDest || to === rookSq) return [move];
  }
  return [];
}

function lastMoveGrade(last) {
  if (last?.status === "fair_play") {
    return {
      name: last.fair_play_label,
      icon: last.fair_play_flagged ? "!" : "—",
      tone: last.fair_play_flagged ? "inaccuracy" : "pending",
    };
  }
  if (last?.status === "unavailable") return missingGrade;
  const grade = grades[last?.grade] ?? unknownGrade;
  return last?.status === "preview" ? { ...grade, name: `${grade.name} · اولیه` } : grade;
}

function lastDestination(last) {
  if (!last?.uci) return undefined;
  if (last.san?.startsWith("O-O")) {
    const rank = last.color === "white" ? "1" : "8";
    return (last.san.startsWith("O-O-O") ? "c" : "g") + rank;
  }
  return last.uci.slice(2, 4);
}

function renderBoard() {
  const allowed = (state?.legal_moves ?? []).filter((move) => move.slice(0, 2) === selectedSquare);
  const targets = new Set(allowed.map((move) => move.slice(2, 4)));
  const last = state?.last_move;
  const source = last?.uci.slice(0, 2);
  const destination = lastDestination(last);
  const grade = lastMoveGrade(last);
  let badgeTile = null;
  squares.forEach(({ tile, piece, rankMark, fileMark }, index) => {
    const col = index % 8;
    const row = Math.floor(index / 8);
    const square = squareAt(col, row);
    const symbol = state?.board?.[square];
    tile.dataset.square = square;
    tile.tabIndex = square === focusSquare ? 0 : -1;
    tile.classList.toggle("dark", (row + col) % 2 === 1);
    tile.classList.toggle("last", source === square || destination === square);
    tile.classList.toggle("selected", selectedSquare === square);
    tile.classList.toggle("target", targets.has(square));
    tile.classList.toggle("occupied", Boolean(symbol));
    const isCheckedKing = symbol?.toLowerCase() === "k" && state?.turn === pieceColor(symbol)
      && state.turn_label?.includes("کیش");
    tile.classList.toggle("checked", Boolean(isCheckedKing));
    tile.setAttribute("aria-pressed", String(selectedSquare === square));
    const pieceLabel = symbol ? `، ${pieces[symbol.toLowerCase()][1]} ${names[pieceColor(symbol)]}` : "";
    const targetLabel = targets.has(square) ? "، مقصد مجاز" : "";
    const gradeLabel = destination === square && symbol ? `، آخرین حرکت: ${grade.name}` : "";
    if (gradeLabel) badgeTile = tile;
    tile.setAttribute("aria-label", `${square}${pieceLabel}${targetLabel}${gradeLabel}`);
    updateText(rankMark, col === 0 ? square[1] : "");
    updateText(fileMark, row === 7 ? square[0] : "");
    paintPiece(piece, symbol);
  });
  if (badgeTile) {
    moveBadge.className = `move-badge ${grade.tone}`;
    updateText(moveBadge, grade.icon);
    if (moveBadge.parentElement !== badgeTile) badgeTile.append(moveBadge);
  } else {
    moveBadge.remove();
  }
  renderArrows();
}

function drawArrow(start, end, color, { prominent = false, dashed = false, number } = {}) {
  const [sourceX, sourceY] = start;
  const [targetX, targetY] = end;
  const length = Math.hypot(targetX - sourceX, targetY - sourceY);
  const tail = dashed ? 24 : 0;
  const inset = 19;
  if (length <= tail + inset) return;
  const dx = (targetX - sourceX) / length;
  const dy = (targetY - sourceY) / length;
  const startX = sourceX + dx * tail;
  const startY = sourceY + dy * tail;
  const tipX = targetX - dx * inset;
  const tipY = targetY - dy * inset;
  const head = Math.min(21, (length - tail - inset) * .48);
  const neckX = tipX - dx * head;
  const neckY = tipY - dy * head;
  const tipWidth = prominent ? 10 : 9;
  const width = prominent ? 9 : 6.5;
  const outline = dashed ? "#e2e2e2" : "#111111";
  const group = graphic("g", dashed ? { opacity: .7 } : { "data-arrow": number });
  const line = { x1: startX, y1: startY, x2: neckX, y2: neckY, "stroke-linecap": "round" };
  if (dashed) line["stroke-dasharray"] = "11 11";
  group.append(
    graphic("line", { ...line, stroke: outline, "stroke-width": width + 3 }),
    graphic("line", { ...line, stroke: color, "stroke-width": width }),
    graphic("polygon", {
      points: `${tipX},${tipY} ${neckX + dy * tipWidth},${neckY - dx * tipWidth} ${neckX - dy * tipWidth},${neckY + dx * tipWidth}`,
      fill: color, stroke: outline, "stroke-width": 2, "stroke-linejoin": "round",
    }),
  );
  arrows.append(group);
}

function renderArrows() {
  const last = state?.last_move;
  const played = last?.status === "graded" && grades[last.grade] && !selectedSquare ? last : null;
  const choices = state?.candidates ?? [];
  const focused = selectedCandidate ?? choices.find((candidate) => candidate.preferred)?.uci;
  const marks = choices.filter((candidate) => candidate.arrow)
    .map(({ uci, arrow }) => ({ ...arrow, prominent: uci === focused }));
  const signature = JSON.stringify([flipped, played?.uci, played?.grade, marks]);
  if (signature === arrowSignature) return;
  arrowSignature = signature;
  arrows.replaceChildren();
  if (played) {
    drawArrow(center(played.uci.slice(0, 2)), center(lastDestination(played)),
      grades[played.grade].arrow, { dashed: true });
  }
  marks.sort((first, second) => Number(first.prominent) - Number(second.prominent));
  const badges = graphic("g", { class: "arrow-badges" });
  for (const mark of marks) {
    const from = arrowPoint(mark.origin);
    const to = arrowPoint(mark.badge);
    drawArrow(from, to, mark.color, mark);
    const [x, y] = to;
    const badge = graphic("g", { "data-number": mark.number });
    const text = graphic("text", { x, y: y + .6, "text-anchor": "middle", "dominant-baseline": "central" });
    text.textContent = mark.number;
    badge.append(graphic("circle", { cx: x, cy: y, r: 14.8, fill: mark.color, stroke: "#111111", "stroke-width": 2 }), text);
    badges.append(badge);
  }
  arrows.append(badges);
}

function renderLastMove() {
  const last = state.last_move;
  const panel = byId("last-move");
  const grade = lastMoveGrade(last);
  panel.className = `last-move ${grade.tone}`;
  updateText(byId("last-icon"), last ? grade.icon : "—");
  updateText(byId("last-caption"), last ? `آخرین حرکت ${names[last.color]}` : "آخرین حرکت");
  updateText(byId("last-grade"), last ? grade.name : "حرکتی انجام نشده");
  updateText(byId("last-san"), last?.san ?? "");
  const input = byId("last-input");
  updateText(input, last?.input_label ?? "");
  input.hidden = !last?.input_label;
  const reason = byId("last-reason");
  updateText(reason, ["graded", "preview", "fair_play"].includes(last?.status) ? last.reason ?? "" : "");
}

function candidateButton(uci) {
  const button = textElement("button", "", "candidate");
  button.type = "button";
  button.dataset.uci = uci;
  const main = textElement("span", "", "candidate-main");
  const number = textElement("span", "", "candidate-number");
  const icon = textElement("span", "", "grade-icon");
  icon.setAttribute("aria-hidden", "true");
  const notation = textElement("span", "", "candidate-notation");
  const score = textElement("bdi", "", "notation candidate-score");
  score.title = "ارزیابی از دید سفید";
  notation.append(score, textElement("bdi", "", "notation san"));
  main.append(number, icon, textElement("span", "", "candidate-grade"), textElement("span", "", "role"), notation);
  const continuation = textElement("span", "", "candidate-continuation");
  continuation.append(textElement("span", "", "candidate-sources"), textElement("bdi", "", "notation variation"));
  button.append(main, continuation);
  return button;
}

function moveSources(candidate) {
  if (!Array.isArray(candidate?.sources)) return [];
  return candidate.sources.filter((source) => source && Object.hasOwn(sourceNames, source.kind));
}

function updateCandidate(button, candidate) {
  const grade = candidate.grade === "Unconfirmed" ? unconfirmedGrade
    : grades[candidate.grade] ?? (candidate.assessment === "historical" ? historicalGrade : unknownGrade);
  button.className = `candidate ${grade.tone}`;
  const role = candidate.role;
  const [number, icon, gradeLabel, roleLabel, notation] = button.firstElementChild.children;
  const [score, san] = notation.children;
  updateText(number, candidate.arrow?.number ?? "");
  number.hidden = !candidate.arrow;
  button.style.setProperty("--arrow-color", candidate.arrow?.color ?? "");
  updateText(icon, grade.icon);
  updateText(gradeLabel, grade.name);
  updateText(roleLabel, role);
  roleLabel.hidden = !role;
  updateText(san, candidate.san);
  updateText(score, candidate.score ?? "");
  const [sourceLabel, variation] = button.lastElementChild.children;
  const sources = moveSources(candidate);
  const labels = new Set(sources.map((source) => source.label || sourceNames[source.kind]));
  updateText(sourceLabel, [...labels].join(" · "));
  sourceLabel.dataset.kind = sources.find((source) => source.kind !== "engine")?.kind ?? "engine";
  sourceLabel.hidden = !labels.size;
  updateText(variation, candidate.pv ?? "");
}

function renderCandidates() {
  const active = document.activeElement;
  const previous = [...candidates.children];
  const known = new Map(previous.map((button) => [button.dataset.uci, button]));
  const keep = new Set(state.candidates.map((candidate) => candidate.uci));
  for (const button of previous) {
    if (!keep.has(button.dataset.uci)) button.remove();
  }
  state.candidates.forEach((candidate, index) => {
    const button = known.get(candidate.uci) ?? candidateButton(candidate.uci);
    updateCandidate(button, candidate);
    const before = candidates.children[index] ?? null;
    if (button !== before) candidates.insertBefore(button, before);
  });
  if (previous.includes(active) && active.parentElement === candidates && document.activeElement !== active) {
    active.focus({ preventScroll: true });
  } else if (previous.includes(active) && !active.isConnected) {
    const successor = candidates.children[Math.min(previous.indexOf(active), candidates.children.length - 1)];
    (successor ?? byId("analysis-title")).focus({ preventScroll: true });
  }
}

function renderCandidateSelection() {
  const recommendation = state.candidates.find((candidate) => candidate.uci === selectedCandidate)
    ?? state.candidates.find((candidate) => candidate.preferred);
  for (const button of candidates.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.uci === recommendation?.uci));
  }
  const explanation = byId("explanation");
  const reason = recommendation?.lesson || recommendation?.practical_reason || recommendation?.reason || "";
  const details = moveSources(recommendation)
    .filter((source) => source.kind !== "engine")
    .map((source) => source.detail || source.label || sourceNames[source.kind])
    .filter((detail) => !reason.includes(detail));
  const provenance = [...new Set(details)].join(" · ");
  const provenanceLine = byId("candidate-provenance");
  updateText(provenanceLine, provenance);
  provenanceLine.hidden = !provenance;
  updateText(byId("candidate-explanation"), reason);
  const detailLine = byId("candidate-detail-line");
  const pv = recommendation?.mate_in || recommendation?.mate_example || recommendation?.sacrifice ||
    recommendation?.pressure || recommendation?.chain || recommendation?.plan ||
    recommendation?.sources?.some((source) => source.kind === "chatgpt")
    ? recommendation.pv : "";
  updateText(detailLine, pv);
  detailLine.hidden = !pv;
  const uci = recommendation?.uci ?? "";
  if (explanation.dataset.uci !== uci) {
    explanation.dataset.uci = uci;
    explanation.scrollTop = 0;
  }
}

function renderControls() {
  newGame.disabled = !connected || submitting || !state;
  undo.disabled = !connected || submitting || !state?.can_undo;
  redo.disabled = !connected || submitting || !state?.can_redo;
  claimButton.hidden = !state?.draw_claims?.length;
  claimButton.disabled = !connected || submitting || claimButton.hidden;
  band.disabled = !connected || submitting;
  style.disabled = !connected || submitting;
  creativePlan.disabled = !connected || submitting || !state?.creative_plans?.length;
  opening.disabled = !connected || submitting;
  whiteOpening.disabled = !connected || submitting;
  mateButton.hidden = !state || Boolean(state.fair_play_active);
  mateButton.disabled = !connected || submitting || state?.host_stopping;
  mateButton.setAttribute("aria-pressed", String(Boolean(state?.quick_mates)));
  updateText(mateButton, state?.quick_mates ? "مات‌های زودهنگام ✓" : "مات‌های زودهنگام");
  studyLibrary.hidden = !state?.mate_examples?.length;
  studyLibrary.disabled = !connected || submitting || state?.host_stopping;
  byId("creative-plan-label").classList.toggle("has-library", !studyLibrary.hidden);
  if (studyLibrary.hidden && mateGallery.open) mateGallery.close();
  const importButton = byId("load-position");
  importButton.hidden = Boolean(state?.fair_play_active);
  importButton.disabled = !connected || submitting || !state || state.host_stopping;
  const stopHost = byId("stop-host");
  stopHost.hidden = !state?.phone_only;
  stopHost.disabled = !connected || submitting || state?.host_stopping;
  const screen = state?.screen_sync;
  const screenStart = byId("screen-start");
  byId("screen-controls").hidden = !screen;
  screenStart.disabled = !screen || !connected || submitting || state?.host_stopping;
  const variant = byId("screen-960");
  variant.disabled = screenStart.disabled || Boolean(screen?.active);
  if (screen?.active) variant.checked = screen.force_960;
  screenStart.setAttribute("aria-pressed", String(Boolean(screen?.active)));
  for (const side of ["white", "black"]) {
    const turn = byId(`screen-turn-${side}`);
    turn.hidden = !screen?.pending_turn;
    turn.disabled = screenStart.disabled;
  }
  updateText(screenStart, screen?.active ? "توقف اسکن" : "اسکن خودکار صفحه");
  updateText(byId("screen-status"), screen?.message
    || "صفحهٔ شطرنج روی کامپیوتر پیدا می‌شود و حرکت‌ها به اینجا می‌آیند.");
  const cloud = state?.brilliant;
  const brilliant = byId("search-brilliant");
  const busy = cloud?.status === "requesting" || cloud?.status === "verifying";
  byId("brilliant-bar").hidden = !cloud || Boolean(state.fair_play_active);
  brilliant.disabled = !connected || submitting || (!busy && (!cloud?.configured || !cloud.available));
  brilliant.setAttribute("aria-busy", String(busy));
  updateText(brilliant, busy ? "توقف جست‌وجوی Brilliant" : "Brilliant با ChatGPT");
  updateText(byId("brilliant-status"), cloud?.message || (cloud && !cloud.configured
    ? "کلید API را روی کامپیوتر در پنل Stockfish Studio تنظیم کن."
    : ""));
  const scan = byId("tactical-scan");
  scan.disabled = !connected || submitting || !state?.legal_moves.length;
  updateText(scan, state?.tactical_status === "running" ? "توقف کاوش" : "کاوش تاکتیکی");
  updateText(byId("tactical-status"), state?.tactical_label || "");
}

function syncSelect(select, values = [], value = "") {
  const signature = values.join("|");
  if (select.dataset.options !== signature) {
    select.replaceChildren(...values.map((option) => textElement("option", option)));
    select.dataset.options = signature;
  }
  if (select.value !== value) select.value = value;
}

function accept(next) {
  if (!next || !Number.isInteger(next.version) || (state && next.version <= state.version)) return;
  const positionChanged = !state || next.revision !== state.revision;
  if (state && (next.band !== state.band || next.style !== state.style || next.creative_plan !== state.creative_plan ||
                next.opening !== state.opening || next.white_opening !== state.white_opening)) {
    selectedCandidate = null;
  }
  const before = state?.last_move;
  const after = next.last_move;
  const gradeChanged = before?.grade !== after?.grade || before?.status !== after?.status
    || before?.fair_play_label !== after?.fair_play_label;
  if (positionChanged) {
    selectedSquare = null;
    selectedCandidate = null;
    pointerOrigin = null;
    if (promotion.open) promotion.close();
    if (claimDialog.open) claimDialog.close();
    if (mateGallery.open) mateGallery.close();
  }
  state = next;
  const screenFlipped = state.screen_sync?.active ? state.screen_sync.flipped : null;
  let orientationSynced = false;
  if (typeof screenFlipped === "boolean" && screenFlipped !== lastScreenFlipped) {
    lastScreenFlipped = screenFlipped;
    if (flipped !== screenFlipped) {
      flipped = screenFlipped;
      flip.setAttribute("aria-pressed", String(flipped));
      arrowSignature = "";
      orientationSynced = true;
    }
  } else if (!state.screen_sync?.active) {
    lastScreenFlipped = null;
  }
  updateText(byId("host-mode"), state.phone_only ? "نشست فقط گوشی" : "تحلیل روی کامپیوتر");
  updateText(byId("turn"), state.turn_label);
  updateText(byId("move-number"), Number.isInteger(state.fullmove_number)
    ? `${state.chess960 ? "Chess960 · " : ""}حرکت ${moveNumbers.format(state.fullmove_number)}` : "");
  updateText(byId("search-status"), state.analysis_label);
  byId("evaluation").hidden = !state.score;
  updateText(byId("evaluation-value"), state.score ?? "");
  syncSelect(band, state.bands, state.band);
  syncSelect(style, state.styles, state.style);
  syncSelect(creativePlan, state.creative_plans, state.creative_plan);
  syncSelect(opening, state.openings, state.opening);
  syncSelect(whiteOpening, state.white_openings, state.white_opening);
  byId("band-label").hidden = state.bands.length === 0;
  byId("preferences").hidden = state.fair_play_active;
  byId("creative-plan-label").hidden = !state.creative_plans?.length;
  if (!state.candidates.some((candidate) => candidate.uci === selectedCandidate)) selectedCandidate = null;
  renderCandidates();
  renderCandidateSelection();
  if (positionChanged || gradeChanged || before?.reason !== after?.reason) renderLastMove();
  if (positionChanged || gradeChanged || orientationSynced) renderBoard();
  else renderArrows();
  const openingLine = byId("opening-line");
  updateText(openingLine, state.opening_text);
  openingLine.hidden = !state.opening_text;
  const pressureStatus = byId("pressure-status");
  updateText(pressureStatus, state.pressure_status);
  pressureStatus.hidden = !state.pressure_status;
  renderControls();
}

function connection(status, text = statusLabels[status]) {
  const badge = byId("connection");
  if (badge.dataset.status !== status || badge.textContent !== text) {
    badge.dataset.status = status;
    badge.textContent = text;
  }
  connected = status === "connected";
  renderControls();
}

function showActionStatus(text = "") {
  const output = byId("action-status");
  output.textContent = text;
  output.hidden = !text;
}

async function request(path, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 3500);
  try {
    const response = await fetch(path, { ...options, cache: "no-store", signal: controller.signal });
    if (response.status === 403 || response.status === 404) {
      linkExpired = true;
      throw new Error("pairing");
    }
    if (response.status === 304) return {};
    return { response, data: await response.json() };
  } finally {
    clearTimeout(timeout);
  }
}

function lostConnection() {
  if (linkExpired) {
    connection("lost", "پیوند منقضی شده");
    showActionStatus("برای اتصال دوباره، پیوند تازه را در برنامهٔ کامپیوتر باز کنید.");
  } else {
    connection("lost");
  }
}

async function poll() {
  try {
    const { response, data } = await request("api/state");
    if (response && !response.ok) throw new Error("connection");
    if (data) accept(data);
    if (state?.host_stopping) {
      connection("lost", "میزبان متوقف شد");
      return;
    }
    connection("connected");
  } catch {
    lostConnection();
  } finally {
    const phase = state?.brilliant?.status;
    const analysing = connected && (state?.analysis_status === "pending" || state?.analysis_status === "refining"
      || phase === "requesting" || phase === "verifying");
    const interval = state?.screen_sync?.active ? 65 : analysing ? 180 : 450;
    if (!linkExpired && !state?.host_stopping) setTimeout(poll, document.hidden ? 1500 : interval);
  }
}

async function perform(action, args = {}, report = showActionStatus) {
  if (!state || !connected || submitting) return false;
  submitting = true;
  showActionStatus();
  renderControls();
  try {
    const { response, data } = await request("api/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, revision: state.revision, ...args }),
    });
    if (data.state) accept(data.state);
    if (!response.ok) report(data.error || "انجام درخواست ممکن نشد.");
    if (response.ok && state.host_stopping) connection("lost", "میزبان متوقف شد");
    return response.ok;
  } catch {
    lostConnection();
    if (!linkExpired && !state?.host_stopping) report("درخواست کامل نشد. اتصال در حال بررسی است.");
    return false;
  } finally {
    submitting = false;
    band.value = state.band;
    style.value = state.style;
    creativePlan.value = state.creative_plan ?? "";
    opening.value = state.opening;
    whiteOpening.value = state.white_opening ?? "";
    renderControls();
  }
}

function choosePromotion(moves) {
  const options = byId("promotion-options");
  options.replaceChildren(...moves.map((uci) => {
    const symbol = uci[4];
    const piece = makePiece();
    paintPiece(piece, state.turn === "white" ? symbol.toUpperCase() : symbol);
    const button = textElement("button", "", "quiet-button");
    button.type = "button";
    button.append(piece.element, textElement("span", pieces[symbol][1]));
    button.addEventListener("click", () => {
      promotion.close();
      selectedSquare = null;
      renderBoard();
      perform("move", { uci });
    });
    return button;
  }));
  promotion.showModal();
}

function tryMove(from, to) {
  if (!from || !to) return false;
  const moves = matchingMoves(from, to);
  if (!moves.length) return false;
  if (moves.length > 1) choosePromotion(moves);
  else {
    selectedSquare = null;
    renderBoard();
    perform("move", { uci: moves[0] });
  }
  return true;
}

function selectSquare(square) {
  if (!state || !connected || submitting || promotion.open) return;
  if (selectedSquare === square) selectedSquare = null;
  else if (tryMove(selectedSquare, square)) return;
  else {
    const symbol = state.board[square];
    selectedSquare = symbol && pieceColor(symbol) === state.turn ? square : null;
  }
  renderBoard();
}

board.addEventListener("click", (event) => {
  if (suppressClick && event.detail) return;
  const tile = event.target.closest(".square");
  if (tile) selectSquare(tile.dataset.square);
});
board.addEventListener("pointerdown", (event) => {
  if (!event.isPrimary || event.button !== 0) return;
  suppressClick = false;
  const tile = event.target.closest(".square");
  pointerOrigin = tile ? { id: event.pointerId, square: tile.dataset.square } : null;
});
board.addEventListener("pointerup", (event) => {
  if (pointerOrigin?.id !== event.pointerId) return;
  const from = pointerOrigin.square;
  pointerOrigin = null;
  const to = document.elementFromPoint(event.clientX, event.clientY)?.closest(".square")?.dataset.square;
  if (!to || to === from || !connected || submitting || promotion.open) return;
  suppressClick = true;
  if (!tryMove(from, to)) selectSquare(from);
});
board.addEventListener("pointercancel", () => { pointerOrigin = null; });
board.addEventListener("focusin", (event) => {
  const tile = event.target.closest(".square");
  if (!tile || tile.dataset.square === focusSquare) return;
  const previous = board.querySelector('[tabindex="0"]');
  if (previous) previous.tabIndex = -1;
  tile.tabIndex = 0;
  focusSquare = tile.dataset.square;
});
board.addEventListener("keydown", (event) => {
  const shift = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
  if (!shift) return;
  const index = squares.findIndex(({ tile }) => tile === event.target);
  if (index < 0) return;
  event.preventDefault();
  const col = index % 8 + shift[0];
  const row = Math.floor(index / 8) + shift[1];
  if (col >= 0 && col < 8 && row >= 0 && row < 8) squares[row * 8 + col].tile.focus();
});

candidates.addEventListener("click", (event) => {
  const choice = event.target.closest(".candidate")?.dataset.uci;
  if (!choice) return;
  selectedCandidate = selectedCandidate === choice ? null : choice;
  selectedSquare = null;
  renderCandidateSelection();
  renderBoard();
});

band.addEventListener("change", () => perform("band", { band: band.value }));
style.addEventListener("change", () => perform("preferences", { style: style.value }));
creativePlan.addEventListener("change", () => perform("preferences", { creative_plan: creativePlan.value }));
opening.addEventListener("change", () => perform("preferences", { opening: opening.value }));
whiteOpening.addEventListener("change", () => perform("preferences", { white_opening: whiteOpening.value }));
newGame.addEventListener("click", () => perform("reset"));
byId("screen-start").addEventListener("click", () => {
  if (state?.screen_sync?.active) perform("screen_stop");
  else perform("screen_start", { chess960: byId("screen-960").checked });
});
for (const side of ["white", "black"]) {
  byId(`screen-turn-${side}`).addEventListener("click", () => perform("screen_turn", { side }));
}
byId("search-brilliant").addEventListener("click", () => {
  const phase = state?.brilliant?.status;
  perform(phase === "requesting" || phase === "verifying" ? "cancel_brilliant" : "brilliant");
});

const positionImport = byId("position-import");
const importFormat = byId("import-format");
const positionText = byId("position-text");
const positionError = byId("position-error");
const pgnFile = byId("pgn-file");

function reportPositionError(message = "") {
  updateText(positionError, message);
  positionError.hidden = !message;
}
function updateImportFormat() {
  const isPgn = importFormat.value === "PGN";
  byId("pgn-file-label").hidden = !isPgn;
  byId("pgn-file").value = "";
  positionText.maxLength = isPgn ? 45000 : 160;
  updateText(byId("position-text-label"), isPgn ? "متن PGN" : "متن FEN یا شمارهٔ شروع، مثلاً 960 123");
  reportPositionError();
}

byId("load-position").addEventListener("click", () => {
  positionText.value = "";
  importFormat.value = "FEN";
  updateImportFormat();
  positionImport.showModal();
});
importFormat.addEventListener("change", updateImportFormat);
byId("cancel-position-import").addEventListener("click", () => positionImport.close());
pgnFile.addEventListener("change", async () => {
  const file = pgnFile.files?.[0];
  if (!file) return;
  if (file.size > 45000) {
    reportPositionError("فایل PGN باید حداکثر ۴۵ کیلوبایت باشد.");
    return;
  }
  try {
    const text = await file.text();
    if (importFormat.value === "PGN" && positionImport.open && pgnFile.files?.[0] === file) {
      positionText.value = text;
      reportPositionError();
    }
  } catch {
    reportPositionError("خواندن فایل PGN ممکن نشد.");
  }
});
byId("position-import-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const confirm = byId("confirm-position-import");
  if (confirm.disabled) return;
  confirm.disabled = true;
  reportPositionError();
  try {
    const action = importFormat.value === "PGN" ? "load_pgn" : "load_fen";
    if (await perform(action, { position: positionText.value.trim() }, reportPositionError)) positionImport.close();
  } finally {
    confirm.disabled = false;
  }
});

const hostStopDialog = byId("host-stop-dialog");
byId("stop-host").addEventListener("click", () => hostStopDialog.showModal());
byId("cancel-host-stop").addEventListener("click", () => hostStopDialog.close());
byId("host-stop-form").addEventListener("submit", () => perform("stop_host"));

byId("tactical-scan").addEventListener("click", () => perform(state?.tactical_status === "running" ? "cancel_scan" : "scan"));
undo.addEventListener("click", () => perform("undo"));
redo.addEventListener("click", () => perform("redo"));
flip.addEventListener("click", () => {
  flipped = !flipped;
  flip.setAttribute("aria-pressed", String(flipped));
  renderBoard();
});
claimButton.addEventListener("click", () => {
  const claims = state?.draw_claims;
  if (!claims?.length || claimButton.disabled) return;
  if (claims[0].uci === null) {
    perform("claim_draw");
    return;
  }
  claimMove.replaceChildren(...claims.map(({uci, san, rule}) => {
    const option = textElement("option", `${san} · ${rule}`);
    option.value = uci;
    return option;
  }));
  claimDialog.showModal();
});
byId("cancel-claim").addEventListener("click", () => claimDialog.close());
byId("draw-claim-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const uci = claimMove.value;
  claimDialog.close();
  perform("claim_draw", {uci});
});

function showMateExample() {
  const example = state?.mate_examples?.find(({id}) => id === mateChoice.value);
  updateText(byId("mate-example-line"), example?.moves ?? "");
  updateText(byId("mate-example-reason"), example?.reason ?? "");
}

mateButton.addEventListener("click", () => perform("quick_mates"));
studyLibrary.addEventListener("click", () => {
  if (!state?.mate_examples?.length) return;
  const groups = [
    ["reference", "خط‌های ارسالی"], ["study", "بازی‌های طراحی‌شده"], ["classic", "دام‌ها و الگوهای گشایشی"],
  ];
  mateChoice.replaceChildren(...groups.map(([group, label]) => {
    const options = document.createElement("optgroup");
    options.label = label;
    for (const {id, title, outcome} of state.mate_examples.filter((example) => example.group === group)) {
      const option = textElement("option", `${title} · ${outcome}`);
      option.value = id;
      options.append(option);
    }
    return options;
  }));
  if (state.mate_matches?.length) mateChoice.value = state.mate_matches[0];
  showMateExample();
  mateGallery.showModal();
});
mateChoice.addEventListener("change", showMateExample);
byId("close-mate-gallery").addEventListener("click", () => mateGallery.close());
byId("mate-example-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const id = mateChoice.value;
  mateGallery.close();
  perform("mate_example", {id, tactical_start: event.submitter?.value === "tactical"});
});

renderBoard();
poll();
