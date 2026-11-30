// Chess Motif Similarity — frontend logic
// ----------------------------------------------------------------------------
import { Chess }       from 'https://cdn.jsdelivr.net/npm/chess.js@1.4.0/+esm';
import { BoardPlayback, escapeHtml } from './board.js';

// ── DOM refs ────────────────────────────────────────────────────────────────
const picker       = document.getElementById('study-picker');
const queryBoardEl = document.getElementById('query-board');
const queryMeta    = document.getElementById('query-meta');
const queryPlayer  = document.getElementById('query-player');
const queryLinesEl = document.getElementById('query-lines');
const grid         = document.getElementById('results-grid');
const status       = document.getElementById('status');
const profilesEl   = document.getElementById('profiles');
const resetBtn     = document.getElementById('reset');
const topKSelect   = document.getElementById('top-k');
const resultsTitle = document.getElementById('results-title');
const menuToggle   = document.getElementById('menu-toggle');
const drawer       = document.getElementById('controls-drawer');
const backdrop     = document.getElementById('drawer-backdrop');
const sliderInfoBtn = document.getElementById('slider-info');
const infoModal    = document.getElementById('info-modal');
const infoClose    = document.getElementById('info-close');
const focusView    = document.getElementById('focus-view');
const aestheticsOn = document.getElementById('w-aes-on');
const aestheticsBlock = document.getElementById('aesthetics-block');
const rankAbml     = document.getElementById('rank-abml');

const SLIDER_IDS = {
  weights: { 'w-bm25': 'v-bm25', 'w-tac': 'v-tac', 'w-mov': 'v-mov', 'w-gen': 'v-gen',
             'w-aes': 'v-aes' },
  boosts:  { 'b-static': 'v-bs', 'b-line': 'v-bl' },
};
// 'w-aes' is the weight the aesthetic measure gets WHEN IT IS ON. Whether it
// is on at all is the checkbox, and it defaults to off: the measure has not
// been tested against expert labels, and off means the server does not compute
// it rather than computing it and multiplying by zero.
const DEFAULTS = {
  weights: { 'w-bm25': 0.50, 'w-tac': 0.25, 'w-mov': 0.15, 'w-gen': 0.10,
             'w-aes': 0.20 },
  boosts:  { 'b-static': 1.0, 'b-line': 2.0 },
  aesthetics: false,
};

// ── Page mode ────────────────────────────────────────────────────────────────
// '/testing' serves the original behavior; '/' serves the default (expert
// review) behavior. The mode is also stamped on <html data-mode> in index.html.
const MODE = document.documentElement.dataset.mode === 'testing' ? 'testing' : 'default';

// ── Study numbering ──────────────────────────────────────────────────────────
// Studies are indexed 0..N-1 (`study_0`..`study_<N-1>`) but shown to the expert
// as 1..N. The canonical `study_<n>` string stays the API contract; only what a
// human reads is +1.
function toDisplayIndex(internalIdx) { return internalIdx + 1; }
function toInternalIndex(displayVal) { return displayVal - 1; }
function displayStudyId(studyId) {
  const m = /^study_(\d+)$/.exec(studyId);
  if (m) return `study_${Number(m[1])}`;
  if (studyId.startsWith('nunn_')) return studyId;
  throw new Error(`unexpected study_id format: ${studyId}`);
}

// ── State ───────────────────────────────────────────────────────────────────
let queryPlayback   = null;
let resultPlaybacks = new Map();
// Every scored line of the last response, by line_key — displayed or not.
// Sibling lines are rendered and marked straight out of this, with no refetch.
let poolByKey       = new Map();
// study_id -> its lines, best first. Drives the "N other lines" expander.
let poolByStudy     = new Map();
// Studies whose sibling lines are currently expanded. Reset on every re-rank:
// new weights mean a new pool, so a stale expansion would show old rows.
let expandedStudies = new Set();
let currentQuery    = null;
// Which line of the query study we search with: 'main', or 'var<n>'. Lines are
// the retrieval unit now, so the main line is just lines[0] rather than a
// special "no variation selected" case.
let currentQueryLine = 'main';
let currentStudyData = null;     // last /api/study response, to re-render after line change
let activeProfile   = null;
let inflightCtrl    = null;
let debounceTimer   = null;
let totalStudies    = 0;         // count of studies (study_0 .. study_<total-1>)
let currentIndex    = 0;         // currently displayed index

// ── Expert marking (for PGN export) ─────────────────────────────────────────
// marks: line_key -> 'similar' | 'different', where line_key is
// "<study_id>#<line_id>". A result is one LINE, so two lines of the same study
// are marked independently — which is what the export's
// (candidate_id, candidate_line) pair records. Selecting
// the same label again clears it. Cleared whenever the query study changes,
// because a mark only means anything relative to a fixed query.
let marks         = new Map();
let lastResults   = [];          // last /api/similar `results` array (similarity order)
let lastResponse  = null;        // last /api/similar full response (weights_used, field_boosts, query_*)

// ── Default-page state (expert review) ───────────────────────────────────────
let lastDisplayResults = [];     // results in shown order (randomized in default mode)
let lastSeed           = null;   // seed used for the shuffle (recorded in export)
let focusedResultId    = null;   // line_key of the enlarged/focused card, or null
let focusPlayback      = null;   // BoardPlayback for the enlarged focus view, or null

// ── Init ────────────────────────────────────────────────────────────────────
init().catch(err => {
  console.error(err);
  status.textContent = 'init failed — see console';
});

async function init() {
  await loadStudies();
  await loadProfiles();
  wireSliders();
  wireAesthetics();
  wireRankBy();
  wireResetAndKeys();
  wireModeLink();
  wireDrawer();
  wireInfoModal();
  buildExportBar();
  await loadStudyByIndex(0);
}

// Switch link between the default and testing pages.
function wireModeLink() {
  const link = document.getElementById('mode-link');
  if (!link) return;
  if (MODE === 'default') { link.href = '/testing'; link.textContent = 'testing mode →'; }
  else                    { link.href = '/';        link.textContent = '← default mode'; }
}

// ── Re-rank drawer (burger-triggered off-canvas panel) ───────────────────────
function wireDrawer() {
  menuToggle.addEventListener('click', () => setDrawer(!drawer.classList.contains('is-open')));
  backdrop.addEventListener('click', () => setDrawer(false));
  // Esc closes the drawer — but only once the info popup (which opens from
  // inside the drawer) is already closed, so one press dismisses one layer.
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && infoModal.hidden && drawer.classList.contains('is-open')) {
      setDrawer(false);
    }
  });
}
function setDrawer(open) {
  drawer.classList.toggle('is-open', open);
  drawer.setAttribute('aria-hidden', String(!open));
  backdrop.hidden = !open;
  menuToggle.setAttribute('aria-expanded', String(open));
}

// ── Info popup (what each control does) ──────────────────────────────────────
function wireInfoModal() {
  sliderInfoBtn.addEventListener('click', () => setInfoModal(true));
  infoClose.addEventListener('click', () => setInfoModal(false));
  // Click outside the card (on the dimmed background) closes it.
  infoModal.addEventListener('click', (e) => { if (e.target === infoModal) setInfoModal(false); });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !infoModal.hidden) setInfoModal(false);
  });
}
function setInfoModal(open) { infoModal.hidden = !open; }

// ── Numerical study picker ─────────────────────────────────────────────────
// Study IDs follow the `study_<n>` convention (study_0 .. study_<total-1>).
// We fetch only the total count once, then compose IDs directly from the
// numerical input — no list cached, no index→id mapping table.
/*async function loadStudies() {
  const r = await fetch('/api/studies?limit=1');
  if (!r.ok) throw new Error('GET /api/studies failed');
  const data = await r.json();
  totalStudies = data.total;
  if (!Number.isFinite(totalStudies) || totalStudies <= 0) {
    throw new Error('study count is empty');
  }

  picker.disabled = false;
  picker.min   = '1';
  picker.max   = String(totalStudies);
  picker.value = '1';

  // Commit on change/Enter. Typing alone shouldn't fire a request per keystroke.
  // The picker shows 1..N; we map back to the 0-based index before loading.
  picker.addEventListener('change', () => loadStudyByIndex(toInternalIndex(Number(picker.value))));
  picker.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { picker.blur(); loadStudyByIndex(toInternalIndex(Number(picker.value))); }
  });
}*/
let studyIds = [];   // real ids from the backend, e.g. ["study_0", ..., "nunn_3", ...]

async function loadStudies() {
  const r = await fetch('/api/studies?limit=1000000&offset=0');
  if (!r.ok) throw new Error('GET /api/studies failed');
  const data = await r.json();

  studyIds = data.items.map(it => it.study_id);
  totalStudies = studyIds.length;
  if (totalStudies === 0) throw new Error('study count is empty');
  // Fail fast if the page didn't get every study it claims to list.
  if (totalStudies !== data.total) {
    throw new Error(`got ${totalStudies} ids but total=${data.total}; raise the limit`);
  }

  picker.disabled = false;
  picker.min   = '1';
  picker.max   = String(totalStudies);
  picker.value = '1';

  picker.addEventListener('change', () => loadStudyByIndex(toInternalIndex(Number(picker.value))));
  picker.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { picker.blur(); loadStudyByIndex(toInternalIndex(Number(picker.value))); }
  });
}

/**
 * Load the study at `n`, clamping to [0, totalStudies - 1]. The study_id
 * is composed directly as `study_<clamped>` and fetched from the API.
 */
async function loadStudyByIndex(n) {
  const max = totalStudies - 1;

  const clamped = Math.max(0, Math.min(max, Number.isFinite(n) ? Math.floor(n) : 0));
  currentIndex = clamped;
  picker.value = String(toDisplayIndex(clamped));

  //await loadQuery(`study_${clamped}`);
  await loadQuery(studyIds[clamped]);   // real id — could be study_7 or nunn_3
}

// ── Profiles ────────────────────────────────────────────────────────────────
async function loadProfiles() {
  const r = await fetch('/api/profiles');
  if (!r.ok) return;
  const data = await r.json();
  profilesEl.innerHTML = '';
  for (const name of Object.keys(data)) {
    const btn = document.createElement('button');
    btn.className = 'profile-btn';
    btn.textContent = name;
    btn.dataset.name = name;
    btn.dataset.preset = JSON.stringify(data[name]);
    btn.addEventListener('click', () => applyProfile(name, data[name]));
    profilesEl.appendChild(btn);
  }
}

function applyProfile(name, preset) {
  const w = preset.weights, b = preset.field_boosts;
  setSlider('w-bm25', w.bm25_pct);
  setSlider('w-tac',  w.tactic_jaccard);
  setSlider('w-mov',  w.move_edit_sim);
  setSlider('w-gen',  w.general_jaccard);
  // No profile carries an aesthetic weight — they are presets of the four
  // measures that have been through a labelling session — so picking one
  // switches the aesthetic measure off.
  setAesthetics(w.aesthetic_sim);
  setSlider('b-static', b.static);
  setSlider('b-line',   b.line);
  activeProfile = name;
  paintActiveProfile();
  refresh();
}
function paintActiveProfile() {
  for (const btn of profilesEl.querySelectorAll('.profile-btn'))
    btn.classList.toggle('active', btn.dataset.name === activeProfile);
}
function clearActiveProfile() { activeProfile = null; paintActiveProfile(); }

// ── Sliders ─────────────────────────────────────────────────────────────────
function wireSliders() {
  const all = { ...SLIDER_IDS.weights, ...SLIDER_IDS.boosts };
  for (const [inputId, valueId] of Object.entries(all)) {
    const input = document.getElementById(inputId);
    const value = document.getElementById(valueId);
    input.addEventListener('input', () => {
      value.textContent = formatVal(inputId, input.value);
      clearActiveProfile();
      scheduleRefresh();
    });
  }
}
function setSlider(id, val) {
  const input = document.getElementById(id);
  if (!input) return;
  input.value = val;
  const valueId = (SLIDER_IDS.weights[id] || SLIDER_IDS.boosts[id]);
  if (valueId) document.getElementById(valueId).textContent = formatVal(id, val);
}
function formatVal(id, v) {
  return id.startsWith('w-') ? Number(v).toFixed(2) : Number(v).toFixed(1);
}

// ── The aesthetics switch ───────────────────────────────────────────────────
// One control, two states. Off, the weight is not sent at all and the server
// does not compute the measure; the slider is disabled because a weight for a
// measure that is not running would be a number with nothing to act on.
function syncAestheticsUi() {
  const on = aestheticsOn.checked;
  document.getElementById('w-aes').disabled = !on;
  aestheticsBlock.classList.toggle('off', !on);
}
// `weight` is the value a profile or preset asks for; undefined or null means
// the preset does not use the measure, which is the off state.
function setAesthetics(weight) {
  aestheticsOn.checked = weight != null;
  if (weight != null) setSlider('w-aes', weight);
  syncAestheticsUi();
}

function wireAesthetics() {
  aestheticsOn.addEventListener('change', () => {
    syncAestheticsUi();
    clearActiveProfile();
    refresh();
  });
  syncAestheticsUi();
}

// ── Ranking by the ABML model ───────────────────────────────────────────────
// Off: the pool is ordered by the weighted blend. On: by the ABML model's score
// of the two studies (main lines), the blend breaking ties. The server refuses
// it for a variation of the query and the status line says so.
function wireRankBy() {
  rankAbml.addEventListener('change', () => refresh());
}

function wireResetAndKeys() {
  resetBtn.addEventListener('click', () => {
    Object.entries({ ...DEFAULTS.weights, ...DEFAULTS.boosts })
          .forEach(([k, v]) => setSlider(k, v));
    aestheticsOn.checked = DEFAULTS.aesthetics;
    syncAestheticsUi();
    clearActiveProfile();
    refresh();
  });

  // Top-K control: change requests a new sized result set.
  if (topKSelect) {
    topKSelect.addEventListener('change', () => refresh());
  }

  // For "auto" mode, refresh when the window resizes (debounced) — the
  // column count may have changed, so the auto top-K target changes too.
  let resizeTimer = null;
  window.addEventListener('resize', () => {
    if (!topKSelect || topKSelect.value !== 'auto') return;
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => refresh(), 250);
  });

  document.addEventListener('keydown', (e) => {
    const tag = (e.target.tagName || '').toUpperCase();
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

    // Esc releases a focused result back to the query board.
    if (e.key === 'Escape' && focusedResultId) {
      toggleFocus(focusedResultId); e.preventDefault(); return;
    }

    if (e.key === 'ArrowDown' && currentIndex < totalStudies - 1) {
      loadStudyByIndex(currentIndex + 1); e.preventDefault(); return;
    }
    if (e.key === 'ArrowUp' && currentIndex > 0) {
      loadStudyByIndex(currentIndex - 1); e.preventDefault(); return;
    }

    // Left/Right/Space/Home/End drive the query board — or, when a result is
    // focused, that result's enlarged focus-view board.
    const board = focusedResultId ? focusPlayback : queryPlayback;
    if (!board) return;
    if (e.key === 'ArrowRight') { board._onButton('next'); e.preventDefault(); }
    else if (e.key === 'ArrowLeft')  { board._onButton('prev'); e.preventDefault(); }
    else if (e.key === ' ')          { board._onButton('play'); e.preventDefault(); }
    else if (e.key === 'Home')       { board._onButton('first'); e.preventDefault(); }
    else if (e.key === 'End')        { board._onButton('last'); e.preventDefault(); }
  });
}

// ── Query loading ───────────────────────────────────────────────────────────
async function loadQuery(studyId) {
  currentQuery = studyId;
  currentQueryLine = 'main';        // reset to the main line on study change
  focusedResultId = null;           // release any focused result
  clearMarks();                     // marks are relative to the query study
  const r = await fetch(`/api/study/${encodeURIComponent(studyId)}`);
  if (!r.ok) {
    queryMeta.innerHTML = `<p class="muted">Failed to load ${studyId}.</p>`;
    return;
  }
  currentStudyData = await r.json();
  renderQueryView();
  await refresh();
}

/**
 * Re-render the query board, line picker, and metadata block to reflect
 * the active study + variant. Called after both study changes and variant
 * switches.
 */
function renderQueryView() {
  const data = currentStudyData;
  if (!data) return;

  // The active line. Every line carries its own fen_start — a variation
  // begins from a mid-game position, so the study root would not replay it.
  const active = activeLine(data);
  const fenStart = active.fen_start || '8/8/8/8/8/8/8/8 w - - 0 1';
  const uciMoves = active.uci_moves || [];
  const label = active.label;

  // Rebuild the query playback widget.
  if (queryPlayback) { queryPlayback.destroy(); queryPlayback = null; }
  queryBoardEl.innerHTML = '';
  queryPlayer.innerHTML  = '';
  queryPlayback = new BoardPlayback({
    boardHost:    queryBoardEl,
    controlsHost: queryPlayer,
    fenStart,
    lines: [{ label, uci: uciMoves, fenStart }],
    cgOptions:    { coordinates: true },
  });

  // Line picker (main + each variation).
  queryLinesEl.innerHTML = renderQueryLines(data);
  queryLinesEl.querySelectorAll('.qline-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const lineId = btn.dataset.line;
      if (lineId === currentQueryLine) return;
      currentQueryLine = lineId;
      renderQueryView();
      refresh();
    });
  });

  queryMeta.innerHTML = renderMeta(data);
}

// The currently selected line of the query study. Fails loudly rather than
// silently falling back to the main line: a stale line id means the UI and the
// server disagree about what is being searched.
function activeLine(data) {
  const line = (data.lines || []).find(l => l.line_id === currentQueryLine);
  if (!line) throw new Error(`query line '${currentQueryLine}' not in study ${data.study_id}`);
  return line;
}

function renderQueryLines(data) {
  const btn = (l) => {
    const isActive = l.line_id === currentQueryLine;
    const plies = (l.uci_moves || []).length;
    const depthBadge = l.variant_depth > 1 ? ` <em>d${l.variant_depth}</em>` : '';
    // A refuted try is a legitimate line to search with, but it is a line that
    // does not actually happen — flag it so the expert is never misled.
    const roleCls = l.role === 'try_refuted' ? ' role-refuted'
                  : l.role === 'dual' ? ' role-dual' : '';
    return `<button class="qline-btn${isActive ? ' active' : ''}${roleCls}"
                    data-line="${escapeHtml(l.line_id)}"
                    title="${escapeHtml(l.role_label)} - ${plies} plies${l.variant_depth ? `, depth ${l.variant_depth}` : ''}">
              ${escapeHtml(l.label)}${depthBadge}<em>${plies}p</em>
            </button>`;
  };
  let html = `<span class="label">query line — pick any line to re-rank against it</span>`;
  html += `<div class="lines-list">`;
  html += (data.lines || []).map(btn).join('');
  html += `</div>`;
  return html;
}

function renderMeta(data) {
  const m = data.metadata || {};
  const active = activeLine(data);
  const activeLineLabel =
    `${active.label} — ${active.role_label} (${(active.uci_moves || []).length} plies)`;
  const currScope = active.label;
  return `
    <div class="row"><span class="k">study_id</span>
      <span class="v">${escapeHtml(displayStudyId(data.study_id))}</span></div>
    <div class="row"><span class="k">event</span>
      <span class="v">${escapeHtml(m.event || '—')}</span></div>
    <div class="row"><span class="k">white</span>
      <span class="v">${escapeHtml(m.white || '—')}</span></div>
    <div class="row"><span class="k">black</span>
      <span class="v">${escapeHtml(m.black || '—')}</span></div>
    <div class="row"><span class="k">result</span>
      <span class="v">${escapeHtml(m.result || '—')}</span></div>
    <div class="row"><span class="k">query line</span>
      <span class="v">${escapeHtml(activeLineLabel)}</span></div>
    <div class="row"><span class="k">lines</span>
      <span class="v">${data.n_lines} (1 main + ${data.n_lines - 1} variations)</span></div>
    <div class="row"><span class="k">solver</span>
      <span class="v">${escapeHtml(data.spec_start?.solver || '—')}</span></div>
    <div class="row"><span class="k">themes ${escapeHtml(currScope)}</span>
      <span class="v themes">${renderActiveThemes(data)}</span></div>
  `;
}

/**
 * Themes of the currently selected line only — not the union over the study
 * tree. Showing tree-wide themes here would advertise motifs that are not in
 * the line being searched with (spec G8).
 *
 * The API contract is fixed — fail fast if `dynamic_tactics` is missing so the
 * gap is obvious instead of silently showing a flat list.
 */
function renderActiveThemes(data) {
  const line = activeLine(data);
  if (!Array.isArray(line.dynamic_tactics)) {
    throw new Error(`line ${line.line_id} is missing dynamic_tactics`);
  }
  const themes = line.dynamic_tactics;
  const scope  = line.label;

  if (!themes.length) {
    return `<span class="themes-empty">no themes detected</span>`;
  }

  const shown = themes.slice(0, 14).map(t => {
    const kind = t.split(':')[0];
    return `<span title="${escapeHtml(t)}">${escapeHtml(kind)}</span>`;
  }).join('');
  const more = themes.length > 14
    ? `<span class="muted">+${themes.length - 14}</span>` : '';
  return `${shown}${more}`;/*`<span class="themes-scope">${scope}:</span>*/
}

// ── Similarity refresh ──────────────────────────────────────────────────────
function scheduleRefresh() {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(refresh, 120);
}

/**
 * Decide how many results to request. "auto" sizes to roughly fill the grid
 * with two rows: round up to the next multiple of the visible column count.
 */
function chosenTopK() {
  const v = topKSelect ? topKSelect.value : '5';
  if (v !== 'auto') return Math.max(1, parseInt(v, 10));
  // Read the resolved column count from the grid's computed style.
  try {
    const cs = getComputedStyle(grid);
    const cols = (cs.gridTemplateColumns || '')
      .trim().split(/\s+/).filter(Boolean).length || 4;
    return Math.max(4, Math.min(36, cols * 3));   // ~3 rows
  } catch {
    return 12;
  }
}

async function refresh() {
  if (!currentQuery) return;
  if (inflightCtrl) inflightCtrl.abort();
  inflightCtrl = new AbortController();

  const top_k = chosenTopK();

  const body = {
    query_id: currentQuery,
    query_line: currentQueryLine,
    weights: {
      bm25_pct:        Number(document.getElementById('w-bm25').value),
      tactic_jaccard:  Number(document.getElementById('w-tac').value),
      move_edit_sim:   Number(document.getElementById('w-mov').value),
      general_jaccard:  Number(document.getElementById('w-gen').value),
      // Omitted when off. The server treats an absent key as "do not compute
      // this measure", which is not the same as a weight of 0 — that would
      // still compute it and show it on every card.
      ...(aestheticsOn.checked
          && { aesthetic_sim: Number(document.getElementById('w-aes').value) }),
    },
    field_boosts: {
      static: Number(document.getElementById('b-static').value),
      line:   Number(document.getElementById('b-line').value),
    },
    top_k,
    // Counts candidate LINES, not studies, so it has to be several times
    // larger than a per-study pool to surface as many distinct studies.
    candidate_pool: Math.max(200, top_k * 12),
    rank_by: rankAbml.checked ? 'abml' : 'combined',
  };

  grid.classList.add('loading');
  status.textContent = 'searching…';
  const t0 = performance.now();

  try {
    const r = await fetch('/api/similar', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: inflightCtrl.signal,
    });
    if (!r.ok) {
      // The server's own reason, e.g. that the ABML model needs the main line.
      const detail = (await r.json().catch(() => null))?.detail;
      throw new Error(typeof detail === 'string' ? detail : `POST /api/similar -> ${r.status}`);
    }
    const data = await r.json();
    lastResponse = data;
    lastResults  = data.results || [];

    // Default page: randomize display order within the top similar set, using a
    // seed fixed per query so the layout is reproducible (and recorded on export).
    if (MODE === 'default') {
      lastSeed = seedFromQuery(currentQuery, currentQueryLine);
      indexPool(data.pool || []);
      lastDisplayResults = seededShuffle(lastResults.slice(), lastSeed);
    } else {
      lastSeed = null;
      lastDisplayResults = lastResults;
    }

    if (resultsTitle) {
      if (MODE === 'default') {
        // Blinded: don't reveal that the list is ranked by similarity.
        resultsTitle.textContent = `${data.results.length} lines to review`;
      } else {
        const focus = data.query_line === 'main'
          ? 'the main line' : data.query_line.toUpperCase();
        resultsTitle.textContent = `Top ${data.results.length} similar to ${focus}`;
      }
    }

    // A previously focused result may no longer be present after re-ranking.
    if (focusedResultId && !lastDisplayResults.some(x => x.line_key === focusedResultId)) {
      focusedResultId = null;
    }

    renderResults(lastDisplayResults);
    updateExportBar();
    const ms = (performance.now() - t0).toFixed(0);
    status.textContent = MODE === 'default'
      ? `${data.results.length} shown`
      : `${data.n_lines} lines from ${data.n_studies} studies - `
        + `${data.n_candidates} candidate lines re-ranked - ${ms}ms`;
  } catch (err) {
    if (err.name === 'AbortError') return;
    console.error(err);
    status.textContent = err.message || 'request failed';
  } finally {
    grid.classList.remove('loading');
  }
}

// ── Render the result grid ──────────────────────────────────────────────────
function renderResults(results) {
  // Keep keys for expanded siblings too — renderSiblings owns their lifecycle.
  const newKeys = new Set(results.map(r => r.line_key));
  for (const r of results) for (const s of siblingsOf(r)) newKeys.add(s.line_key);
  for (const key of resultPlaybacks.keys()) {
    if (!newKeys.has(key)) {
      resultPlaybacks.get(key)?.destroy();
      resultPlaybacks.delete(key);
    }
  }

  if (!results.length) {
    grid.innerHTML = `<div class="empty">No similar lines found at these weights.</div>`;
    renderFocusView();   // focusedResultId is already cleared upstream; hide the view
    return;
  }

  grid.innerHTML = '';
  const showScores = MODE === 'testing';
  results.forEach((r) => {
    const card = document.createElement('article');
    card.className = 'result-card selectable';
    card.dataset.lineKey = r.line_key;
    card.dataset.studyId = r.study_id;

    // Both pages are selectable, focusable, markable and bundle-exportable.
    // The testing page additionally shows the combined score, per-metric
    // similarity bars and reason/theme chips; the default page stays blinded.
    const scoreHtml   = showScores
      ? `<div class="score">${scoreText(r)}</div>` : '';
    const metricsHtml = showScores ? metricBlockHtml(r) : '';

    card.innerHTML = `
      <div class="board board-sm" data-board></div>
      <div class="player-host" data-player></div>
      <div class="card-actions">
        <div class="mark-group" data-mark-group>
          <button class="mark mark-similar"   data-mark="similar"   data-key="${escapeHtml(r.line_key)}">similar</button>
          <button class="mark mark-different" data-mark="different" data-key="${escapeHtml(r.line_key)}">different</button>
        </div>
      </div>
      <div class="header">
        <div class="study-id">
          ${escapeHtml(displayStudyId(r.study_id))}
          <span class="line-tag${r.candidate_line_role === 'try_refuted' ? ' refuted' : ''}"
                title="${escapeHtml(r.candidate_line_role)}">${escapeHtml(lineLabel(r))}</span>
          ${r.lines_from_this_study > 1
             ? `<span class="line-tag sibling" title="best of ${r.lines_from_this_study} matching lines of this study">
                  best of ${r.lines_from_this_study}
                </span>` : ''}
        </div>
        <div class="event">${escapeHtml(r.event || '(no event)')}</div>
        ${scoreHtml}
      </div>
      ${metricsHtml}
      ${siblingToggleHtml(r)}
      <div class="siblings" data-siblings hidden></div>
    `;
    grid.appendChild(card);

    // Other lines of the same study stay one click away rather than taking
    // their own slots in the grid.
    const toggle = card.querySelector('[data-sib-toggle]');
    if (toggle) {
      toggle.addEventListener('click', (e) => {
        e.stopPropagation();
        if (expandedStudies.has(r.study_id)) expandedStudies.delete(r.study_id);
        else expandedStudies.add(r.study_id);
        renderSiblings(card, r, showScores);
      });
      renderSiblings(card, r, showScores);
    }

    // Clicking a card (outside its own controls) enlarges and focuses it, so
    // the arrow keys play its line — just like the query board.
    card.addEventListener('click', (e) => {
      if (e.target.closest('button, input, select, .player, .scrubber, .line-toggle, .mark-group')) return;
      toggleFocus(r.line_key);
    });

    // Wire the similar/different mark buttons.
    card.querySelectorAll('.mark').forEach(btn => {
      btn.addEventListener('click', () => toggleMark(btn.dataset.key, btn.dataset.mark));
    });
    paintCardMark(card, marks.get(r.line_key) || null);

    // Build the lines to play (shared with the enlarged focus view).
    const lines = resultLines(r, showScores);

    const pb = new BoardPlayback({
      boardHost:    card.querySelector('[data-board]'),
      controlsHost: card.querySelector('[data-player]'),
      fenStart:     lines[0].fenStart,
      lines,
      cgOptions:    { coordinates: false },
    });
    resultPlaybacks.set(r.line_key, pb);
  });

  paintFocus();
  renderFocusView();
}

// Sibling lines = every other scored line of this study, best first.
function siblingsOf(r) {
  return (poolByStudy.get(r.study_id) || []).filter(p => p.line_key !== r.line_key);
}

function siblingToggleHtml(r) {
  const n = siblingsOf(r).length;
  if (!n) return '';
  return `<button class="sib-toggle ghost" data-sib-toggle>
            ${n} other line${n === 1 ? '' : 's'} of this study
          </button>`;
}

// Render this study's other lines inside the card. They are full results —
// individually markable, with their own board — they simply do not compete for
// a slot in the grid. The learning example is still the line.
function renderSiblings(card, r, showScores) {
  const host = card.querySelector('[data-siblings]');
  const open = expandedStudies.has(r.study_id);
  const toggle = card.querySelector('[data-sib-toggle]');
  const sibs = siblingsOf(r);

  if (toggle) {
    toggle.textContent = open
      ? `hide ${sibs.length} other line${sibs.length === 1 ? '' : 's'}`
      : `${sibs.length} other line${sibs.length === 1 ? '' : 's'} of this study`;
    toggle.classList.toggle('open', open);
  }

  // Tear down any boards from a previous expansion before rebuilding.
  for (const s of sibs) {
    resultPlaybacks.get(s.line_key)?.destroy();
    resultPlaybacks.delete(s.line_key);
  }
  host.innerHTML = '';
  host.hidden = !open;
  if (!open) return;

  for (const s of sibs) {
    const el = document.createElement('div');
    el.className = 'sibling-card selectable';
    el.dataset.lineKey = s.line_key;
    el.innerHTML = `
      <div class="board board-sm" data-board></div>
      <div class="player-host" data-player></div>
      <div class="card-actions">
        <div class="mark-group" data-mark-group>
          <button class="mark mark-similar"   data-mark="similar"   data-key="${escapeHtml(s.line_key)}">similar</button>
          <button class="mark mark-different" data-mark="different" data-key="${escapeHtml(s.line_key)}">different</button>
        </div>
      </div>
      <div class="header">
        <span class="line-tag${s.candidate_line_role === 'try_refuted' ? ' refuted' : ''}"
              title="${escapeHtml(s.candidate_line_role)}">${escapeHtml(lineLabel(s))}</span>
        ${showScores ? `<span class="score">${s.combined_pct.toFixed(1)}%</span>` : ''}
        ${s.displayed ? '' : '<span class="line-tag sibling">pool only</span>'}
      </div>`;
    host.appendChild(el);

    el.querySelectorAll('.mark').forEach(btn =>
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        toggleMark(btn.dataset.key, btn.dataset.mark);
      }));
    paintCardMark(el, marks.get(s.line_key) || null);

    const lines = resultLines(s, showScores);
    resultPlaybacks.set(s.line_key, new BoardPlayback({
      boardHost:    el.querySelector('[data-board]'),
      controlsHost: el.querySelector('[data-player]'),
      fenStart:     lines[0].fenStart,
      lines,
      cgOptions:    { coordinates: false },
    }));
  }
}

// Resolve a result into the BoardPlayback `lines` array.
//
// A hit IS a line now, so there is exactly one line to show: the one that
// scored, starting from its own fen_start. That is the whole point of the
// change — previously the card could display VAR1 while the metrics beside it
// had been computed on the main line.
function resultLines(r, showScores) {
  const fenStart = r.fen_start || '8/8/8/8/8/8/8/8 w - - 0 1';
  const uci = Array.isArray(r.line_uci) ? r.line_uci : [];
  const name = r.candidate_line === 'main' ? 'main' : r.candidate_line.toUpperCase();
  const label = showScores ? `${name} - ${r.combined_pct.toFixed(0)}%` : name;
  return [{ label, uci, fenStart }];
}

function pct(x) { return Math.round(100 * (Number(x) || 0)); }

// Short label for the line a result is about: MAIN, VAR1, VAR2 ...
function lineLabel(r) {
  return r.candidate_line === 'main' ? 'MAIN' : r.candidate_line.toUpperCase();
}

// ── Testing-page analytics (combined score + metric bars + reason/theme chips) ──
// Default is blinded, so these are only rendered on the testing page.
// G1: a measure whose two sets were both empty is inactive for this pair and
// arrives as null. Drawing it as 0% would claim it was measured and disagreed,
// when in fact it had nothing to compare — so it renders as an empty bar
// labelled n/a instead.
function metricBar(label, pctv) {
  if (pctv == null) {
    return `
    <div class="metric-bar inactive" title="not applicable to this pair - excluded from the blend">
      <span class="k">${label}</span>
      <span class="bar"></span>
      <span class="v">n/a</span>
    </div>`;
  }
  const v = Math.max(0, Math.min(100, pctv));
  return `
    <div class="metric-bar">
      <span class="k">${label}</span>
      <span class="bar"><span class="fill" style="width:${v}%"></span></span>
      <span class="v">${v.toFixed(0)}%</span>
    </div>`;
}

function renderChip(c) {
  const cls = `chip ${c.kind || ''}`;
  if (c.kind === 'metric') {
    return `<span class="${cls}" title="${escapeHtml(c.feature)} - contribution ${c.contribution}">
              ${escapeHtml(c.label)} <em>${c.value_pct?.toFixed(0) ?? '—'}%</em>
            </span>`;
  }
  // `detail` is the longer text a chip stands for, e.g. an ABML rule in full.
  return `<span class="${cls}" title="${escapeHtml(c.detail || c.feature)}">
            ${escapeHtml(c.label)}
          </span>`;
}

// The score line of a testing-page card: the blend, and the ABML score when
// the model ranked the pool.
function scoreText(r) {
  return `combined ${r.combined_pct.toFixed(1)}%`
    + (r.abml_score == null ? '' : ` · ABML ${r.abml_score.toFixed(2)}`);
}

// The per-metric bars + reason/theme chips, shared by the result card and the
// enlarged focus view.
function metricBlockHtml(r) {
  return `
    <div class="metric-bars">
      ${metricBar('bm25',     r.bm25_pct)}
      ${metricBar('tactic_J', r.tactic_jaccard)}
      ${metricBar('move_sim', r.move_edit_sim)}
      ${metricBar('gen_J',    r.general_jaccard)}
      ${r.aesthetic_sim == null ? '' : metricBar('aesth', r.aesthetic_sim)}
    </div>
    <div class="line-note">
      best line: <b>${escapeHtml(r.candidate_line)}</b>
      (${escapeHtml(r.candidate_line_role)})
      ${r.lines_from_this_study > 1
          ? `— ${r.lines_from_this_study} lines of this study matched${r.study_best ? ' (this is its best)' : ''}`
          : ''}
    </div>
    <div class="reasons">${(r.reasons || []).map(renderChip).join('')}</div>`;
}


// ── Default-page focus (enlarge a result above the grid, drive with arrows) ──
function toggleFocus(lineKey) {
  focusedResultId = (focusedResultId === lineKey) ? null : lineKey;
  renderFocusView();
  paintFocus();
}

// Render the enlarged, pinned view of the focused result above the grid. The
// grid below keeps every card in its place (order preserved); this is a
// separate, larger board so the focused study can be examined on its own.
function renderFocusView() {
  if (focusPlayback) { focusPlayback.destroy(); focusPlayback = null; }

  if (!focusedResultId) {
    focusView.innerHTML = '';
    focusView.hidden = true;
    return;
  }

  const r = lastDisplayResults.find(x => x.line_key === focusedResultId);
  if (!r) throw new Error(`focused line ${focusedResultId} not in current results`);

  const showScores = MODE === 'testing';
  const analyticsHtml = showScores
    ? `<div class="focus-metrics">
         <div class="score">${scoreText(r)}</div>
         ${metricBlockHtml(r)}
       </div>`
    : '';

  focusView.hidden = false;
  focusView.innerHTML = `
    <div class="board focus-board" data-focus-board></div>
    <div class="focus-side">
      <div class="focus-head">
        <div>
          <div class="focus-title">${escapeHtml(r.event || '(no event)')}</div>
          <div class="focus-id">
            ${escapeHtml(displayStudyId(r.study_id))}
            <span class="line-tag${r.candidate_line_role === 'try_refuted' ? ' refuted' : ''}">
              ${escapeHtml(lineLabel(r))} — ${escapeHtml(r.candidate_line_role)}
            </span>
          </div>
        </div>
        <button class="focus-close" data-focus-close>close ✕</button>
      </div>
      <div class="player-host" data-focus-player></div>
      <div class="card-actions">
        <div class="mark-group" data-mark-group>
          <button class="mark mark-similar"   data-mark="similar"   data-key="${escapeHtml(r.line_key)}">similar</button>
          <button class="mark mark-different" data-mark="different" data-key="${escapeHtml(r.line_key)}">different</button>
        </div>
      </div>
      ${analyticsHtml}
    </div>
  `;
  focusView.querySelector('[data-focus-close]')
    .addEventListener('click', () => toggleFocus(focusedResultId));
  focusView.querySelectorAll('.mark').forEach(btn => {
      btn.addEventListener('click', () => toggleMark(btn.dataset.key, btn.dataset.mark));
    });
    paintCardMark(focusView, marks.get(r.line_key) || null);
  const lines = resultLines(r, showScores);
  focusPlayback = new BoardPlayback({
    boardHost:    focusView.querySelector('[data-focus-board]'),
    controlsHost: focusView.querySelector('[data-focus-player]'),
    fenStart:     lines[0].fenStart,
    lines,
    cgOptions:    { coordinates: true },
  });

  focusView.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

function paintFocus() {
  grid.querySelectorAll('.result-card').forEach(card => {
    card.classList.toggle('focused', card.dataset.lineKey === focusedResultId);
  });
}

// ── Seeded shuffle (reproducible result order on the default page) ───────────
// Seed is fixed per query+variant so the same study always lays out the same
// way, and the seed is recorded in the export so the order can be recreated.
// Index the full candidate pool so sibling lines can be shown and marked
// without another request.
function indexPool(pool) {
  poolByKey = new Map(pool.map(p => [p.line_key, p]));
  poolByStudy = new Map();
  for (const p of pool) {
    if (!poolByStudy.has(p.candidate_id)) poolByStudy.set(p.candidate_id, []);
    poolByStudy.get(p.candidate_id).push(p);
  }
  for (const arr of poolByStudy.values()) arr.sort((a, b) => b.combined_pct - a.combined_pct);
  expandedStudies.clear();
}

// A row for any line_key, whether it is on screen or only in the pool.
function rowForKey(key) {
  return lastDisplayResults.find(r => r.line_key === key) || poolByKey.get(key) || null;
}

function seedFromQuery(queryId, lineId) {
  const str = `${queryId}:${lineId}`;
  let h = 2166136261 >>> 0;          // FNV-1a
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function seededShuffle(arr, seed) {
  const rng = mulberry32(seed);
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

// ════════════════════════════════════════════════════════════════════════════
// Expert marking + PGN export
// ────────────────────────────────────────────────────────────────────────────
// The expert marks results as `similar` or `different` relative to the current
// query study, then exports a single .pgn file. The query and each marked study
// each become one game containing the whole study — the main line with every
// variation nested in parentheses — so they open as multi-variation games in
// any chess GUI. Mentor's requested fields — problem, solution, query position,
// similar, different, relevant parameters — are carried in PGN headers /
// comments.
// ════════════════════════════════════════════════════════════════════════════

function clearMarks() {
  marks.clear();
  updateExportBar();
}

function toggleMark(lineKey, label) {
  if (marks.get(lineKey) === label) marks.delete(lineKey);   // same label → unset
  else marks.set(lineKey, label);                            // set / switch
  const current = marks.get(lineKey) || null;

  // Repaint this LINE's grid card. Two lines of the same study are separate
  // results, so the selector keys on line_key — matching on study_id would
  // repaint whichever of its lines happened to come first.
  const card = grid.querySelector(`.result-card[data-line-key="${cssEscape(lineKey)}"]`)
             || grid.querySelector(`.sibling-card[data-line-key="${cssEscape(lineKey)}"]`);
  if (card) paintCardMark(card, current);

  // ...and the focus view when it is showing the same study. The mark buttons
  // are rendered in both places, so marking from the enlarged view has to
  // colour the enlarged view too — otherwise the border only updates after the
  // focus is closed and reopened.
  if (focusedResultId === lineKey) paintCardMark(focusView, current);

  updateExportBar();
}

function paintCardMark(card, label) {
  card.classList.toggle('marked-similar',   label === 'similar');
  card.classList.toggle('marked-different', label === 'different');
  card.querySelectorAll('.mark').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.mark === label);
  });
}

function updateExportBar() {
  const bar = document.getElementById('export-bar');
  if (!bar) return;
  let nSim = 0, nDiff = 0;
  for (const v of marks.values()) { if (v === 'similar') nSim++; else if (v === 'different') nDiff++; }
  const countEl = bar.querySelector('[data-mark-count]');

  // "selected" = marked (similar or different); "shown" = everything listed.
  if (countEl) countEl.textContent = `${nSim + nDiff} selected`;
  const sel   = bar.querySelector('#export-selected');
  const shown = bar.querySelector('#export-shown');
  if (sel)   sel.disabled   = (nSim + nDiff) === 0;
  if (shown) shown.disabled = !(lastDisplayResults && lastDisplayResults.length);
}

// Build the export controls (bundle export — same on both pages).
function buildExportBar() {
  const bar = document.getElementById('export-bar');
  if (!bar) return;
  bar.innerHTML = `
    <span class="micro muted">Export bundle — PGN + encodings.json + preferences.json:</span>
    <span class="micro" data-mark-count>0 selected</span>
    <button id="export-shown"    class="ghost">Export all shown</button>
    <button id="export-selected" class="ghost" disabled>Export selected</button>`;
  bar.querySelector('#export-shown').addEventListener('click', () => exportBundle('all_shown'));
  bar.querySelector('#export-selected').addEventListener('click', () => exportBundle('selected'));
  updateExportBar();
}

// ── UCI → SAN, replaying from a starting FEN (mirrors BoardPlayback._computeFens) ──
function uciLineToSan(fenStart, uciMoves) {
  const san = [];
  const chess = new Chess(fenStart || '8/8/8/8/8/8/8/8 w - - 0 1');
  for (const u of (uciMoves || [])) {
    const mv = u.length > 4
      ? { from: u.slice(0, 2), to: u.slice(2, 4), promotion: u.slice(4) }
      : { from: u.slice(0, 2), to: u.slice(2, 4) };
    let res = null;
    try { res = chess.move(mv, { strict: false }); } catch { res = null; }
    if (!res) break;             // illegal/truncated — stop, like the board playback does
    san.push(res.san);
  }
  return san;
}

// Normalize a full study document (from /api/encodings) into the pieces the
// PGN builder needs: the root FEN, the main line's UCI, and every variation
// with the branch metadata that locates it in the tree.
function normalizeStudy(doc) {
  if (!doc || !doc.metadata) throw new Error('study doc is missing metadata');
  const fenStart = doc.metadata.fen_start || '8/8/8/8/8/8/8/8 w - - 0 1';
  // lines[0] is the main line; lines[1:] are the variations.
  const lines = doc.lines || [];
  if (!lines.length) throw new Error(`study ${doc.metadata.study_id} has no lines`);
  const mainUci = Array.isArray(lines[0].uci_moves) ? lines[0].uci_moves : [];
  const variations = lines.slice(1).map(v => ({
    variantId: v.variant_id,
    parentId:  v.parent_id,          // 0 = branches off the main line
    branchPly: v.branch_ply,
    fenStart:  v.fen_start || fenStart,
    uci:       Array.isArray(v.uci_moves) ? v.uci_moves : [],
  }));
  return { fenStart, mainUci, variations };
}

// Build PGN movetext for a whole study: the main line with every variation
// nested in parentheses at its branch point. The tree is reconstructed from
// each variation's parent_id (0 = main line, else a variant_id) and branch_ply.
// A variation replaces its parent's move at `parentMoveIndex`; because the data
// pipeline starts a nested variation's ply count *after* its own first move,
// nested branches are offset by one relative to main-line branches.
function studyMovetext(study) {
  const makeNode = (fenStart, uci) => ({
    fenStart,
    san:      uciLineToSan(fenStart, uci),
    children: new Map(),               // parentMoveIndex -> [childNode, ...]
  });

  const main = makeNode(study.fenStart, study.mainUci);
  const byId = new Map([[0, main]]);   // main line is id 0

  // variant_ids are monotonic and a parent is always created before its
  // children, so attaching in id order guarantees the parent node exists.
  const vars = study.variations.slice().sort((a, b) => a.variantId - b.variantId);
  for (const v of vars) {
    const parent = byId.get(v.parentId);
    if (!parent) throw new Error(`variation ${v.variantId} references missing parent ${v.parentId}`);

    const node = makeNode(v.fenStart, v.uci);
    byId.set(v.variantId, node);

    const idx = v.parentId === 0 ? v.branchPly : v.branchPly + 1;
    if (idx < 0 || idx >= parent.san.length) {
      throw new Error(`variation ${v.variantId} branch index ${idx} out of range `
                    + `for parent ${v.parentId} (${parent.san.length} plies)`);
    }
    if (!parent.children.has(idx)) parent.children.set(idx, []);
    parent.children.get(idx).push(node);
  }

  return emitLineMovetext(main);
}

// Emit one line (and its nested variations) as PGN movetext, numbering from the
// line's own starting FEN. A variation is written in parentheses immediately
// after the parent move it replaces.
function emitLineMovetext(node) {
  const fields = (node.fenStart || '').split(/\s+/);
  let whiteToMove = fields[1] !== 'b';
  let moveNo = parseInt(fields[5], 10);
  if (!Number.isFinite(moveNo)) moveNo = 1;

  const out = [];
  let forceNumber = true;              // also re-number after each variation
  for (let i = 0; i < node.san.length; i++) {
    if (whiteToMove)      out.push(`${moveNo}.`);
    else if (forceNumber) out.push(`${moveNo}...`);
    out.push(node.san[i]);
    forceNumber = false;

    const kids = node.children.get(i);
    if (kids) {
      for (const kid of kids) out.push(`(${emitLineMovetext(kid)})`);
      forceNumber = true;
    }

    if (!whiteToMove) moveNo++;
    whiteToMove = !whiteToMove;
  }
  return out.join(' ');
}

function pgnHeader(k, v) {
  const val = String(v == null ? '' : v).replace(/\\/g, '\\\\').replace(/"/g, '\\"');
  return `[${k} "${val}"]`;
}

// Build one PGN game block for a whole study.
//   role:    'query' | 'similar' | 'different' | 'candidate'
//   study:   { fenStart, mainUci, variations } from normalizeStudy()
//   metrics: optional per-result score object (omitted for the query game)
//   params:  the relevant retrieval parameters (weights + field boosts)
// The movetext is the full study: main line with every variation nested in
// parentheses, so it opens as a single multi-variation game in any chess GUI.
// G1: an inactive measure prints as n/a, never as a number.
function mpct(v) { return v == null ? 'n/a' : `${v}%`; }

function buildPgnGame({ role, label, studyId, queryLine, meta, study, metrics, params, queryId }) {
  const fen      = study.fenStart;
  const movetext = studyMovetext(study);
  const result   = (meta && meta.result) || '*';

  const headers = [
    pgnHeader('Event',  (meta && meta.event) || '?'),
    pgnHeader('Site',   '?'),
    pgnHeader('Date',   '????.??.??'),
    pgnHeader('Round',  '?'),
    pgnHeader('White',  (meta && meta.white) || '?'),
    pgnHeader('Black',  (meta && meta.black) || '?'),
    pgnHeader('Result', result),
    pgnHeader('SetUp',  '1'),
    pgnHeader('FEN',    fen),
    // --- mentor's fields, as custom headers ---
    pgnHeader('StudyId', studyId),
    pgnHeader('DisplayId',     displayStudyId(studyId)),
    pgnHeader('Role',        role),           // query / candidate
    pgnHeader('Label',        label),           // similar / different
  ];
  if (role === 'query') {
    headers.push(pgnHeader('QueryLine', queryLine));
  } else {
    headers.push(pgnHeader('QueryId', queryId), pgnHeader('QueryLine', queryLine));
  }
  if (metrics) {
    headers.push(
      pgnHeader('Rank',            metrics.rank),
      pgnHeader('DisplayPosition', metrics.display_position),
      // Which line of this study actually scored, and whether it happens.
      pgnHeader('CandidateLine',     metrics.candidate_line),
      pgnHeader('CandidateLineRole', metrics.candidate_line_role),
      pgnHeader('LinesFromThisStudy', metrics.lines_from_this_study),
      pgnHeader('StudyBest',          metrics.study_best),
      pgnHeader('Combined',       `${metrics.combined_pct}%`),
      // Only when the ABML model ranked the pool; absent otherwise.
      ...(metrics.abml_score == null ? [] : [pgnHeader('AbmlScore', metrics.abml_score)]),
      // n/a = the measure was inactive for this pair (G1), not a zero score.
      pgnHeader('Bm25',           mpct(metrics.bm25_pct)),
      pgnHeader('TacticJaccard',  mpct(metrics.tactic_jaccard)),
      pgnHeader('MoveEditSim',    mpct(metrics.move_edit_sim)),
      pgnHeader('GeneralJaccard', mpct(metrics.general_jaccard)),
    );
    // Only when the aesthetic measure was switched on for this run. An export
    // with no such header is an export in which it did not run — distinct from
    // `n/a`, which means it ran and had nothing to compare.
    if (metrics.aesthetic_parts != null) {
      headers.push(
        pgnHeader('AestheticSim', mpct(metrics.aesthetic_sim)),
        // Which of the three terms spoke for this pair. A bare percentage hides
        // whether it was one term or three, and the terms differ per pair.
        pgnHeader('AestheticTerms',
          Object.entries(metrics.aesthetic_parts)
                .map(([k, v]) => `${k}=${v}%`).join(' ') || 'none'),
      );
    }
  }
  if (params) {
    const w = params.weights, b = params.boosts;
    headers.push(
      pgnHeader('ParamWeights',
        `bm25=${w.bm25_pct} tactic=${w.tactic_jaccard} move=${w.move_edit_sim} ` +
        `general=${w.general_jaccard}` +
        (w.aesthetic_sim == null ? '' : ` aesthetic=${w.aesthetic_sim}`)),
      pgnHeader('ParamBoosts', `static=${b.static} line=${b.line}`),
      pgnHeader('ParamRankBy', params.rank_by),
    );
  }

  const body = (movetext ? movetext + ' ' : '') + result;
  return headers.join('\n') + '\n\n' + body + '\n';
}

// Default page: export a bundle of three files — the PGN (the whole query
// study first, then each chosen result as its own whole study, in shown order),
// an encodings.json with every study's full feature representation, and a
// preferences.json recording the sliders, timestamp, per-study role, shuffle
// seed, and each board's position-as-shown.
//   kind: 'all_shown'  → every currently shown result
//         'selected'   → only the marked (similar/different) results
async function exportBundle(kind) {
  if (!currentStudyData) throw new Error('no query study loaded');
  if (!lastResponse) throw new Error('no similarity results to export');

  lastResults.forEach((r, i) => { r.rank = i + 1; });
  lastDisplayResults.forEach((r, i) => { r.display_position = i + 1; });
  // A mark can sit on a sibling line that was never in the grid, so resolve
  // marks through the pool rather than through the displayed rows alone.
  const chosen = (kind === 'selected')
    ? [...marks.keys()].map(rowForKey).filter(Boolean)
    : lastDisplayResults.slice();
  if (kind === 'selected' && !chosen.length) return;   // button is disabled anyway

  const params = {
    weights: lastResponse.weights_used,            // server-normalized weights actually used
    boosts:  lastResponse.field_boosts,
    rank_by: lastResponse.rank_by,                 // what ordered the pool: blend or ABML model
  };
  const queryId = currentStudyData.study_id;

  // Full study documents (main line + every variation) for the query and each
  // chosen result. This single fetch is the source for both the PGN movetext
  // and the encodings.json file below.
  // Two chosen lines can belong to the same study; fetch each study once.
  const ids = [...new Set([queryId, ...chosen.map(r => r.study_id)])].join(',');
  const er  = await fetch(`/api/encodings?ids=${encodeURIComponent(ids)}`);
  if (!er.ok) throw new Error(`GET /api/encodings -> ${er.status}`);
  const encodings = await er.json();
  const docFor = (sid) => {
    const d = encodings.encodings && encodings.encodings[sid];
    if (!d) throw new Error(`encodings response is missing study ${sid}`);
    return d;
  };

  // 1. PGN — the whole query study first (one game, variations nested), then
  //    each chosen result as its own whole study (variations nested too).
  const queryDoc = docFor(queryId);
  const queryLine = lastResponse.query_line;
  const games = [buildPgnGame({
    role:      'query',
    studyId:   queryId,
    queryLine,
    meta:      queryDoc.metadata,
    study:     normalizeStudy(queryDoc),
    params,
  })];
  for (const r of chosen) {
    const doc = docFor(r.study_id);
    games.push(buildPgnGame({
      role:      'candidate',
      label:     marks.get(r.line_key) || 'candidate',  // similar | different | candidate
      studyId:   r.study_id,
      queryLine,
      meta:      doc.metadata,
      study:     normalizeStudy(doc),
      metrics:   r,
      params,
      queryId,
    }));
  }
  const pgn = games.join('\n');

  // 2. preferences.json — sliders, timestamp, roles, seed, positions-as-shown.
  const prefs = {
    exported_at:      new Date().toISOString(),
    mode:             MODE,
    export_kind:      kind,
    seed:             lastSeed,
    query_id:         queryId,
    display_query_id: displayStudyId(queryId),
    // Marks are (query study, query line) -> (candidate study, candidate line).
    query_line:       lastResponse.query_line,
    query_line_role:  lastResponse.query_line_role,
    weights:          params.weights,
    // What ordered the pool, and so what was shown: "combined" or "abml".
    rank_by:          params.rank_by,

    // ── The whole candidate pool, not only what was displayed ──────────────
    // Re-ranking decides which of the pool reaches the grid, so every mark is
    // an argmax sample of these weights. Change the weights and a different
    // set is shown, at which point old numbers are no longer comparable to new
    // ones. Recording the pool keeps what was available, what was shown and
    // why on record, so recall is measurable separately from ranking and runs
    // stay comparable retrospectively. Costs a few kB per export.
    pool_size:        lastResponse.candidate_pool,
    n_scored:         lastResponse.n_scored,
    n_displayed:      lastResponse.n_displayed,
    pool: (lastResponse.pool || []).map(p => ({
      ...p,
      // null = the measure was inactive for this pair (G1), not a zero score.
      label: marks.get(p.line_key) || null,
    })),

    field_boosts:     params.boosts,
    studies: [
      {
        study_id:          queryId,
        display_id:        displayStudyId(queryId),
        line_id:           lastResponse.query_line,
        role:              'query',
        label:             null,
        position_as_shown: queryPlayback ? queryPlayback.state() : null,
      },
      ...chosen.map(r => ({
        // The four fields that identify a mark: which line of which study was
        // judged against which line of the query.
        query_id:          queryId,
        query_line:        lastResponse.query_line,
        candidate_id:      r.study_id,
        candidate_line:    r.candidate_line,
        candidate_line_role: r.candidate_line_role,

        study_id:          r.study_id,       // kept: same as candidate_id
        display_id:        displayStudyId(r.study_id),
        display_position:  r.display_position,
        ...(MODE === "testing" && { rank: r.rank }),
        role:              'candidate',
        label:             marks.get(r.line_key) || null,
        study_best:        r.study_best,
        lines_from_this_study: r.lines_from_this_study,
        metrics: {
          bm25_score:      r.bm25_score,
          bm25_pct:        r.bm25_pct,
          // null = the measure was inactive for this pair (G1). Kept as null
          // rather than 0 so a reader cannot mistake "not measured" for
          // "measured and disagreed".
          tactic_jaccard:  r.tactic_jaccard,
          move_edit_sim:   r.move_edit_sim,
          general_jaccard: r.general_jaccard,
          // Present only when the aesthetic measure was switched on. The terms
          // it was averaged over differ per pair: geometry is absent where no
          // long-range piece moves, underpromotion where neither line has one.
          ...(r.aesthetic_parts != null && {
            aesthetic_sim:   r.aesthetic_sim,
            aesthetic_parts: r.aesthetic_parts,
          }),
          combined_pct:    r.combined_pct,
          // null unless the ABML model ranked the pool.
          abml_score:      r.abml_score,
          active_measures: r.active_measures,
          weights_effective: r.weights_effective,
        },
        spec:              r.spec,
        position_as_shown: resultPlaybacks.get(r.line_key)?.state() || null,
      })),
    ],
  };

  // 3. encodings.json — full feature representation for query + chosen studies.
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const base  = `${displayStudyId(queryId)}_${kind}_${stamp}`;
  downloadText(`${base}_pgn`, pgn);
  downloadText(`${base}_encodings.json`,    JSON.stringify(encodings, null, 2), 'application/json');
  downloadText(`${base}_preferences.json`,  JSON.stringify(prefs,     null, 2), 'application/json');
}

function downloadText(filename, text, mime = 'application/x-chess-pgn') {
  const blob = new Blob([text], { type: mime });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// CSS.escape isn't universal in older engines; fall back to a minimal escaper
// good enough for our `study_<n>` ids.
function cssEscape(s) {
  if (window.CSS && typeof window.CSS.escape === 'function') return window.CSS.escape(s);
  return String(s).replace(/["\\\]]/g, '\\$&');
}