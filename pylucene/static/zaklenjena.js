// Locked test set, block 1 — the blind labelling page (zaklenjena.py).
//
// Shows one query at a time, in the reserve's order: its main line and its 12
// frozen candidates in random order, with no scores, measures or ranks. Each
// click is sent to the server, which stores it with its time; the first label
// of a candidate is the one that counts and is never overwritten.
// ----------------------------------------------------------------------------
import { BoardPlayback, escapeHtml } from './board.js';

const grid     = document.getElementById('grid');
const status   = document.getElementById('status');
const progress = document.getElementById('progress');
const version  = document.getElementById('version');
const nextBtn  = document.getElementById('next');
const queryMeta = document.getElementById('query-meta');
const title    = document.getElementById('title');

const N_CANDIDATES = 12;
const N_STOP = 15;               // the stopping rule: 15 complete queries with both labels
let current = null;              // the query on screen
let playbacks = [];
let queryPlayback = null;

async function api(path, opts) {
  const res = await fetch(path, opts);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `${res.status} ${res.statusText}`);
  return body;
}

async function loadState() {
  const st = await api('/api/zaklenjena');
  version.textContent = `različica ${st.razlicica}`;
  const done = st.poizvedbe.filter(p => p.oznacenih === N_CANDIDATES).length;
  progress.textContent = `označenih poizvedb ${done} / ${st.poizvedbe.length} · `
    + `z obema razredoma ${st.z_obema_razredoma} / ${N_STOP}`;
  return st;
}

function firstOpen(st) {
  return st.poizvedbe.find(p => p.oznacenih < N_CANDIDATES) || null;
}

async function show(n) {
  const data = await api(`/api/zaklenjena/poizvedba/${n}`);
  current = data;
  title.textContent = `Kandidati poizvedbe ${data.poizvedba}`;
  queryMeta.innerHTML = `#${data.vrstni_red} v rezervi · študija ${data.poizvedba}`
    + `<br>${escapeHtml(data.dogodek)}`;

  queryPlayback?.destroy();
  queryPlayback = new BoardPlayback({
    boardHost: document.getElementById('query-board'),
    controlsHost: document.getElementById('query-player'),
    fenStart: data.fen_start,
    lines: [{ label: 'glavna linija', uci: data.uci }],
  });

  playbacks.forEach(p => p.destroy());
  playbacks = [];
  grid.innerHTML = '';
  for (const k of data.kandidati) {
    const card = document.createElement('div');
    card.className = 'result-card';
    card.innerHTML = `
      <div class="board board-md" data-board></div>
      <div class="player-host" data-player></div>
      <div class="who">študija ${k.kandidat} · ${escapeHtml(k.linija)}<br>${escapeHtml(k.dogodek)}</div>
      <div class="label-row">
        <button class="zak-btn" data-label="podobno">podobno</button>
        <button class="zak-btn" data-label="različno">različno</button>
      </div>
      <div class="note" data-note></div>`;
    grid.appendChild(card);
    playbacks.push(new BoardPlayback({
      boardHost: card.querySelector('[data-board]'),
      controlsHost: card.querySelector('[data-player]'),
      fenStart: k.fen_start,
      lines: [{ label: k.linija, uci: k.uci }],
      cgOptions: { coordinates: false },
    }));
    paint(card, k.oznaka);
    card.querySelectorAll('[data-label]').forEach(btn =>
      btn.addEventListener('click', () => label(card, k, btn.dataset.label)));
  }
  await refreshProgress();
}

function paint(card, first) {
  card.classList.toggle('oznaka-podobno', first === 'podobno');
  card.classList.toggle('oznaka-različno', first === 'različno');
  card.querySelectorAll('[data-label]').forEach(b =>
    b.classList.toggle('active', b.dataset.label === first));
}

async function label(card, k, value) {
  try {
    const res = await api('/api/zaklenjena/oznaka', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ poizvedba: current.poizvedba, kandidat: k.kandidat,
                             linija: k.linija, oznaka: value }),
    });
    k.oznaka = res.oznaka;
    paint(card, res.oznaka);
    card.querySelector('[data-note]').textContent = res.oznaka === value ? ''
      : `zabeleženo; velja prva oznaka (${res.oznaka}, ${res.cas})`;
    await refreshProgress();
  } catch (err) {
    status.textContent = err.message;
  }
}

async function refreshProgress() {
  const st = await loadState();
  const done = current.kandidati.filter(k => k.oznaka).length;
  status.textContent = `označenih ${done} / ${N_CANDIDATES}`;
  const open = firstOpen(st);
  nextBtn.disabled = !(done === N_CANDIDATES && open && open.poizvedba !== current.poizvedba);
}

nextBtn.addEventListener('click', async () => {
  const open = firstOpen(await loadState());
  if (open) await show(open.poizvedba);
});

(async () => {
  try {
    const open = firstOpen(await loadState());
    if (open) await show(open.poizvedba);
    else status.textContent = 'vse poizvedbe bloka 1 so označene';
  } catch (err) {
    status.textContent = err.message;
  }
})();
