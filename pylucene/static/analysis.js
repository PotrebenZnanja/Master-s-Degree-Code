// Study Analysis — table with per-column filters, click-to-sort, and paging.
// Data comes from GET /api/analysis once; all filtering, sorting and paging is
// client-side. Only one page of rows is ever rendered to the DOM, so the page
// stays light and responsive even with ~100k studies in memory.
// ----------------------------------------------------------------------------

const PAGE_SIZES = [50, 100, 250, 500];

const els = {
  count:         document.getElementById('count'),
  reset:         document.getElementById('reset-filters'),
  body:          document.getElementById('table-body'),
  themeFilter:   document.getElementById('theme-filter'),
  idMin:         document.getElementById('id-min'),
  idMax:         document.getElementById('id-max'),
  movesMin:      document.getElementById('moves-min'),
  movesMax:      document.getElementById('moves-max'),
  materialMin:   document.getElementById('material-min'),
  materialMax:   document.getElementById('material-max'),
  variationsMin: document.getElementById('variations-min'),
  variationsMax: document.getElementById('variations-max'),
  pageSize:      document.getElementById('page-size'),
  prev:          document.getElementById('prev'),
  next:          document.getElementById('next'),
  pageInfo:      document.getElementById('page-info'),
};

// -- State -------------------------------------------------------------------
let items    = [];                              // master list (augmented)
let sorted   = [];                              // items in current sort order
let filtered = [];                              // sorted intersect active filters
let sort     = { col: 'display_id', dir: 'asc' }; // one active sort at a time
const checkedThemes = new Set();                // OR-matched theme kinds
let page     = 0;                               // 0-based current page
let pageSize = 100;

// -- Helpers -----------------------------------------------------------------
function esc(s) {
  return String(s).replace(/[&<>"]/g, c =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
}

// "study_42" -> 42, for the numeric id column and ordering.
function idIndex(displayId) {
  const m = /^study_(\d+)$/.exec(displayId);
  const n = /^nunn_(\d+)$/.exec(displayId);
  if (m) return m[1];//Number(m[1]);
  if (n) return displayId;
  throw new Error(`unexpected display_id: ${displayId}`);
  //throw new Error(`unexpected study_id format: ${studyId}`);
  //return Number(m[1]);
}

// Read a range input as an integer bound; blank -> null (unbounded).
function bound(input) {
  const v = input.value.trim();
  return v === '' ? null : Number(v);
}

function inRange(value, min, max) {
  if (min !== null && value < min) return false;
  if (max !== null && value > max) return false;
  return true;
}

function naturalSort(arr) {
  return arr.sort((a, b) => 
    a.localeCompare(b, undefined, { numeric: true, sensitivity: 'base' })
  );
}

function sortValue(item, col) {
  if (col === 'display_id') return item._idx;
  if (col === 'theme_count') return item.theme_count;
  return item[col];
}

function debounce(fn, ms) {
  let t = null;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

// -- Sort (runs only when the sort column/direction changes) -----------------
function rebuildSorted() {
  const dir = sort.dir === 'asc' ? 1 : -1;
  sorted = items.slice().sort((a, b) => {
    let va = sortValue(a, sort.col);
    let vb = sortValue(b, sort.col);

    // Treat null/undefined gracefully
    if (va == null && vb == null) return 0;
    if (va == null) return dir;
    if (vb == null) return -dir;

    let comp = 0;

    // Use natural sort if both values are strings
    if (typeof va === 'string' && typeof vb === 'string') {
      comp = va.localeCompare(vb, undefined, { numeric: true, sensitivity: 'base' });
    } else {
      // Standard comparison for numbers or other types
      if (va < vb) comp = -1;
      else if (va > vb) comp = 1;
    }

    // Apply sort direction, and use stable tiebreak by study order if equal
    if (comp !== 0) return comp * dir;
    return (a._idx - b._idx) * dir;
  });
}

// -- Filter (runs on every filter change; preserves sort order) --------------
function currentFilters() {
  return {
    id: [bound(els.idMin), bound(els.idMax)],
    moves:      [bound(els.movesMin),      bound(els.movesMax)],
    material:   [bound(els.materialMin),   bound(els.materialMax)],
    variations: [bound(els.variationsMin), bound(els.variationsMax)],
  };
}

function passes(item, f) {
  /*if (f.id[0] !== null || f.id[1] !== null) {
    if (item._numbered && !inRange(item._idx, f.id[0], f.id[1])) return false
  }*/
  if (f.id[0] !== null || f.id[1] !== null) {
  if (!inRange(item._idx, f.id[0], f.id[1])) return false;
}
  if (!inRange(item.move_count,      f.moves[0],      f.moves[1]))       return false;
  if (!inRange(item.material_count,  f.material[0],   f.material[1]))     return false;
  if (!inRange(item.variation_count, f.variations[0], f.variations[1]))  return false;
  if (checkedThemes.size > 0) {
    // OR semantics: keep studies carrying at least one checked theme.
    if (!item.themes.some(t => checkedThemes.has(t))) return false;
  }
  return true;
}

function applyFilters() {
  const f = currentFilters();
  filtered = sorted.filter(it => passes(it, f));
  page = 0;            // any filter change returns to the first page
  renderPage();
}

// -- Paging + rendering (the only thing that touches the DOM in bulk) --------
function lastPage() {
  return Math.max(0, Math.ceil(filtered.length / pageSize) - 1);
}

function themeCell(themes) {
  if (themes.length === 0) return '<span class="none">none</span>';
  return themes.map(t => `<span class="theme-chip">${esc(t)}</span>`).join('');
}

function renderPage() {
  page = Math.min(Math.max(0, page), lastPage());

  const start = page * pageSize;
  const rows  = filtered.slice(start, start + pageSize);

  if (rows.length === 0) {
    els.body.innerHTML =
      '<tr class="empty-row"><td colspan="5">No studies match these filters.</td></tr>';
  } else {
    els.body.innerHTML = rows.map(it => `
      <tr>
        <!--<td class="id-cell">${esc(it.display_id)}</td>-->
        <td class="id-cell">${it.display_id} - <span style="opacity:35%">${it._idx}</span></td>
        <td class="num">${it.move_count}</td>
        <td class="num">${it.material_count}</td>
        <td class="num">${it.variation_count}</td>
        <td class="themes-cell">${themeCell(it.themes)}</td>
      </tr>`).join('');
  }

  const total = items.length;
  if (filtered.length === 0) {
    els.count.innerHTML = `No matches <span class="dim">&middot; ${total} total</span>`;
  } else {
    const end = Math.min(start + pageSize, filtered.length);
    els.count.innerHTML =
      `Showing <b>${start + 1}&ndash;${end}</b> of ${filtered.length} matching ` +
      `<span class="dim">&middot; ${total} total</span>`;
  }
  els.pageInfo.textContent = `Page ${page + 1} of ${lastPage() + 1}`;
  els.prev.disabled = page <= 0;
  els.next.disabled = page >= lastPage();
}

function updateSortIndicators() {
  document.querySelectorAll('.col-head').forEach(btn => {
    const active = btn.dataset.col === sort.col;
    btn.classList.toggle('sorted', active);
    btn.querySelector('.arrow').textContent =
      active ? (sort.dir === 'asc' ? '\u25B2' : '\u25BC') : '';
  });
}

// -- Setup -------------------------------------------------------------------
function buildThemeCheckboxes(themes) {
  els.themeFilter.innerHTML = themes.map(t => `
    <label><input type="checkbox" value="${esc(t)}"> ${esc(t)}</label>
  `).join('');
  els.themeFilter.querySelectorAll('input').forEach(cb => {
    cb.addEventListener('change', () => {
      if (cb.checked) checkedThemes.add(cb.value);
      else checkedThemes.delete(cb.value);
      applyFilters();
    });
  });
}

function buildPageSizeOptions() {
  els.pageSize.innerHTML =
    PAGE_SIZES.map(n => `<option value="${n}">${n}</option>`).join('');
  els.pageSize.value = String(pageSize);
}

function setPlaceholders() {
  const span = key => {
    const vals = items.map(it => it[key]);
    return [Math.min(...vals), Math.max(...vals)];
  };
  const [mvMin, mvMax] = span('move_count');
  const [mtMin, mtMax] = span('material_count');
  const [vrMin, vrMax] = span('variation_count');
  els.movesMin.placeholder = mvMin;      els.movesMax.placeholder = mvMax;
  els.materialMin.placeholder = mtMin;   els.materialMax.placeholder = mtMax;
  els.variationsMin.placeholder = vrMin; els.variationsMax.placeholder = vrMax;
  const numbered = items.filter(it => it._numbered).map(it => it._idx);
  if (numbered.length) {
    els.idMin.placeholder = Math.min(...numbered);
    els.idMax.placeholder = Math.max(...numbered);
  }
}

function wireControls() {
  // Range inputs filter live, debounced so typing stays smooth on a big corpus.
  const debouncedFilter = debounce(applyFilters, 150);
   [els.movesMin, els.movesMax, els.materialMin, els.materialMax,
     els.variationsMin, els.variationsMax, els.idMin, els.idMax].forEach(inp => { inp.value = ''; });

  // Header titles sort; clicking the active column flips direction.
  document.querySelectorAll('.col-head').forEach(btn => {
    btn.addEventListener('click', () => {
      const col = btn.dataset.col;
      if (sort.col === col) sort.dir = sort.dir === 'asc' ? 'desc' : 'asc';
      else { sort.col = col; sort.dir = 'asc'; }
      updateSortIndicators();
      rebuildSorted();
      applyFilters();
    });
  });

  els.pageSize.addEventListener('change', () => {
    pageSize = Number(els.pageSize.value);
    page = 0;
    renderPage();
  });
  els.prev.addEventListener('click', () => { page -= 1; renderPage(); });
  els.next.addEventListener('click', () => { page += 1; renderPage(); });

  els.reset.addEventListener('click', () => {
    [els.movesMin, els.movesMax, els.materialMin, els.materialMax,
     els.variationsMin, els.variationsMax].forEach(inp => { inp.value = ''; });
    checkedThemes.clear();
    els.themeFilter.querySelectorAll('input').forEach(cb => { cb.checked = false; });
    applyFilters();
  });
}

async function init() {
  const r = await fetch('/api/analysis');
  if (!r.ok) throw new Error(`GET /api/analysis -> ${r.status}`);
  const data = await r.json();
/*
  items = data.items.map(it => ({
    ...it,
    _idx: idIndex(it.display_id),
    theme_count: it.themes.length,
  }));
*/
  items = data.items.map((it, i) => ({
  ...it,
  _idx: i + 1,                 // continuous 1-based position across HHdbVI + Nunn
  _numbered: true,             // every study now has a position; range applies to all
  theme_count: it.themes.length,
}));
/*
  items = data.items.map(it => {
  const m = /^study_(\d+)$/.exec(it.display_id);
  const isNumbered = m !== null;
  return {
    ...it,
    _idx: isNumbered ? Number(m[1]) : Number.MAX_SAFE_INTEGER, // sort key: Nunn to the tail
    _numbered: isNumbered,          // only numbered studies participate in the id range filter
    theme_count: it.themes.length,
  };
});*/

  buildThemeCheckboxes(data.themes);
  buildPageSizeOptions();
  setPlaceholders();
  wireControls();
  updateSortIndicators();
  rebuildSorted();
  applyFilters();
}

init().catch(err => {
  els.count.textContent = `Failed to load studies: ${err.message}`;
  console.error(err);
});
