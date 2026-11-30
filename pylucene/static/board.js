// BoardPlayback — a Chessground board with a UCI move sequence and controls.
// Shared by the main page (app.js) and the locked-set labelling page
// (zaklenjena.js).
// ----------------------------------------------------------------------------
import { Chess }       from 'https://cdn.jsdelivr.net/npm/chess.js@1.4.0/+esm';
import { Chessground } from 'https://cdn.jsdelivr.net/npm/chessground@9.2.1/+esm';

const PLAY_INTERVAL_MS = 850;

export function escapeHtml(s) {
  if (s == null) return '';
  return String(s)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;')
    .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

export class BoardPlayback {
  /**
   * @param {object} opts
   * @param {HTMLElement} opts.boardHost
   * @param {HTMLElement} opts.controlsHost
   * @param {string}      opts.fenStart
   * @param {Array<{label: string, uci: string[]}>} opts.lines
   * @param {object}      [opts.cgOptions]
   */
  constructor({ boardHost, controlsHost, fenStart, lines, cgOptions = {} }) {
    this.boardHost    = boardHost;
    this.controlsHost = controlsHost;
    this.fenStart     = fenStart || '8/8/8/8/8/8/8/8 w - - 0 1';
    this.lines        = (lines || []).filter(l => l && Array.isArray(l.uci));
    if (!this.lines.length) this.lines = [{ label: '—', uci: [] }];

    this.activeLineIdx = 0;
    this.ply           = 0;
    this.playing       = false;
    this.timer         = null;
    this.fens          = [];
    this.lastMoves     = [];
    this.truncatedAt   = null;

    // Chessground needs its container to be a `cg-wrap` element for coords
    // to align properly. Build that inner element ourselves so the outer
    // .board host can carry the visual frame (border, padding for coord
    // gutters) without distorting the actual playing area.
    this.boardHost.innerHTML = '';
    const showCoords = cgOptions.coordinates !== false;
    this.boardHost.classList.toggle('no-coords', !showCoords);
    this.wrap = document.createElement('div');
    this.wrap.className = 'cg-wrap';
    this.boardHost.appendChild(this.wrap);

    this.cg = Chessground(this.wrap, {
      fen: this.fenStart,
      viewOnly: true,
      coordinates: showCoords,
      animation: { duration: 220 },
      ...cgOptions,
    });

    this._buildControls();
    this._computeFens();
    this._render();
  }

  destroy() {
    this._stopTimer();
    try { this.cg.destroy?.(); } catch {}
    this.controlsHost.innerHTML = '';
  }

  // --- private --------------------------------------------------------------
  _activeLine() { return this.lines[this.activeLineIdx]; }

  _computeFens() {
    const line = this._activeLine();
    const seedFen = line.fenStart || this.fenStart;
    const fens = [seedFen];
    const lastMoves = [null];
    let truncatedAt = null;

    try {
      const chess = new Chess(seedFen);
      for (let i = 0; i < line.uci.length; i++) {
        const mv = this._parseUci(line.uci[i]);
        let result = null;
        try { result = chess.move(mv, { strict: false }); } catch { result = null; }
        if (!result) { truncatedAt = i; break; }
        fens.push(chess.fen());
        lastMoves.push([result.from, result.to]);
      }
    } catch (e) {
      console.warn('FEN seed failed:', seedFen, e);
    }

    this.fens        = fens;
    this.lastMoves   = lastMoves;
    this.truncatedAt = truncatedAt;
    this.ply         = Math.min(this.ply, fens.length - 1);
  }

  _parseUci(u) {
    const from  = u.slice(0, 2);
    const to    = u.slice(2, 4);
    const promo = u.length > 4 ? u.slice(4) : undefined;
    return promo ? { from, to, promotion: promo } : { from, to };
  }

  _buildControls() {
    const lineToggle = this.lines.length > 1
      ? `<div class="line-toggle">${
          this.lines.map((l, i) =>
            `<button class="line-btn${i === 0 ? ' active' : ''}" data-li="${i}">${escapeHtml(l.label)}</button>`
          ).join('')
        }</div>`
      : `<div class="line-label">${escapeHtml(this.lines[0].label)}</div>`;

    this.controlsHost.innerHTML = `
      ${lineToggle}
      <div class="player">
        <button class="pbtn"      data-act="first" title="Start (Home)">⏮</button>
        <button class="pbtn"      data-act="prev"  title="Back (◀)">◀</button>
        <button class="pbtn play" data-act="play"  title="Play (Space)">▶</button>
        <button class="pbtn"      data-act="next"  title="Forward (▶)">▶</button>
        <button class="pbtn"      data-act="last"  title="End (End)">⏭</button>
        <span   class="ply"       data-role="ply">0 / 0</span>
      </div>
      <input type="range" class="scrubber" data-role="scrub" min="0" max="0" value="0" step="1">
    `;

    this.controlsHost.querySelectorAll('[data-act]').forEach(btn => {
      btn.addEventListener('click', () => this._onButton(btn.dataset.act));
    });
    this.controlsHost.querySelectorAll('.line-btn').forEach(btn => {
      btn.addEventListener('click', () => this._switchLine(Number(btn.dataset.li)));
    });
    const scrub = this.controlsHost.querySelector('[data-role=scrub]');
    scrub.addEventListener('input', () => {
      this._stopTimer(); this.playing = false;
      this._gotoPly(Number(scrub.value));
      this._updatePlayBtn();
    });
  }

  _switchLine(idx) {
    if (idx === this.activeLineIdx) return;
    this._stopTimer(); this.playing = false;
    this.activeLineIdx = idx;
    this.ply = 0;
    this._computeFens();
    this.controlsHost.querySelectorAll('.line-btn').forEach((b, i) =>
      b.classList.toggle('active', i === idx)
    );
    this._render(); this._updatePlayBtn();
  }

  _onButton(act) {
    switch (act) {
      case 'first': this._stopTimer(); this.playing = false; this._gotoPly(0); break;
      case 'prev':  this._stopTimer(); this.playing = false; this._gotoPly(this.ply - 1); break;
      case 'next':  this._stopTimer(); this.playing = false; this._gotoPly(this.ply + 1); break;
      case 'last':  this._stopTimer(); this.playing = false; this._gotoPly(this.fens.length - 1); break;
      case 'play':  this._togglePlay(); break;
    }
    this._updatePlayBtn();
  }

  _togglePlay() {
    if (this.playing) {
      this._stopTimer(); this.playing = false;
    } else {
      if (this.ply >= this.fens.length - 1) this._gotoPly(0);
      this.playing = true;
      this._tickSoon();
    }
  }
  _tickSoon() {
    this._stopTimer();
    this.timer = setTimeout(() => this._tick(), PLAY_INTERVAL_MS);
  }
  _tick() {
    if (!this.playing) return;
    if (this.ply >= this.fens.length - 1) {
      this.playing = false; this._updatePlayBtn(); return;
    }
    this._gotoPly(this.ply + 1);
    this._tickSoon();
  }
  _stopTimer() {
    if (this.timer) { clearTimeout(this.timer); this.timer = null; }
  }

  _gotoPly(ply) {
    const maxPly = Math.max(0, this.fens.length - 1);
    this.ply = Math.max(0, Math.min(maxPly, ply));
    this._render();
  }

  _render() {
    const fen      = this.fens[this.ply] || this._activeLine().fenStart || this.fenStart;
    const lastMove = this.lastMoves[this.ply] || null;
    this.cg.set({ fen, lastMove: lastMove || undefined });

    const maxPly = Math.max(0, this.fens.length - 1);
    const plyEl  = this.controlsHost.querySelector('[data-role=ply]');
    const scrub  = this.controlsHost.querySelector('[data-role=scrub]');
    if (plyEl) {
      const suffix = this.truncatedAt != null ? ' - stopped' : '';
      plyEl.textContent = `${this.ply} / ${maxPly}${suffix}`;
    }
    if (scrub) { scrub.max = String(maxPly); scrub.value = String(this.ply); }
  }

  _updatePlayBtn() {
    const btn = this.controlsHost.querySelector('.pbtn.play');
    if (btn) btn.textContent = this.playing ? '⏸' : '▶';
  }

  /** Snapshot of the board as currently shown: active line, ply, and FEN. */
  state() {
    const line   = this._activeLine();
    const maxPly = Math.max(0, this.fens.length - 1);
    return {
      line:      line.label,
      ply:       this.ply,
      max_ply:   maxPly,
      fen:       this.fens[this.ply] || line.fenStart || this.fenStart,
      fen_start: line.fenStart || this.fenStart,
    };
  }

  /** Force chessground to recompute its layout (after the host is resized). */
  redraw() { try { this.cg.redrawAll?.(); } catch {} }
}
