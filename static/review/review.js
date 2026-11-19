/* Session review page: replays a saved session's movement as a stick figure.
   Data (coordinates only, never video):
     /api/sessions/{pid}/{sid}/review                     summary, attempts, timed cues, recording id
     /api/recordings/{pid}/{rid}                          capture meta (frame size)
     /api/recordings/{pid}/{rid}/series?landmarks=true    33 points per frame, patient sides
     /api/recordings/{pid}/{rid}/label-suggestions        rep segments (frame ranges)
   The baseline panel stays empty until a therapist baseline exists for the exercise.       */
(function () {
    'use strict';
    const $ = (id) => document.getElementById(id);
    const params = new URLSearchParams(location.search);
    const pid = params.get('patient') || '';
    const sid = params.get('session') || '';
    const SCORE = (v) => v >= 85 ? '#1D8A6D' : v >= 70 ? '#D68F35' : '#D9503E';
    const AUTO = { good: '#1D8A6D', ok: '#D68F35', bad: '#D9503E', unknown: '#8a96a3' };
    const fmt = (s) => {
        s = Math.max(0, Math.floor(s || 0));
        return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
    };
    const el = (tag, cls, text) => {
        const e = document.createElement(tag);
        if (cls) e.className = cls;
        if (text != null) e.textContent = text;
        return e;
    };

    // base: therapist baseline (Stage 5), normalised coordinates (pelvis origin, torso = 1); null = none
    let base = null, overlay = false;
    const state = { t: [], frames: [], states: null, angle: [], index: [], aspect: 16 / 9, end: 0,
                    cur: 0, playing: false, speed: 1, last: null, segments: [], selected: -2,
                    loop: false, loopSeg: -1, target: null, review: null, baseCurve: null, chart: null };

    async function getJSON(url) {
        const res = await fetch(url, { credentials: 'same-origin' });
        if (!res.ok) {
            let msg = `HTTP ${res.status}`;
            try { msg = (await res.json()).detail || msg; } catch (e) {}
            throw new Error(msg);
        }
        return res.json();
    }

    function fail(message) {
        $('reviewTitle').textContent = 'Session not available';
        $('reviewSub').textContent = message;
    }

    // ---- summary ------------------------------------------------------------------
    function renderSummary(r) {
        $('reviewTitle').textContent = `${r.patient_name || 'Patient'} · ${r.exercise_name || r.exercise_type || 'Session'}`;
        const when = r.start_time ? new Date(r.start_time).toLocaleString() : '';
        const parts = [when, r.duration_seconds ? `${fmt(r.duration_seconds)} session` : null].filter(Boolean);
        $('reviewSub').textContent = parts.join(' · ');
        const done = (r.attempts || []).filter(a => a.done);
        const bestRom = done.reduce((m, a) => Math.max(m, a.rom || 0), 0);
        const stats = [
            ['Overall', r.accuracy_percentage != null ? Math.round(r.accuracy_percentage) : '–',
             r.accuracy_percentage != null ? SCORE(r.accuracy_percentage) : null],
            ['Reps', r.total_reps ? `${r.completed_reps ?? done.length} / ${r.total_reps}` : `${r.completed_reps ?? done.length}`],
            ['Best ROM', bestRom ? `${Math.round(bestRom)}°` : '–'],
            ['Cues', String(cueList(r).length)],
        ];
        const pl = r.plan;
        if (pl && pl.done_seconds != null) {
            const ended = { time: 'time up', target: 'target reached', manual: 'stopped early' }[pl.ended_by] || '';
            stats.splice(1, 0, ['Time', pl.planned_seconds ? `${fmt(pl.done_seconds)} / ${fmt(pl.planned_seconds)}` : fmt(pl.done_seconds)]);
            if (ended) $('reviewSub').textContent += ` · ${ended}`;
            if (pl.target) stats.push(['Target', pl.target_met ? `Met${pl.target_met_at_s != null ? ' at ' + fmt(pl.target_met_at_s) : ''}` : 'Not met',
                                        pl.target_met ? '#1D8A6D' : '#D9503E']);
        }
        const matches = (r.attempts || []).map(a => a.match).filter(v => v != null);
        if (matches.length) {
            const m = matches.reduce((a, b) => a + b, 0) / matches.length;
            stats.splice(3, 0, ['Avg match', String(Math.round(m)), SCORE(m)]);
        }
        const box = $('summaryStats');
        box.replaceChildren();
        for (const [label, value, color] of stats) {
            const d = el('div');
            d.append(el('span', 'stat-label', label));
            const v = el('span', 'stat-value', value);
            if (color) v.style.color = color;
            d.append(v);
            box.append(d);
        }
        const lim = $('limitsList');
        lim.replaceChildren();
        for (const t of (r.exercise && r.exercise.limitations) || []) {
            if (/clinically validated/i.test(t)) continue;      // already said in the box text
            lim.append(el('li', null, t));
        }
        $('pdfBtn').style.display = '';
        $('pdfBtn').onclick = () => downloadPdf();
    }

    // cues saved with the session; older sessions fall back to the per-rep feedback
    function cueList(r) {
        if (Array.isArray(r.cues) && r.cues.length) return r.cues.map(c => ({ ...c, source: 'live' }));
        const out = [];
        let rep = 0;
        (r.attempts || []).forEach((a, i) => {
            if (a.done) rep++;
            const msg = String(a.feedback || '').trim();
            if (msg && msg !== 'Good rep') out.push({ attempt: i + 1, rep: a.done ? rep : null, message: msg, source: 'feedback' });
        });
        return out;
    }

    async function downloadPdf() {
        try {
            const res = await fetch(`/api/reports/${encodeURIComponent(pid)}/session/${encodeURIComponent(sid)}`);
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const url = URL.createObjectURL(await res.blob());
            const a = el('a'); a.href = url; a.download = `report_${pid}_session_${sid}.pdf`;
            document.body.append(a); a.click(); a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 2000);
        } catch (e) {
            if (typeof showToast === 'function') showToast('Could not generate the PDF report', 'error');
        }
    }

    // ---- recording ----------------------------------------------------------------
    function rowForFrame(frame) {                       // nearest down-sampled row for a real frame number
        const idx = state.index;
        let lo = 0, hi = idx.length - 1;
        while (lo < hi) {
            const mid = (lo + hi) >> 1;
            if (idx[mid] < frame) lo = mid + 1; else hi = mid;
        }
        return lo;
    }

    function rowForTime(t) {
        const ts = state.t;
        let lo = 0, hi = ts.length - 1;
        while (lo < hi) {
            const mid = (lo + hi + 1) >> 1;
            if (ts[mid] <= t) lo = mid; else hi = mid - 1;
        }
        return lo;
    }

    function buildSegments(r, suggestions) {
        const counted = (suggestions.items || []).filter(i => i.counted);
        const done = (r.attempts || []).filter(a => a.done);
        state.segments = counted.map((it, k) => {
            const a = done[k];
            const start = state.t[rowForFrame(it.start_frame)] || 0;
            const end = state.t[rowForFrame(Math.max(it.start_frame, it.end_frame - 1))] || start;
            return { rep: k + 1, start, end, score: a ? a.score : null, auto: it.auto_score,
                     color: a ? SCORE(a.score) : (AUTO[it.auto_score] || AUTO.unknown) };
        });
    }

    function renderTimeline(r) {
        const tl = $('timeline');
        tl.querySelectorAll('.timeline-rep, .timeline-cue').forEach(n => n.remove());
        const end = state.end || 1;
        for (const s of state.segments) {
            const seg = el('div', 'timeline-rep');
            seg.style.left = `${s.start / end * 100}%`;
            seg.style.width = `${Math.max(0.4, (s.end - s.start) / end * 100)}%`;
            seg.style.background = s.color;
            seg.title = `Rep ${s.rep}${s.score != null ? `: ${Math.round(s.score)}` : ''}`;
            tl.insertBefore(seg, $('playhead'));
        }
        for (const c of cueList(r)) {
            const seg = c.rep ? state.segments[c.rep - 1] : null;
            const t = seg ? seg.end : (c.source === 'live' && c.t != null ? c.t : null);
            if (t == null || t > end) continue;
            const dot = el('div', 'timeline-cue');
            dot.style.left = `${t / end * 100}%`;
            dot.title = `${fmt(t)} ${c.message}`;
            tl.insertBefore(dot, $('playhead'));
        }
        $('endLabel').textContent = fmt(end);
    }

    function renderReps(r) {
        const rows = $('repRows');
        rows.replaceChildren();
        const attempts = r.attempts || [];
        if (!attempts.length && !state.segments.length) { $('repsEmpty').style.display = ''; return; }
        let rep = 0;
        const list = attempts.length ? attempts : state.segments.map(s => ({ done: true, score: s.score, rom: null, feedback: null }));
        list.forEach((a, i) => {
            if (a.done) rep++;
            const seg = a.done ? state.segments[rep - 1] : null;
            const tr = el('tr', seg ? 'clickable' : '');
            tr.append(el('td', 'num', a.done ? String(rep) : '–'));
            const sc = el('td');
            if (a.done && a.score != null) {
                const pill = el('span', 'score-pill', String(Math.round(a.score)));
                pill.style.background = SCORE(a.score);
                sc.append(pill);
            } else if (a.done && seg) {
                const pill = el('span', 'score-pill', seg.auto || '–');
                pill.style.background = AUTO[seg.auto] || AUTO.unknown;
                sc.append(pill);
            } else {
                sc.append(el('span', 'cue-cell', 'Incomplete'));
            }
            tr.append(sc);
            // Stage 6: match with the therapist baseline (stored per rep; empty before a baseline existed)
            tr.append(el('td', 'num', a.match != null ? String(Math.round(a.match)) : '–'));
            tr.append(el('td', 'num', a.rom != null ? `${Math.round(a.rom)}°` : '–'));
            tr.append(el('td', 'num hide-sm', seg ? fmt(seg.start) : '–'));
            const fb = String(a.feedback || '').trim();
            tr.append(el('td', 'cue-cell', fb && fb !== 'Good rep' ? fb : '–'));
            if (seg) {
                tr.dataset.seg = String(rep - 1);
                tr.addEventListener('click', () => { seek(seg.start); state.playing = false; syncPlay(); });
            }
            rows.append(tr);
        });
    }

    // ---- playback -----------------------------------------------------------------
    function fitCanvas(c) {
        const r = c.getBoundingClientRect(), d = window.devicePixelRatio || 1;
        const w = Math.max(1, Math.round(r.width * d)), h = Math.max(1, Math.round(r.height * d));
        if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
        return { w, h };
    }

    function render() {
        const c = $('meCanvas'), { w, h } = fitCanvas(c), ctx = c.getContext('2d');
        ctx.clearRect(0, 0, w, h);
        if (!state.t.length) return;
        const row = rowForTime(state.cur);
        const P = NMStick.fromLandmarks(state.frames[row] || [], {
            mirroredNames: false, aspect: state.aspect, states: state.states ? state.states[row] : null });
        $('meStatus').style.display = P ? 'none' : '';
        const B = baselinePose();
        if (overlay && B) {                              // baseline as a grey ghost behind the patient, same scale
            NMStick.draw(ctx, B.P, { map: NMStick.normalisedMapper(B.P, w, h, 1), mono: '#9AA0A6', alpha: 0.45 });
        }
        if (P) NMStick.draw(ctx, P, { map: NMStick.normalisedMapper(P, w, h, state.aspect) });
        renderBaseline(B);
        const a = state.angle[row];
        $('meAngle').style.display = a != null && isFinite(a) ? '' : 'none';
        if (a != null && isFinite(a)) $('meAngle').textContent = `ROM ${Math.round(a)}°`;
        $('playhead').style.left = `${state.cur / (state.end || 1) * 100}%`;
        $('timeReadout').textContent = `${fmt(state.cur)} / ${fmt(state.end)}`;
        const segIdx = state.segments.findIndex(s => state.cur >= s.start && state.cur <= s.end);
        if (segIdx !== state.selected) {
            state.selected = segIdx;
            $('repRows').querySelectorAll('tr').forEach(tr =>
                tr.classList.toggle('selected', tr.dataset.seg === String(segIdx)));
            renderRepNow(segIdx);
        }
        drawChart();
    }

    // ---- Stage 8: current rep line ----------------------------------------------------
    function baseRepPeak(k) {
        if (!base || !base.reps || !base.reps.length) return null;
        const b = base.reps[k % base.reps.length];
        let best = null;
        for (let i = NMAlign.rowAt(base.t, b.start_t); i >= 0 && i < base.t.length && base.t[i] <= b.end_t; i++) {
            const v = base.rom[i];
            if (v != null && isFinite(v) && (best == null || v > best)) best = v;
        }
        return best;
    }

    function renderRepNow(segIdx) {
        const box = $('repNow');
        if (!box) return;
        box.replaceChildren();
        if (segIdx < 0) {
            const next = state.segments.findIndex(s => s.start > state.cur);
            box.append(el('span', null, next >= 0 ? `Between reps · next is rep ${next + 1} of ${state.segments.length}`
                                                   : `${state.segments.length} reps in this session`));
            return;
        }
        const seg = state.segments[segIdx];
        const a = ((state.review && state.review.attempts) || []).filter(x => x.done)[segIdx] || {};
        const add = (label, value, cls) => {
            const s = el('span', cls || null);
            if (label) { s.append(label + ' '); }
            s.append(el('strong', null, value));
            box.append(s);
        };
        add('', `Rep ${seg.rep} of ${state.segments.length}`);
        if (a.score != null) add('Score', String(Math.round(a.score)));
        if (a.match != null) add('Match', String(Math.round(a.match)));
        if (a.rom != null) {
            const bp = baseRepPeak(segIdx);
            add('Top angle', `${Math.round(a.rom)}°` + (bp != null ? ` (baseline ${Math.round(bp)}°)` : ''));
        }
        if (state.target) add('Target', `${Math.round(state.target)}°`);
        const fb = String(a.feedback || '').trim();
        if (fb && fb !== 'Good rep') { const c = el('span', 'rn-cue'); c.append(el('i', 'fas fa-comment-dots'), ' ' + fb); box.append(c); }
    }

    // ---- Stage 8: angle over time ------------------------------------------------------
    function buildBaseCurve() {
        if (!base || !base.reps || !base.reps.length) { state.baseCurve = null; return; }
        const windows = state.alignWindows && state.alignWindows.length ? state.alignWindows : state.segments;
        state.baseCurve = state.t.map(t => {
            const bt = NMAlign.baselineTime(t, windows, base.reps);
            const row = NMAlign.rowAt(base.t, bt == null ? 0 : bt);
            const v = row >= 0 ? base.rom[row] : null;
            return v != null && isFinite(v) ? v : null;
        });
    }

    function chartGeometry(w, h) {
        const pad = { l: 34, r: 8, t: 8, b: 18 };
        const vals = state.angle.filter(v => v != null && isFinite(v));
        if (state.baseCurve) vals.push(...state.baseCurve.filter(v => v != null));
        if (state.target) vals.push(state.target);
        const top = Math.max(30, Math.ceil(((vals.length ? Math.max(...vals) : 90) * 1.1) / 30) * 30);
        const x = t => pad.l + (t / (state.end || 1)) * (w - pad.l - pad.r);
        const y = v => pad.t + (1 - v / top) * (h - pad.t - pad.b);
        return { pad, top, x, y };
    }

    function paintChartBase() {
        const c = $('romChart');
        const { w, h } = fitCanvas(c);
        const d = window.devicePixelRatio || 1;
        const off = document.createElement('canvas');
        off.width = w; off.height = h;
        const ctx = off.getContext('2d');
        ctx.scale(d, d);
        const W = w / d, H = h / d, g = chartGeometry(W, H);
        ctx.font = '10px Inter, sans-serif';
        ctx.fillStyle = '#9a9d97';
        ctx.strokeStyle = 'rgba(0,0,0,0.06)';
        ctx.lineWidth = 1;
        for (let v = 0; v <= g.top; v += g.top / 3) {          // grid + y labels
            ctx.beginPath(); ctx.moveTo(g.pad.l, g.y(v)); ctx.lineTo(W - g.pad.r, g.y(v)); ctx.stroke();
            ctx.fillText(`${Math.round(v)}°`, 2, g.y(v) + 3);
        }
        for (const s of state.segments) {                       // rep bands
            ctx.fillStyle = s.color + '22';
            ctx.fillRect(g.x(s.start), g.pad.t, Math.max(1, g.x(s.end) - g.x(s.start)), H - g.pad.t - g.pad.b);
            ctx.fillStyle = '#9a9d97';
            ctx.fillText(String(s.rep), (g.x(s.start) + g.x(s.end)) / 2 - 3, H - 5);
        }
        const line = (vals, color, dash, width) => {
            ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.beginPath();
            let pen = false;
            vals.forEach((v, i) => {
                if (v == null || !isFinite(v)) { pen = false; return; }
                const X = g.x(state.t[i]), Y = g.y(v);
                if (pen) ctx.lineTo(X, Y); else { ctx.moveTo(X, Y); pen = true; }
            });
            ctx.stroke(); ctx.setLineDash([]);
        };
        if (state.target) {
            ctx.strokeStyle = '#D68F35'; ctx.lineWidth = 1.5; ctx.setLineDash([2, 3]);
            ctx.beginPath(); ctx.moveTo(g.pad.l, g.y(state.target)); ctx.lineTo(W - g.pad.r, g.y(state.target)); ctx.stroke();
            ctx.setLineDash([]);
        }
        if (state.baseCurve) line(state.baseCurve, '#8a96a3', [5, 4], 1.5);
        line(state.angle, '#1D8A6D', [], 2);
        state.chart = { img: off, w, h, g, W, H };
    }

    function drawChart() {
        const c = $('romChart');
        if (!c || $('romChartBox').style.display === 'none') return;
        const r = c.getBoundingClientRect(), d = window.devicePixelRatio || 1;
        if (!state.chart || state.chart.w !== Math.round(r.width * d) || state.chart.h !== Math.round(r.height * d)) paintChartBase();
        const ch = state.chart, ctx = c.getContext('2d');
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, ch.w, ch.h);
        ctx.drawImage(ch.img, 0, 0);
        ctx.scale(d, d);
        const X = ch.g.x(state.cur);
        ctx.strokeStyle = '#191a19'; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(X, ch.g.pad.t); ctx.lineTo(X, ch.H - ch.g.pad.b); ctx.stroke();
        const row = rowForTime(state.cur), v = state.angle[row];
        if (v != null && isFinite(v)) {
            ctx.fillStyle = '#1D8A6D';
            ctx.beginPath(); ctx.arc(X, ch.g.y(v), 4, 0, Math.PI * 2); ctx.fill();
        }
        ctx.setTransform(1, 0, 0, 1, 0, 0);
    }

    function setupChart() {
        if (!state.angle.some(v => v != null && isFinite(v))) return;
        $('romChartBox').style.display = '';
        if (state.baseCurve) $('keyBase').style.display = '';
        if (state.target) $('keyTarget').style.display = '';
        const c = $('romChart');
        const scrub = (ev) => {
            const r = c.getBoundingClientRect(), g = state.chart && state.chart.g;
            if (!g) return;
            const frac = (ev.clientX - r.left - g.pad.l) / (r.width - g.pad.l - g.pad.r);
            seek(Math.max(0, Math.min(1, frac)) * state.end);
        };
        c.addEventListener('pointerdown', (ev) => { c.setPointerCapture(ev.pointerId); scrub(ev); });
        c.addEventListener('pointermove', (ev) => { if (c.hasPointerCapture(ev.pointerId)) scrub(ev); });
        window.addEventListener('resize', () => { state.chart = null; drawChart(); });
    }

    // ---- Stage 8: rep stepping and loop ------------------------------------------------
    function jumpRep(dir) {
        const segs = state.segments;
        if (!segs.length) return;
        let k;
        if (dir > 0) k = segs.findIndex(s => s.start > state.cur + 0.05);
        else {
            k = -1;
            for (let i = 0; i < segs.length; i++) if (segs[i].start < state.cur - 0.3) k = i;
        }
        if (k < 0) k = dir > 0 ? segs.length - 1 : 0;
        if (state.loop) state.loopSeg = k;
        seek(segs[k].start);
    }

    function setLoop(on) {
        state.loop = on;
        if (on) {
            let k = state.selected;
            if (k < 0) k = state.segments.findIndex(s => s.start > state.cur);
            if (k < 0) k = state.segments.length - 1;
            state.loopSeg = k;
            if (k >= 0 && !(state.cur >= state.segments[k].start && state.cur <= state.segments[k].end)) seek(state.segments[k].start);
        }
        $('loopBtn').setAttribute('aria-pressed', on ? 'true' : 'false');
    }

    function seek(t) { state.cur = Math.max(0, Math.min(state.end, t)); render(); }

    // the baseline frame matching the patient's current point in the movement (static/review/align.js)
    function baselinePose() {
        if (!base) return null;
        // rest-to-rest windows of the counted reps (same shape as the baseline's reps)
        const windows = state.alignWindows && state.alignWindows.length ? state.alignWindows : state.segments;
        const bt = NMAlign.baselineTime(state.cur, windows, base.reps);
        const row = NMAlign.rowAt(base.t, bt == null ? 0 : bt);
        if (row < 0) return null;
        const P = NMStick.fromLandmarks(base.frames[row] || [], { aspect: 1, states: base.states[row] });
        return P ? { P, rom: base.rom[row] } : null;
    }

    function renderBaseline(B) {
        if (!base) return;
        const c = $('baseCanvas'), { w, h } = fitCanvas(c), ctx = c.getContext('2d');
        ctx.clearRect(0, 0, w, h);
        if (B) NMStick.draw(ctx, B.P, { map: NMStick.normalisedMapper(B.P, w, h, 1) });
        const ok = B && B.rom != null && isFinite(B.rom);
        $('baseAngle').style.display = ok ? '' : 'none';
        if (ok) $('baseAngle').textContent = `ROM ${Math.round(B.rom)}°`;
    }

    async function loadBaseline(r) {
        if (!r.exercise || !r.exercise.has_baseline) return;
        try {
            const s = await getJSON(`/api/baselines/${encodeURIComponent(r.exercise.id)}/series`);
            base = { t: s.t, frames: s.landmarks, states: s.states, rom: s.rom, reps: s.reps, meta: s.meta };
        } catch (e) { base = null; return; }
        $('baseEmpty').style.display = 'none';
        $('overlayToggle').style.display = '';
        document.querySelectorAll('#overlayToggle .dur-btn').forEach(b => b.addEventListener('click', () => {
            overlay = b.dataset.mode === 'overlay';
            document.querySelectorAll('#overlayToggle .dur-btn').forEach(x => x.classList.toggle('active', x === b));
            render();
        }));
    }

    function syncPlay() {
        $('playBtn').innerHTML = state.playing ? '<i class="fas fa-pause"></i>' : '<i class="fas fa-play"></i>';
        $('playBtn').setAttribute('aria-label', state.playing ? 'Pause' : 'Play');
    }

    function loop(now) {
        if (state.playing) {
            if (state.last != null) state.cur += (now - state.last) / 1000 * state.speed;
            const ls = state.loop ? state.segments[state.loopSeg] : null;
            if (ls && state.cur > ls.end) state.cur = ls.start;
            if (state.cur >= state.end) { state.cur = state.end; state.playing = false; syncPlay(); }
            render();
        }
        state.last = now;
        requestAnimationFrame(loop);
    }

    function bindControls() {
        $('playBtn').disabled = false;
        $('timeline').classList.remove('disabled');
        $('playBtn').addEventListener('click', () => {
            if (state.cur >= state.end) state.cur = 0;
            state.playing = !state.playing; syncPlay();
        });
        document.querySelectorAll('#speedGroup .dur-btn').forEach(b => b.addEventListener('click', () => {
            state.speed = +b.dataset.speed;
            document.querySelectorAll('#speedGroup .dur-btn').forEach(x => x.classList.toggle('active', x === b));
        }));
        const tl = $('timeline');
        const scrub = (ev) => {
            const r = tl.getBoundingClientRect();
            seek((ev.clientX - r.left) / r.width * state.end);
        };
        tl.addEventListener('pointerdown', (ev) => { tl.setPointerCapture(ev.pointerId); scrub(ev); });
        tl.addEventListener('pointermove', (ev) => { if (tl.hasPointerCapture(ev.pointerId)) scrub(ev); });
        const hasReps = state.segments.length > 0;
        ['prevRepBtn', 'nextRepBtn', 'loopBtn'].forEach(id => { $(id).disabled = !hasReps; });
        $('prevRepBtn').addEventListener('click', () => jumpRep(-1));
        $('nextRepBtn').addEventListener('click', () => jumpRep(1));
        $('loopBtn').addEventListener('click', () => setLoop(!state.loop));
        document.addEventListener('keydown', (ev) => {
            if (/INPUT|SELECT|TEXTAREA/.test(document.activeElement?.tagName || '') || ev.ctrlKey || ev.metaKey || ev.altKey) return;
            if (ev.code === 'Space') {
                if (document.activeElement?.tagName === 'BUTTON') return;
                ev.preventDefault(); $('playBtn').click();
            } else if (ev.key === 'ArrowLeft' || ev.key === 'ArrowRight') {
                ev.preventDefault();
                const dir = ev.key === 'ArrowRight' ? 1 : -1;
                if (ev.shiftKey) {                       // one recorded frame
                    const row = Math.max(0, Math.min(state.t.length - 1, rowForTime(state.cur) + dir));
                    seek(state.t[row]);
                } else seek(state.cur + dir);
            } else if (ev.key === '[' && hasReps) { jumpRep(-1); }
            else if (ev.key === ']' && hasReps) { jumpRep(1); }
            else if ((ev.key === 'l' || ev.key === 'L') && hasReps) { setLoop(!state.loop); }
        });
        window.addEventListener('resize', render);
        requestAnimationFrame(loop);
    }

    function noRecording(text) {
        const box = $('meEmpty');
        box.replaceChildren(el('i', 'fas fa-video-slash'), el('span', null, text));
        box.style.display = '';
    }

    async function main() {
        document.getElementById('menuToggle')?.addEventListener('click', () =>
            document.querySelector('.sidebar').classList.toggle('active'));
        if (!pid || !sid) { fail('Open this page from Reports (a session must be chosen).'); return; }
        let r;
        try {
            r = await getJSON(`/api/sessions/${encodeURIComponent(pid)}/${encodeURIComponent(sid)}/review`);
        } catch (e) { fail(`Could not load the session (${e.message}).`); return; }
        renderSummary(r);
        state.review = r;
        state.target = r.target_rom || (r.exercise && r.exercise.rom_target && r.exercise.rom_target.default) || null;
        if (!r.recording_id) {
            noRecording('No movement recording for this session. Movement is only recorded when the patient has given consent.');
            renderReps(r);
            return;
        }
        const base = `/api/recordings/${encodeURIComponent(pid)}/${encodeURIComponent(r.recording_id)}`;
        try {
            const [meta, series, sugg] = await Promise.all([
                getJSON(base),
                getJSON(`${base}/series?landmarks=true&sides=patient&stabilize=true`),
                getJSON(`${base}/label-suggestions`).catch(() => ({ items: [] })),
            ]);
            const cap = meta.capture || {};
            if (cap.frame_width && cap.frame_height) state.aspect = cap.frame_width / cap.frame_height;
            if (series.landmarks_name !== 'pose') {
                noRecording('This session was tracked with the hand model; hand replay is not shown here.');
                renderReps(r);
                return;
            }
            state.t = series.t || [];
            state.frames = series.landmarks || [];
            state.states = Array.isArray(series.states) ? series.states : null;   // Stage 3: visible / held / hidden
            state.angle = series.angle || [];
            state.index = series.index || [];
            state.end = state.t.length ? state.t[state.t.length - 1] : 0;
            buildSegments(r, sugg);
            state.alignWindows = NMAlign.repWindows(state.t, state.angle, series.reps || []);
            renderTimeline(r);
            renderReps(r);
            await loadBaseline(r);
            buildBaseCurve();
            setupChart();
            bindControls();
            seek(state.segments.length ? state.segments[0].start : 0);
        } catch (e) {
            noRecording(`The movement recording could not be loaded (${e.message}).`);
            renderReps(r);
        }
    }

    window.handleLogout = function () {
        if (!confirm('Are you sure you want to logout?')) return;
        fetch('/api/auth/logout', { method: 'POST', credentials: 'same-origin' })
            .catch(() => {}).finally(() => { window.location.href = '/login'; });
    };

    document.addEventListener('DOMContentLoaded', main);
})();
