// Stage 4: tests for static/stickfigure.js (run by tests/test_js_renderer.py, or:
//   NM_VECTORS=<file> node --test tests/js/)
// NM_VECTORS is a JSON file the Python test writes from core/pose (synthetic poses only), so
// the browser renderer is checked against the same maths as the analysis code.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const sandbox = { window: {}, Math, Object, Array, Number, String };
vm.createContext(sandbox);
const SOURCE = process.env.NM_STICKFIGURE || path.join(ROOT, 'static', 'stickfigure.js');   // override: mutation checks
vm.runInContext(fs.readFileSync(SOURCE, 'utf8'), sandbox);
const S = sandbox.window.NMStick;
const V = JSON.parse(fs.readFileSync(process.env.NM_VECTORS, 'utf8'));

const PINK = '#E07FA0', BLUE = '#2F86E0';
const swapName = (n) => n.startsWith('left_') ? 'right_' + n.slice(5) : n.startsWith('right_') ? 'left_' + n.slice(6) : n;
const IDX = Object.fromEntries(S.NAMES.map((n, i) => [n, i]));

/** Minimal canvas 2D context that records the dots / ellipses / lines drawn. */
function fakeCtx(w = 800, h = 600) {
    const ops = [];
    let pathOps = [];
    const ctx = {
        canvas: { width: w, height: h },
        globalAlpha: 1, fillStyle: '', strokeStyle: '', lineWidth: 1, lineCap: '', lineJoin: '', font: '',
        textBaseline: '', _dash: [],
        save() {}, restore() {}, translate() {}, rotate() {},
        setLineDash(d) { this._dash = d; },
        beginPath() { pathOps = []; },
        moveTo(x, y) { pathOps.push(['M', x, y]); }, lineTo(x, y) { pathOps.push(['L', x, y]); },
        closePath() {}, rect() {}, roundRect() {},
        arc(x, y, r) { pathOps.push(['arc', x, y, r]); },
        ellipse(x, y, rx, ry) { pathOps.push(['ellipse', x, y, rx, ry]); },
        fill() { ops.push({ kind: 'fill', path: pathOps.slice(), fill: this.fillStyle, alpha: this.globalAlpha }); },
        stroke() { ops.push({ kind: 'stroke', path: pathOps.slice(), stroke: this.strokeStyle, alpha: this.globalAlpha, dash: this._dash.slice() }); },
        measureText(t) { return { width: t.length * 8 }; },
        fillText(t) { ops.push({ kind: 'text', text: t }); },
        createRadialGradient() { return { addColorStop() {} }; },
        ops,
    };
    return ctx;
}
const dotsAt = (ops, x, y) => ops.filter(o => o.kind === 'fill' && o.path.length === 1 && o.path[0][0] === 'arc'
    && Math.hypot(o.path[0][1] - x, o.path[0][2] - y) < 1e-6);

test('derived points match core/pose/derived.py', () => {
    for (const c of V.cases) {
        const P = S.fromLandmarks(c.rows, { mirroredNames: false, aspect: c.aspect });
        for (const [name, [x, y]] of Object.entries(c.derived)) {
            assert.ok(Math.abs(P[name].x - x) < 1e-6 && Math.abs(P[name].y - y) < 1e-6,
                `${c.name}: ${name} JS (${P[name].x}, ${P[name].y}) vs Python (${x}, ${y})`);
        }
    }
});

test('mirrored camera names give the same patient-side figure', () => {
    for (const c of V.cases) {
        const mirroredRows = S.NAMES.map(n => c.rows[IDX[swapName(n)]]);   // as MediaPipe sees a flipped frame
        const A = S.fromLandmarks(c.rows, { mirroredNames: false, aspect: c.aspect });
        const B = S.fromLandmarks(mirroredRows, { mirroredNames: true, aspect: c.aspect });
        for (const n of ['left_elbow', 'right_knee', 'neck_top', 'mid_spine', 'head_center']) {
            assert.ok(Math.abs(A[n].x - B[n].x) < 1e-12 && Math.abs(A[n].y - B[n].y) < 1e-12, `${c.name}: ${n}`);
        }
    }
});

test('joint angle labels match core/pose/angles.py', () => {
    for (const c of V.cases) {
        const P = S.fromLandmarks(c.rows, { mirroredNames: false, aspect: c.aspect });
        const ctx = fakeCtx(Math.round(600 * c.aspect), 600);
        const got = S.drawAngleLabels(ctx, P, V.angle_joints, ['left', 'right'],
            { map: S.frameMapper(ctx.canvas.width, ctx.canvas.height), minVis: 0 });
        for (const [key, deg] of Object.entries(c.angles)) {
            assert.ok(Math.abs(got[key] - deg) < 0.05, `${c.name}: ${key} JS ${got[key]} vs Python ${deg}`);
        }
        assert.ok(ctx.ops.some(o => o.kind === 'text' && /°$/.test(o.text)), 'a label is drawn');
    }
});

test('colour rule: patient left = pink, right = blue', () => {
    const c = V.cases[0];
    const P = S.fromLandmarks(c.rows, { mirroredNames: false, aspect: c.aspect });
    const ctx = fakeCtx();
    const map = S.frameMapper(800, 600);
    S.draw(ctx, P, { map });
    for (const n of ['shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle']) {
        const [lx, ly] = map(P[`left_${n}`]), [rx, ry] = map(P[`right_${n}`]);
        assert.ok(dotsAt(ctx.ops, lx, ly).some(o => o.fill === PINK), `left_${n} pink`);
        assert.ok(dotsAt(ctx.ops, rx, ry).some(o => o.fill === BLUE), `right_${n} blue`);
    }
    assert.ok(ctx.ops.some(o => o.kind === 'fill' && o.path.some(p => p[0] === 'ellipse')), 'grey oval head');
});

test('video view keeps the face visible: head marker, no oval', () => {
    const c = V.cases[0];
    const P = S.fromLandmarks(c.rows, { mirroredNames: false, aspect: c.aspect });
    const ctx = fakeCtx();
    S.draw(ctx, P, { map: S.frameMapper(800, 600), head: 'marker', onImage: true });
    assert.ok(!ctx.ops.some(o => o.path && o.path.some(p => p[0] === 'ellipse')));
});

test('hidden points are not drawn; held points are faded, dashed and hollow', () => {
    const c = V.cases[0];
    const states = new Array(33).fill(1);
    states[IDX.left_wrist] = 0;       // hidden
    states[IDX.right_elbow] = 2;      // held
    const P = S.fromLandmarks(c.rows, { mirroredNames: false, aspect: c.aspect, states });
    const ctx = fakeCtx();
    const map = S.frameMapper(800, 600);
    S.draw(ctx, P, { map });
    const [wx, wy] = map(P.left_wrist);
    assert.equal(dotsAt(ctx.ops, wx, wy).length, 0, 'hidden wrist not drawn');
    const [ex, ey] = map(P.right_elbow);
    const held = dotsAt(ctx.ops, ex, ey);
    assert.ok(held.length && held.every(o => o.alpha < 1 && o.fill === '#ffffff'), 'held elbow: faded hollow ring');
    assert.ok(ctx.ops.some(o => o.kind === 'stroke' && o.dash.length && o.alpha < 1), 'held bones dashed + faded');
    // everything hidden -> no figure at all
    assert.equal(S.fromLandmarks(c.rows, { aspect: c.aspect, states: new Array(33).fill(0) }), null);
});

test('hands follow the colour rule and land on their own pixels', () => {
    const hand = (x0) => Array.from({ length: 21 }, (_, i) => [x0 + 0.01 * (i % 5), 0.5 - 0.02 * Math.floor(i / 4)]);
    const ctx = fakeCtx(800, 600);
    S.drawHands(ctx, [{ side: 'left', pts: hand(0.3) }, { side: 'right', pts: hand(0.6) }]);
    const lw = dotsAt(ctx.ops, 0.3 * 800, 0.5 * 600), rw = dotsAt(ctx.ops, 0.6 * 800, 0.5 * 600);
    assert.ok(lw.length && lw.every(o => o.fill === PINK), 'left wrist pink, at its own pixel');
    assert.ok(rw.length && rw.every(o => o.fill === BLUE), 'right wrist blue, at its own pixel');
    const coords = ctx.ops.flatMap(o => (o.path || []).flatMap(p => p.slice(1)));
    assert.ok(coords.length && coords.every(Number.isFinite), 'no NaN coordinates');
});

test('normalised view keeps every visible point inside the canvas', () => {
    for (const c of V.cases) {
        const P = S.fromLandmarks(c.rows, { mirroredNames: false, aspect: c.aspect });
        const map = S.normalisedMapper(P, 300, 380, c.aspect);
        for (const [n, p] of Object.entries(P)) {
            if (n[0] === '_' || p.v < 0.5) continue;
            const [x, y] = map(p);
            assert.ok(x >= 0 && x <= 300 && y >= 0 && y <= 380, `${c.name}: ${n} at (${x.toFixed(1)}, ${y.toFixed(1)})`);
        }
    }
});

test('spine is drawn as the calculated curve, straight when upright', () => {
    const up = V.cases.find(c => c.name === 'upright');
    const P = S.fromLandmarks(up.rows, { mirroredNames: false, aspect: up.aspect });
    const xs = P._spine.map(p => p.x);
    assert.ok(Math.max(...xs) - Math.min(...xs) < 1e-9, 'upright: straight vertical spine');
    const bend = V.cases.find(c => c.name === 'side_bend');
    const Q = S.fromLandmarks(bend.rows, { mirroredNames: false, aspect: bend.aspect });
    const a = Q._spine[0], b = Q._spine[16], m = Q._spine[8];
    const chordX = a.x + (b.x - a.x) * 0.5;
    assert.ok(Math.abs(m.x - chordX) > 0.002, 'side bend: spine curves off the straight line');
});
