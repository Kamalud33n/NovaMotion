// Stage 5: Me vs Baseline rep alignment (static/review/align.js). Run by tests/test_js_renderer.py.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const sandbox = { window: {}, Math };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(ROOT, 'static', 'review', 'align.js'), 'utf8'), sandbox);
const A = sandbox.window.NMAlign;

const mine = [{ start: 10, end: 14 }, { start: 20, end: 30 }, { start: 40, end: 42 }];
const base = [{ start_t: 1, end_t: 4 }, { start_t: 6, end_t: 8 }];

test('same phase of the matching baseline rep', () => {
    assert.equal(A.baselineTime(10, mine, base), 1);          // rep 1 start -> baseline rep 1 start
    assert.equal(A.baselineTime(12, mine, base), 2.5);        // half way
    assert.equal(A.baselineTime(25, mine, base), 7);          // rep 2 half way -> baseline rep 2 half way
    assert.equal(A.baselineTime(42, mine, base), 4);          // rep 3 end -> baseline rep 1 (cycles) end
});

test('between reps the baseline rests before the next matching rep', () => {
    assert.equal(A.baselineTime(5, mine, base), 1);
    assert.equal(A.baselineTime(17, mine, base), 6);
    assert.equal(A.baselineTime(50, mine, base), 6);          // after the 3rd rep, the "next" is rep 4 -> baseline rep 2 (3 % 2)
});

test('no baseline reps -> null; no patient reps -> rest pose', () => {
    assert.equal(A.baselineTime(3, mine, []), null);
    assert.equal(A.baselineTime(3, [], base), 1);
});

test('rep windows run rest-to-rest around each counted rep', () => {
    // two reps: rest 0, up to 100, back to 0; the counter ticks on the way up (at 80)
    const times = [], signal = [], counter = [];
    const wave = [0, 0, 40, 80, 100, 80, 40, 0, 0, 0, 40, 85, 100, 60, 10, 0];
    wave.forEach((v, i) => { times.push(i); signal.push(v); });
    let n = 0;
    wave.forEach((v, i) => { if (i === 3 || i === 11) n++; counter.push(n); });
    const w = A.repWindows(times, signal, counter);
    assert.equal(w.length, 2);
    assert.deepEqual([w[0].start, w[0].end, w[0].counted_at], [0, 7, 3]);    // first low point before / after
    assert.deepEqual([w[1].start, w[1].end, w[1].counted_at], [7, 15, 11]);
    // with these windows the baseline is at the same phase: just after rep 2 starts ->
    // just after baseline rep 2 starts (t = 7 itself is both rest poses: end of rep 1 / start of rep 2)
    assert.ok(Math.abs(A.baselineTime(7.5, w, base) - (6 + (0.5 / 8) * 2)) < 1e-9);
    // at rep 2's counted moment (on the way up) the baseline is part-way up too, not resting
    const bt = A.baselineTime(w[1].counted_at, w, base);
    assert.ok(bt > 6 && bt < 8);
});

test('rowAt finds the last row at or before t', () => {
    const times = [0, 0.5, 1.0, 1.5];
    assert.equal(A.rowAt(times, -1), 0);
    assert.equal(A.rowAt(times, 0.7), 1);
    assert.equal(A.rowAt(times, 9), 3);
    assert.equal(A.rowAt([], 1), -1);
});
