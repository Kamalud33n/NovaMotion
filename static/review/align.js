/* Me vs Baseline time alignment (review page). Pure functions, tested in tests/js/align.test.mjs.

   NMAlign.baselineTime(t, mySegments, baseReps)
       t           current time in the patient's session (s)
       mySegments  patient's reps [{start, end}] (s)
       baseReps    baseline's reps [{start_t, end_t}] (s)
   -> baseline time to show: during patient rep k at phase p (0..1) the baseline shows its rep
      (k mod n) at the same phase, so both figures are at the same point of the movement.
      Between reps the baseline holds its rest pose (the start of its next rep).
      Returns null when the baseline has no reps.                                             */
(function (root) {
    'use strict';

    function baselineTime(t, mySegments, baseReps) {
        if (!baseReps || !baseReps.length) return null;
        const segs = mySegments || [];
        const n = baseReps.length;
        for (let k = 0; k < segs.length; k++) {
            const s = segs[k];
            if (t >= s.start && t <= s.end) {
                const span = Math.max(1e-6, s.end - s.start);
                const phase = Math.min(1, Math.max(0, (t - s.start) / span));
                const b = baseReps[k % n];
                return b.start_t + phase * (b.end_t - b.start_t);
            }
        }
        // between reps: rest pose before the baseline rep that matches the patient's next rep
        let next = segs.findIndex(s => s.start > t);
        if (next < 0) next = segs.length;
        return baseReps[next % n].start_t;
    }

    /** Rest-to-rest window of each COUNTED rep, for alignment with the baseline's reps.
        The live counter ticks when the joint passes the target on the way up, so its segments
        run peak-to-peak; here each counted rep runs from the lowest point before that tick to
        the lowest point after it (before the next tick). times / signal / counter: per row. */
    function repWindows(times, signal, counter) {
        const cross = [];
        for (let i = 1; i < counter.length; i++) {
            if (counter[i - 1] >= 0 && counter[i] > counter[i - 1]) cross.push(i);
        }
        const argmin = (a, b) => {
            let best = -1;
            for (let i = a; i <= b; i++) {
                const v = signal[i];
                if (v == null || !isFinite(v)) continue;
                if (best < 0 || v < signal[best]) best = i;
            }
            return best < 0 ? a : best;
        };
        return cross.map((c, k) => {
            const lo = k ? cross[k - 1] : 0;
            const hi = k + 1 < cross.length ? cross[k + 1] : times.length - 1;
            const s = argmin(lo, c), e = argmin(c, hi);
            return { start: times[s], end: times[e], counted_at: times[c] };
        });
    }

    /** Index of the row whose time is the last one <= t (rows sorted by time). */
    function rowAt(times, t) {
        let lo = 0, hi = times.length - 1;
        if (hi < 0) return -1;
        while (lo < hi) {
            const mid = (lo + hi + 1) >> 1;
            if (times[mid] <= t) lo = mid; else hi = mid - 1;
        }
        return lo;
    }

    root.NMAlign = { baselineTime, repWindows, rowAt };
})(typeof window !== 'undefined' ? window : globalThis);
