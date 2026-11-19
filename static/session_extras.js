/* Session page additions (loaded after session.js):
 *  - ?patient=<id>&exercise=<name> preselect (links from the Exercises / patient pages)
 *  - target reps / ROM prefilled from this patient's last session of the same exercise,
 *    else the exercise config default (the therapist can still change them)
 *  - framing check before Start: warn when the body points the exercise needs are not tracked
 *  - privacy line: coordinates only, never video; whether the movement is kept for review
 */
(function () {
    'use strict';
    const $ = id => document.getElementById(id);
    let exercises = [];          // /api/exercises
    let patients = [];           // /api/patients
    const sessionsCache = {};    // patient id -> /api/sessions/{id}
    let touched = { reps: false, rom: false };   // the therapist typed a value: don't overwrite it

    const norm = s => String(s || '').trim().toLowerCase().replace(/\s+/g, ' ');
    function configFor(name) {
        const n = norm(name);
        return exercises.find(c => norm(c.name) === n || (c.legacy_names || []).some(l => norm(l) === n)) || null;
    }

    async function getJSON(url) {
        const r = await fetch(url, { credentials: 'same-origin' });
        if (!r.ok) throw new Error(r.status);
        return r.json();
    }

    function setHint(id, text) {
        const el = $(id);
        if (el) el.textContent = text || '';
    }

    async function prefillTargets() {
        if ((typeof sessionActive !== 'undefined') && sessionActive) return;
        const cfg = configFor($('exerciseType')?.value);
        const pid = $('sessionPatientSelect')?.value;
        let reps = cfg?.session?.target_reps ?? null;
        let rom = cfg?.rom_target?.default ?? null;
        let source = cfg ? 'Exercise default' : '';
        if (pid && cfg) {
            try {
                sessionsCache[pid] = sessionsCache[pid] || await getJSON(`/api/sessions/${encodeURIComponent(pid)}`);
                const last = sessionsCache[pid]
                    .filter(s => !s.is_game_session && configFor(s.exercise_type)?.id === cfg.id)
                    .sort((a, b) => new Date(b.start_time) - new Date(a.start_time))[0];
                if (last) {
                    if (last.total_reps) reps = last.total_reps;
                    if (last.target_rom) rom = last.target_rom;
                    source = `From last session (${new Date(last.start_time).toLocaleDateString()})`;
                }
            } catch (e) { /* keep the defaults */ }
        }
        if (reps != null && !touched.reps) $('targetReps').value = reps;
        if (rom != null && !touched.rom) {
            $('targetRom').value = rom;
            $('targetRom').dispatchEvent(new Event('change'));   // keeps the live ROM target in sync
        }
        const rng = cfg && cfg.rom_target && cfg.rom_target.min != null ? `Range ${cfg.rom_target.min}–${cfg.rom_target.max}°` : '';
        setHint('targetHint', [touched.reps || touched.rom ? '' : source, rng].filter(Boolean).join(' · '));
    }

    const VIEW = { side: 'film from the side', front: 'film from the front', any: 'front or side view' };

    // ---- the session panel follows the chosen exercise's config ----------------------
    // which body part the Left / Right buttons name
    const LIMB = { shoulder: 'arm', elbow: 'arm', hand: 'hand', lower_body: 'leg' };
    const SIDE_TEXT = { left: 'Left', right: 'Right', both: 'Both' };

    function applyPanel() {
        const cfg = configFor($('exerciseType')?.value);
        if (!cfg) return;
        if (typeof sessionActive !== 'undefined' && sessionActive) return;   // never change a running session

        // Side: only the sides this exercise allows; hidden when there is no choice
        const sides = cfg.sides && cfg.sides.length ? cfg.sides : ['both'];
        const limb = LIMB[cfg.category];
        const sideGroup = $('sideGroup');
        document.querySelectorAll('#sideSelector .dur-btn').forEach(b => {
            const s = b.dataset.side;
            b.style.display = sides.includes(s) ? '' : 'none';
            b.textContent = limb ? (s === 'both' ? `Both ${limb}s` : `${SIDE_TEXT[s]} ${limb}`) : SIDE_TEXT[s];
        });
        if (sideGroup) sideGroup.style.display = sides.length > 1 ? '' : 'none';
        if ($('sideLabel')) $('sideLabel').textContent = limb ? `Side (${limb})` : 'Side';
        const current = document.querySelector('#sideSelector .dur-btn.active')?.dataset.side;
        if (!sides.includes(current)) {
            const want = sides.includes('both') ? 'both' : sides.includes('right') ? 'right' : sides[0];
            const btn = document.querySelector(`#sideSelector .dur-btn[data-side="${want}"]`);
            if (btn && typeof selectSide === 'function') selectSide(btn, want);
        }

        // No rep target: every exercise session is timed and counts the reps done in that time
        if ($('repsGroup')) $('repsGroup').style.display = 'none';

        // Target: named after what is measured, limited to the exercise's range
        const rt = cfg.rom_target;
        if ($('romGroup')) $('romGroup').style.display = rt ? '' : 'none';
        if (rt) {
            if ($('romLabel')) $('romLabel').textContent = `Target ${(cfg.target_label || 'range of motion').toLowerCase()} (°)`;
            const inp = $('targetRom');
            if (rt.min != null) inp.min = rt.min;
            if (rt.max != null) inp.max = rt.max;
        }
    }
    function updateExerciseHint() {
        const el = $('exerciseHint');
        if (!el) return;
        const cfg = configFor($('exerciseType')?.value);
        if (!cfg) { el.textContent = ''; return; }
        const parts = [];
        if ((cfg.muscles || []).length) parts.push('Works: ' + cfg.muscles.join(', '));
        parts.push(`${VIEW[cfg.camera_view] || cfg.camera_view}, ${cfg.start_position}`);
        el.textContent = parts.join(' · ');
    }

    function updatePrivacy() {
        const el = $('privacyNote');
        if (!el) return;
        const p = patients.find(x => x.id === $('sessionPatientSelect')?.value);
        let consent = '';
        if (p) consent = p.keypoint_consent
            ? '<span class="pn-ok"><i class="fas fa-check-circle"></i> Consent on file: movement saved for review</span>'
            : '<span class="pn-warn"><i class="fas fa-info-circle"></i> No consent on file: movement not saved for review</span>';
        el.innerHTML = '<span><i class="fas fa-shield-alt"></i> Only body-point coordinates and angles are used. No video is recorded.</span>' + consent;
    }

    // Framing check: tracking text is set by session.js ("Good 95%", "Partial 60%", "Lost 10%").
    function framingProblem() {
        if ((typeof sessionMode !== 'undefined') && sessionMode === 'game') return null;
        if ((typeof cameraActive !== 'undefined') && !cameraActive) return null;   // session.js handles this
        const t = ($('trackingQuality')?.textContent || '').trim();
        if (!t || t === '--' || t.startsWith('Good')) return null;
        return t;
    }

    function wrapStart() {
        const orig = window.startSession;
        if (typeof orig !== 'function' || orig.__framed) return;
        const wrapped = function () {
            const rom = $('targetRom');
            if (rom && $('romGroup')?.style.display !== 'none' && rom.value !== '') {
                const v = +rom.value, lo = rom.min !== '' ? +rom.min : -Infinity, hi = rom.max !== '' ? +rom.max : Infinity;
                if (v < lo || v > hi) {
                    alert(`Target must be between ${rom.min}° and ${rom.max}° for this exercise.`);
                    rom.focus();
                    return;
                }
            }
            const problem = framingProblem();
            if (problem && $('sessionPatientSelect')?.value &&
                !confirm(`Tracking is ${problem}. Some body points this exercise needs are not visible.\n\n` +
                         'Step back so the whole body part is in frame, then start. Start anyway?')) return;
            return orig.apply(this, arguments);
        };
        wrapped.__framed = true;
        window.startSession = wrapped;
    }

    async function init() {
        wrapStart();
        ['targetReps', 'targetRom'].forEach(id => $(id)?.addEventListener('input', () => {
            touched[id === 'targetReps' ? 'reps' : 'rom'] = true; setHint('targetHint', '');
        }));
        try { exercises = await getJSON('/api/exercises'); } catch (e) { exercises = []; }
        try { patients = await getJSON('/api/patients'); } catch (e) { patients = []; }

        const qs = new URLSearchParams(location.search);
        const exSel = $('exerciseType');
        const wantEx = qs.get('exercise');
        if (wantEx && exSel && [...exSel.options].some(o => o.value === wantEx)) {
            exSel.value = wantEx;
            exSel.dispatchEvent(new Event('change'));
        }
        const pSel = $('sessionPatientSelect');
        const wantP = qs.get('patient') || qs.get('patient_id');
        if (wantP && pSel) {
            // session.js fills the patient list asynchronously; wait for the option to exist
            for (let i = 0; i < 40 && ![...pSel.options].some(o => o.value === wantP); i++)
                await new Promise(r => setTimeout(r, 100));
            if ([...pSel.options].some(o => o.value === wantP)) pSel.value = wantP;
        }

        exSel?.addEventListener('change', () => { touched = { reps: false, rom: false }; applyPanel(); prefillTargets(); updateExerciseHint(); });
        applyPanel();
        updateExerciseHint();
        pSel?.addEventListener('change', () => { touched = { reps: false, rom: false }; prefillTargets(); updatePrivacy(); });
        updatePrivacy();
        prefillTargets();
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
