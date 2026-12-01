// A running session survives a page refresh.
//
// The server keeps everything that matters while the page reloads: the rep count and per-rep
// scores (exercise), the game state and its clock (game) and the keypoint recording. The page
// keeps only what it needs to pick that up again in sessionStorage (this tab only, gone when
// the tab is closed): which patient / exercise / game, when the session started, the time set,
// and the few things that live in the page (5-second timeline, cue log, Rehab Runner tally).
// On load: same choices back on the form, camera on again, clocks continue from the real
// start time. If the time ran out while the page was reloading, the session ends and is
// saved as usual. Nothing here is video: only these numbers.
(function () {
    const KEY = 'nm.activeSession';
    const MAX_AGE_MS = 30 * 60 * 1000;          // the server keeps a user's live state ~30 min

    const $ = id => document.getElementById(id);
    const read = () => { try { return JSON.parse(sessionStorage.getItem(KEY) || 'null'); } catch (e) { return null; } };
    const write = v => { try { sessionStorage.setItem(KEY, JSON.stringify(v)); } catch (e) { /* storage blocked */ } };

    function snapshot() {
        const base = {
            v: 1, savedAt: Date.now(), mode: sessionMode,
            patient: $('sessionPatientSelect')?.value || '',
            start: sessionStartTime, recordingId: currentRecordingId,
        };
        if (sessionMode === 'game') {
            return Object.assign(base, {
                game: selectedGameId, duration: gameDurationTotal,
                targetToast: gameTargetToastShown,
                gameState: (typeof activeGame !== 'undefined' && activeGame.saveState) ? activeGame.saveState() : null,
            });
        }
        return Object.assign(base, {
            exercise: $('exerciseType')?.value || '', side: selectedSide,
            targetRom: $('targetRom')?.value || '', countdown: countdownTotal,
            durBtn: document.querySelector('#durationSelector .dur-btn.active')?.dataset.sec || null,
            customMin: $('customDurInput')?.value || null,
            seq: resetSeq, timeline: _timeline, cues: sessionCues, cuesSeen,
            goalAt: goalReachedAtSec,
        });
    }

    const NMResume = {
        save() { if (sessionActive && sessionStartTime) write(snapshot()); },
        clear() { try { sessionStorage.removeItem(KEY); } catch (e) { /* ignore */ } },
        peek: read,
    };
    window.NMResume = NMResume;

    // keep it current while a game runs (exercise sessions save on every clock tick)
    setInterval(() => NMResume.save(), 1000);
    window.addEventListener('pagehide', () => NMResume.save());

    async function waitFor(test, ms = 8000) {
        const t0 = Date.now();
        while (Date.now() - t0 < ms) {
            try { if (test()) return true; } catch (e) { /* not ready */ }
            await new Promise(r => setTimeout(r, 100));
        }
        return false;
    }
    const hasOption = (sel, v) => !!sel && [...sel.options].some(o => o.value === v);

    function setRunningUI(statusText) {
        $('startSessionBtn').style.display = 'none';
        $('stopSessionBtn').style.display = 'inline-block';
        $('statusText').textContent = statusText;
        $('statusDot').className = 'badge-dot recording';
        $('recIndicator').classList.add('active');
        if (typeof setConfigLocked === 'function') setConfigLocked(true);   // settings stay fixed until it stops
    }

    async function resumeExercise(s) {
        const ex = $('exerciseType');
        if (!(await waitFor(() => hasOption(ex, s.exercise)))) return false;
        if (ex.value !== s.exercise) { ex.value = s.exercise; ex.dispatchEvent(new Event('change')); }
        await new Promise(r => setTimeout(r, 300));                 // let the panel settle (sides, target range)
        const sideBtn = document.querySelector(`#sideSelector .dur-btn[data-side="${s.side}"]`);
        if (sideBtn && typeof selectSide === 'function') selectSide(sideBtn, s.side);
        if (s.targetRom) $('targetRom').value = s.targetRom;
        const durBtn = s.durBtn != null && document.querySelector(`#durationSelector .dur-btn[data-sec="${s.durBtn}"]`);
        if (durBtn) {
            document.querySelectorAll('#durationSelector .dur-btn').forEach(b => b.classList.remove('active'));
            durBtn.classList.add('active');
        }
        if (s.customMin) $('customDurInput').value = s.customMin;

        // the running session, exactly where it was
        countdownTotal   = s.countdown;
        sessionStartTime = s.start;
        elapsedSec       = Math.max(0, Math.floor((Date.now() - s.start) / 1000));
        countdownLeft    = Math.max(0, countdownTotal - elapsedSec);
        _timeline        = Array.isArray(s.timeline) ? s.timeline : [];
        sessionCues      = Array.isArray(s.cues) ? s.cues : [];
        cuesSeen         = s.cuesSeen || 0;
        goalReachedAtSec = s.goalAt ?? null;
        goalReachedAt    = s.goalAt != null ? performance.now() : 0;
        sessionEndedBy   = 'manual'; sessionPlan = null;
        currentRecordingId = s.recordingId || null;
        resetSeq = s.seq || 0; resetDoneAt = 0;
        sessionActive = true; repsSyncReady = true;

        // the server's rep count / per-rep scores before the clock can end anything
        try {
            const r = await fetch('/api/pose_data', { credentials: 'same-origin' });
            if (r.ok) handlePoseData(await r.json(), true);
        } catch (e) { console.warn('resume: pose_data', e); }
        renderCues();

        setRunningUI('Session Active');
        $('timerRing').classList.add('active');
        updateTimerRing();
        startExerciseClocks();
        return true;
    }

    async function resumeGame(s) {
        const modeBtn = document.querySelector('#modeSelector .dur-btn[data-mode="game"]');
        if (modeBtn && sessionMode !== 'game') selectSessionMode(modeBtn, 'game');
        const gt = $('gameType');
        if (!(await waitFor(() => hasOption(gt, s.game)))) return false;
        if (gt.value !== s.game) { gt.value = s.game; onGameTypeChange(); }
        const durBtn = document.querySelector(`#gameDurationSelector .dur-btn[data-sec="${s.duration || 0}"]`);
        if (durBtn) selectGameDuration(durBtn, s.duration || 0);

        sessionStartTime = s.start;
        currentRecordingId = s.recordingId || null;
        gameFinishHandled = false;
        gameTargetToastShown = !!s.targetToast;
        sessionActive = true;
        setRunningUI('Session Active');
        $('remainingTimer').textContent = '--:--';
        showGameCanvas();
        if (s.gameState && activeGame.restoreState) activeGame.restoreState(s.gameState);
        lastGameWsAt = 0;
        gamePollInterval = setInterval(pollGameStatus, 1000);    // the server's game clock drives the rest
        return true;
    }

    async function resume() {
        const s = read();
        if (!s || s.v !== 1 || !s.start || !s.patient) return;
        if (Date.now() - (s.savedAt || 0) > MAX_AGE_MS) { NMResume.clear(); return; }

        const pt = $('sessionPatientSelect');
        if (!(await waitFor(() => hasOption(pt, s.patient)))) { NMResume.clear(); return; }
        pt.value = s.patient;
        pt.dispatchEvent(new Event('change'));

        const ok = s.mode === 'game' ? await resumeGame(s) : await resumeExercise(s);
        if (!ok) { NMResume.clear(); showToast('Could not continue the previous session', 'error'); return; }
        NMResume.save();
        showToast('Session continued after refresh', 'success', 3000);

        if (s.mode !== 'game' && s.targetRom) $('targetRom').value = s.targetRom;   // a prefill must not change it mid-session
        if (!cameraActive) {
            try { await startCamera(); } catch (e) { console.warn('resume: camera', e); }
        }
        if (!cameraActive) showToast('Press "Start Camera" to keep tracking this session', 'error', 6000);
    }

    document.addEventListener('DOMContentLoaded', () => { setTimeout(resume, 0); });
})();
