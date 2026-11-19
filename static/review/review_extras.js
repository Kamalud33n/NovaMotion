/* Review page additions: therapist notes for this session, and the patient's earlier
 * sessions of the same exercise (with the change against this one). */
(function () {
    'use strict';
    const $ = id => document.getElementById(id);
    const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    const qs = new URLSearchParams(location.search);
    const pid = qs.get('patient'), sid = qs.get('session');
    let saved = '';

    function noteMeta(n) {
        if (!n) return 'Not saved yet';
        const when = n.at ? new Date(n.at).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : '';
        return `Saved ${when}${n.by_name ? ' by ' + n.by_name : ''}`;
    }

    function delta(now, then, unit) {
        if (now == null || then == null) return '';
        const d = Math.round(now - then);
        if (!d) return '<span class="ex-delta flat">same</span>';
        return `<span class="ex-delta ${d > 0 ? 'up' : 'down'}">${d > 0 ? '+' : ''}${d}${unit}</span>`;
    }

    function renderEarlier(r) {
        const body = $('earlierRows');
        const list = r.earlier || [];
        if (!list.length) {
            body.innerHTML = '<tr><td colspan="5" class="ex-empty">No earlier sessions of this exercise.</td></tr>';
            return;
        }
        const pct = v => v == null ? '<span class="muted">–</span>' : Math.round(v) + '%';
        body.innerHTML = list.map(e => `<tr>
            <td><strong>${new Date(e.date).toLocaleDateString()}</strong></td>
            <td class="num">${e.completed_reps ?? 0}${e.total_reps ? `<span class="muted">/${e.total_reps}</span>` : ''}</td>
            <td class="num">${pct(e.accuracy)} ${delta(r.accuracy_percentage, e.accuracy, '')}</td>
            <td class="num">${pct(e.match)}</td>
            <td class="num"><a href="/review?patient=${encodeURIComponent(pid)}&session=${encodeURIComponent(e.session_id)}">Open</a></td>
        </tr>`).join('');
        $('earlierHint').textContent = 'Change shown is this session minus that one';
    }

    async function saveNote() {
        const text = $('noteText').value;
        const btn = $('noteSave');
        btn.disabled = true; btn.textContent = 'Saving…';
        try {
            const r = await fetch(`/api/sessions/${encodeURIComponent(pid)}/${encodeURIComponent(sid)}/notes`, {
                method: 'PUT', credentials: 'same-origin',
                headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text })
            });
            const d = await r.json();
            if (!r.ok) throw new Error(d.detail || r.status);
            saved = text.trim();
            $('noteMeta').textContent = noteMeta(d.notes);
        } catch (e) {
            $('noteMeta').textContent = 'Could not save: ' + e.message;
        } finally {
            btn.textContent = 'Save note'; btn.disabled = $('noteText').value.trim() === saved;
        }
    }

    async function init() {
        if (!pid || !sid || !$('noteText')) return;
        $('noteText').addEventListener('input', () => { $('noteSave').disabled = $('noteText').value.trim() === saved; });
        $('noteSave').addEventListener('click', saveNote);
        try {
            const r = await (await fetch(`/api/sessions/${encodeURIComponent(pid)}/${encodeURIComponent(sid)}/review`,
                                         { credentials: 'same-origin' })).json();
            saved = (r.notes && r.notes.text) || '';
            $('noteText').value = saved;
            $('noteMeta').textContent = noteMeta(r.notes);
            renderEarlier(r);
        } catch (e) {
            $('earlierRows').innerHTML = '<tr><td colspan="5" class="ex-empty">Could not load earlier sessions.</td></tr>';
        }
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
