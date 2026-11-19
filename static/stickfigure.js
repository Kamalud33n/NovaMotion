/* Stick-figure renderer shared by the session page (live) and the review page (replay).

   Style: tapered outlined grey bones, joint dots coloured by side (pink = patient's LEFT, blue =
   patient's RIGHT), grey oval head on a neck, soft floor shadow. Body connections: collarbones to the neck,
   a V-shaped chest down to the spine, the calculated spine curve to the pelvis, pelvis to both hips, hands, and
   foot triangles (ankle, heel, toe). Coordinates only: this file never sees an image.

   NMStick.fromLandmarks(rows, { mirroredNames, aspect })  -> named points (patient sides) + derived points
       rows: 33 x [x, y, ..., visibility] (0..1 of the frame), MediaPipe order.
       mirroredNames: true for the live stream (frame flipped before inference, so MediaPipe's
       left_* is the patient's right); false for recordings read with sides=patient.
       aspect: frame width / height (needed to place the top of the neck square to the shoulders).
   NMStick.draw(ctx, points, opts)                      -> one figure
       opts.head: 'oval' (avatar / review) | 'marker' (over the camera picture: keeps the face visible)
       opts.onImage: true when drawn over the camera picture (light bones with a dark edge)
   NMStick.drawAngleLabels(ctx, points, joints, sides, opts) -> angle labels at the measured joints
   NMStick.hiddenParts(points, names, minVis)          -> ['hips', 'knees', ...] below minVis
   NMStick.frameMapper(w, h) / NMStick.normalisedMapper(points, w, h, aspect) -> opts.map

   Derived points use the same definitions as core/pose/derived.py: the spine curve is calculated
   from the hip and shoulder lines, and the top of the neck follows the shoulders (not the head),
   so tilting only the head moves only the head.                                             */
(function () {
    'use strict';

    const NAMES = [
        'nose', 'left_eye_inner', 'left_eye', 'left_eye_outer', 'right_eye_inner', 'right_eye',
        'right_eye_outer', 'left_ear', 'right_ear', 'mouth_left', 'mouth_right',
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist',
        'left_pinky', 'right_pinky', 'left_index', 'right_index', 'left_thumb', 'right_thumb',
        'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle',
        'left_heel', 'right_heel', 'left_foot_index', 'right_foot_index',
    ];
    const swapName = (n) => n.startsWith('left_') ? 'right_' + n.slice(5)
        : n.startsWith('right_') ? 'left_' + n.slice(6) : n;

    const COLORS = {
        left: '#E07FA0', right: '#2F86E0',
        bone: '#5F6368',          // on the light stage
        boneOnImage: '#F2F4F7',   // over the camera picture
        edgeOnImage: 'rgba(0,0,0,.45)',
        head: '#6B7075', joint: '#ffffff',
    };
    const NECK_RATIO = 0.3;       // neck length = 0.3 x shoulder width (core/pose/derived.py)

    // [from, to, width factor, shape]: 'bone' = tapered outline (widest near `from`), 'line' = thin line.
    // The spine itself is drawn as the calculated curve (see fromLandmarks).
    const BONES = [
        // head / neck
        ['neck_base', 'neck_top', 0.7, 'bone'], ['neck_top', 'head_center', 0.5, 'line'],
        // collarbones + V-shaped chest
        ['neck_base', 'left_shoulder', 0.6, 'bone'], ['neck_base', 'right_shoulder', 0.6, 'bone'],
        ['left_shoulder', 'thoracic', 0.6, 'bone'], ['right_shoulder', 'thoracic', 0.6, 'bone'],
        // pelvis
        ['lumbar', 'left_hip', 0.6, 'bone'], ['lumbar', 'right_hip', 0.6, 'bone'],
        ['left_hip', 'right_hip', 0.5, 'line'],
        // arms + hands
        ['left_shoulder', 'left_elbow', 1, 'bone'], ['left_elbow', 'left_wrist', 0.9, 'bone'],
        ['left_wrist', 'left_hand', 0.7, 'bone'],
        ['right_shoulder', 'right_elbow', 1, 'bone'], ['right_elbow', 'right_wrist', 0.9, 'bone'],
        ['right_wrist', 'right_hand', 0.7, 'bone'],
        // legs + foot triangles
        ['left_hip', 'left_knee', 1.1, 'bone'], ['left_knee', 'left_ankle', 1, 'bone'],
        ['left_ankle', 'left_heel', 0.6, 'line'], ['left_heel', 'left_foot_index', 0.6, 'line'],
        ['left_ankle', 'left_foot_index', 0.6, 'line'],
        ['right_hip', 'right_knee', 1.1, 'bone'], ['right_knee', 'right_ankle', 1, 'bone'],
        ['right_ankle', 'right_heel', 0.6, 'line'], ['right_heel', 'right_foot_index', 0.6, 'line'],
        ['right_ankle', 'right_foot_index', 0.6, 'line'],
    ];
    const SPINE_FRACTIONS = { lumbar: 0.25, mid_spine: 0.5, thoracic: 0.75 };
    const JOINTS = [   // [name, size factor]
        ['left_shoulder', 1], ['right_shoulder', 1], ['left_elbow', 1], ['right_elbow', 1],
        ['left_wrist', 0.9], ['right_wrist', 0.9], ['left_hip', 1], ['right_hip', 1],
        ['left_knee', 1], ['right_knee', 1], ['left_ankle', 0.9], ['right_ankle', 0.9],
        ['left_hand', 0.6], ['right_hand', 0.6], ['left_foot_index', 0.6], ['right_foot_index', 0.6],
    ];
    const PART_LABEL = {
        shoulder: 'shoulders', elbow: 'elbows', wrist: 'wrists', hip: 'hips', knee: 'knees',
        ankle: 'feet', heel: 'feet', foot_index: 'feet', ear: 'head', eye: 'head', nose: 'head',
    };
    const sideOf = (n) => n.startsWith('left_') ? 'left' : n.startsWith('right_') ? 'right' : 'center';

    /* opts.states (optional, same order as rows): Stage 3 stabiliser state per landmark
       (core/filters/stabilizer.py): 1 = visible, 2 = held (briefly hidden, last good position:
       drawn faded), 0 = hidden (not drawn). With states, visibility no longer decides. */
    function fromLandmarks(rows, opts) {
        const mirrored = !!(opts && opts.mirroredNames);
        const a = (opts && opts.aspect) || 1;
        const states = opts && opts.states;
        const P = {};
        let any = false;
        for (let i = 0; i < NAMES.length; i++) {
            const r = rows[i];
            if (!r || r[0] == null || r[1] == null) return null;          // missing frame
            const name = mirrored ? swapName(NAMES[i]) : NAMES[i];
            let v = r.length > 2 && r[r.length - 1] != null ? +r[r.length - 1] : 1;
            let h = false;
            if (states) {
                const s = states[i];
                v = s === 1 ? 1 : s === 2 ? 0.6 : 0;
                h = s === 2;
            }
            if (v > 0) any = true;
            P[name] = { x: +r[0], y: +r[1], v, h };
        }
        if (states && !any) return null;                                   // everything hidden
        const mid = (p, q) => ({ x: (p.x + q.x) / 2, y: (p.y + q.y) / 2, v: Math.min(p.v, q.v), h: p.h || q.h });
        const visMean = (names) => {
            let use = names.map(n => P[n]).filter(p => p.v >= 0.5);
            if (!use.length) use = names.map(n => P[n]);
            return { x: use.reduce((s, p) => s + p.x, 0) / use.length,
                     y: use.reduce((s, p) => s + p.y, 0) / use.length,
                     v: Math.max(...use.map(p => p.v)), h: use.some(p => p.h) };
        };
        P.pelvis_center = mid(P.left_hip, P.right_hip);
        P.neck_base = mid(P.left_shoulder, P.right_shoulder);
        // Spine curve (same as core/pose/derived.py spine_point): leaves the pelvis square to the
        // hip line, reaches the neck square to the shoulder line. Worked out in equal units (x * aspect).
        const upOf = (l, r) => {
            const sx = (r.x - l.x) * a, sy = r.y - l.y, n = Math.hypot(sx, sy) || 1e-9;
            let ux = sy / n, uy = -sx / n;
            if (uy > 0) { ux = -ux; uy = -uy; }
            return [ux, uy];
        };
        const uh = upOf(P.left_hip, P.right_hip), us = upOf(P.left_shoulder, P.right_shoulder);
        const p0 = [P.pelvis_center.x * a, P.pelvis_center.y], p1 = [P.neck_base.x * a, P.neck_base.y];
        const L = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
        const spineVis = Math.min(P.pelvis_center.v, P.neck_base.v);
        const spineHeld = P.pelvis_center.h || P.neck_base.h;
        const spineAt = (t) => {
            const h00 = 2 * t ** 3 - 3 * t ** 2 + 1, h10 = t ** 3 - 2 * t ** 2 + t;
            const h01 = -2 * t ** 3 + 3 * t ** 2, h11 = t ** 3 - t ** 2;
            const x = h00 * p0[0] + h10 * uh[0] * L + h01 * p1[0] + h11 * us[0] * L;
            const y = h00 * p0[1] + h10 * uh[1] * L + h01 * p1[1] + h11 * us[1] * L;
            return { x: x / a, y, v: spineVis, h: spineHeld };
        };
        for (const [name, t] of Object.entries(SPINE_FRACTIONS)) P[name] = spineAt(t);
        P._spine = [];                                       // drawing only: the curve itself
        for (let i = 0; i <= 16; i++) P._spine.push(spineAt(i / 16));
        // skull centre: between the ears when both are visible
        const ears = mid(P.left_ear, P.right_ear);
        P.head_center = ears.v >= 0.5 ? ears : visMean(['nose', 'left_ear', 'right_ear']);
        // top of the neck: square to the shoulder line (in equal units), pointing up
        const sx = (P.right_shoulder.x - P.left_shoulder.x) * a, sy = P.right_shoulder.y - P.left_shoulder.y;
        const sw = Math.hypot(sx, sy) || 1e-9;
        let ux = sy / sw, uy = -sx / sw;
        if (uy > 0) { ux = -ux; uy = -uy; }
        P.neck_top = { x: P.neck_base.x + (ux * sw * NECK_RATIO) / a, y: P.neck_base.y + uy * sw * NECK_RATIO,
                       v: Math.min(P.left_shoulder.v, P.right_shoulder.v), h: P.left_shoulder.h || P.right_shoulder.h };
        P.face_center = visMean(['nose', 'left_eye', 'right_eye', 'mouth_left', 'mouth_right']);
        // drawing-only: a hand point between the index and pinky knuckles
        for (const s of ['left', 'right']) {
            const h = mid(P[`${s}_index`], P[`${s}_pinky`]);
            P[`${s}_hand`] = { x: h.x, y: h.y, v: Math.min(h.v, P[`${s}_wrist`].v), h: h.h || P[`${s}_wrist`].h };
        }
        P._aspect = a;
        return P;
    }

    // map(p) -> [px, py] in canvas pixels
    const frameMapper = (w, h) => (p) => [p.x * w, p.y * h];

    /* Hip-centred, torso-scaled view (for comparing two people): pelvis at a fixed spot, torso
       (pelvis -> neck) drawn at `torsoFrac` of the canvas height. aspect = frame width / height. */
    function normalisedMapper(P, w, h, aspect, torsoFrac) {
        const tf = torsoFrac || 0.28;
        const a = aspect || 1;
        const pc = P.pelvis_center, nb = P.neck_base;
        let torsoPx = h * tf;
        // anchor point, where it goes on the canvas, and pixels per unit
        let anchor, ax, ay, s;
        if (pc.v >= 0.5 && nb.v >= 0.5) {
            const torso = Math.hypot((nb.x - pc.x) * a, nb.y - pc.y) || 0.25;
            anchor = pc; ax = w / 2; ay = h * 0.56; s = torsoPx / torso;
        } else {
            // hips out of view: MediaPipe only guesses them, so anchor on the neck instead and
            // scale by shoulder width (a torso is roughly 1.25 shoulder widths long)
            const ls = P.left_shoulder, rs = P.right_shoulder;
            const sw = Math.hypot((ls.x - rs.x) * a, ls.y - rs.y) || 0.2;
            anchor = nb; ax = w / 2; ay = h * 0.56 - torsoPx; s = torsoPx / (sw * 1.25);
        }
        // zoom out if a visible part (e.g. a raised arm) would leave the canvas
        const m = Math.min(w, h) * 0.06;
        let k = 1;
        for (const key of Object.keys(P)) {
            const p = P[key];
            if (key[0] === '_' || !p || p.v < 0.5) continue;
            const dx = (p.x - anchor.x) * a * s, dy = (p.y - anchor.y) * s;
            if (dx > 0) k = Math.min(k, (w - m - ax) / dx); else if (dx < 0) k = Math.min(k, (m - ax) / dx);
            if (dy > 0) k = Math.min(k, (h - m - ay) / dy); else if (dy < 0) k = Math.min(k, (m * 2 - ay) / dy);
        }
        k = Math.max(0.35, Math.min(1, k));
        s *= k; torsoPx *= k;
        const map = (p) => [ax + (p.x - anchor.x) * a * s, ay + (p.y - anchor.y) * s];
        map.unit = torsoPx * 0.55;
        return map;
    }

    function draw(ctx, P, opts) {
        if (!P) return;
        const o = Object.assign({ minVis: 0.5, alpha: 1, mono: null, unit: null, head: 'oval', onImage: false }, opts);
        const map = o.map || frameMapper(ctx.canvas.width, ctx.canvas.height);
        const xy = {};
        for (const k of Object.keys(P)) if (k[0] !== '_') xy[k] = map(P[k]);
        // size from the body: shoulder width, or torso length when side-on
        const sw = Math.hypot(xy.left_shoulder[0] - xy.right_shoulder[0], xy.left_shoulder[1] - xy.right_shoulder[1]);
        const torso = (P.pelvis_center.v >= o.minVis && P.neck_base.v >= o.minVis)
            ? Math.hypot(xy.neck_base[0] - xy.pelvis_center[0], xy.neck_base[1] - xy.pelvis_center[1]) : 0;
        const unit = o.unit || map.unit || Math.max(18, Math.min(160, Math.max(sw, torso * 0.55) || 60));
        const lineW = Math.max(1, unit * 0.028), dotR = Math.max(2.5, unit * 0.075);
        const boneColor = o.mono || (o.onImage ? COLORS.boneOnImage : COLORS.bone);
        const boneFill = o.mono ? 'rgba(255,255,255,0)' : (o.onImage ? 'rgba(255,255,255,.22)' : 'rgba(255,255,255,.65)');
        const visible = (n) => P[n] && P[n].v >= o.minVis;

        ctx.save();
        ctx.globalAlpha = o.alpha;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';

        // soft floor shadow under the feet (light stage only)
        if (!o.onImage && !o.mono && visible('left_ankle') && visible('right_ankle')) {
            const fy = Math.max(xy.left_ankle[1], xy.right_ankle[1]) + unit * 0.12;
            const fx = (xy.left_ankle[0] + xy.right_ankle[0]) / 2;
            const half = Math.abs(xy.left_ankle[0] - xy.right_ankle[0]) / 2 + unit * 0.55;
            const g = ctx.createRadialGradient(fx, fy, 0, fx, fy, half);
            g.addColorStop(0, 'rgba(0,0,0,.14)'); g.addColorStop(1, 'rgba(0,0,0,0)');
            ctx.fillStyle = g;
            ctx.beginPath(); ctx.ellipse(fx, fy, half, unit * 0.14, 0, 0, 2 * Math.PI); ctx.fill();
        }

        // tapered bone: two lines that widen near the start of the bone and meet at both joints
        const bonePath = (A, B, f) => {
            const dx = B[0] - A[0], dy = B[1] - A[1], len = Math.hypot(dx, dy);
            if (len < 1) return false;
            const nx = -dy / len, ny = dx / len;
            const hw = Math.min(len * 0.085, unit * 0.1) * f + lineW * 0.6;
            const mx = A[0] + dx * 0.25, my = A[1] + dy * 0.25;
            ctx.beginPath();
            ctx.moveTo(A[0], A[1]);
            ctx.lineTo(mx + nx * hw, my + ny * hw);
            ctx.lineTo(B[0], B[1]);
            ctx.lineTo(mx - nx * hw, my - ny * hw);
            ctx.closePath();
            return true;
        };
        const spineOk = visible('pelvis_center') && visible('neck_base') && P._spine;
        // held parts (briefly hidden, last good position): faded and dashed, so they read as estimated
        const heldStyle = (held) => {
            ctx.globalAlpha = o.alpha * (held ? 0.45 : 1);
            ctx.setLineDash(held ? [lineW * 3, lineW * 3] : []);
        };
        const strokeAll = (color, extra) => {
            ctx.strokeStyle = color;
            for (const [a, b, f, shape] of BONES) {
                if (!visible(a) || !visible(b)) continue;                  // never draw a guessed part
                heldStyle(P[a].h || P[b].h);
                ctx.lineWidth = lineW * (shape === 'line' ? 1.4 : 1) + extra;
                if (shape === 'bone') {
                    if (!bonePath(xy[a], xy[b], f)) continue;
                    if (extra === 0) { ctx.fillStyle = boneFill; ctx.fill(); }
                    ctx.stroke();
                } else {
                    ctx.beginPath(); ctx.moveTo(xy[a][0], xy[a][1]); ctx.lineTo(xy[b][0], xy[b][1]); ctx.stroke();
                }
            }
            if (spineOk) {                                   // the calculated spine curve
                heldStyle(P.pelvis_center.h || P.neck_base.h);
                ctx.lineWidth = lineW * 1.8 + extra;
                ctx.beginPath();
                P._spine.forEach((p, i) => { const q = map(p); if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
                ctx.stroke();
            }
            heldStyle(false);
        };
        if (o.onImage && !o.mono) strokeAll(COLORS.edgeOnImage, lineW * 1.6);   // dark edge so bones read on any picture
        strokeAll(boneColor, 0);
        if (spineOk && !o.mono) {                            // small vertebra marks at lumbar / mid / thoracic
            ctx.fillStyle = boneColor;
            for (const n of Object.keys(SPINE_FRACTIONS)) {
                ctx.beginPath(); ctx.arc(xy[n][0], xy[n][1], dotR * 0.38, 0, 2 * Math.PI); ctx.fill();
            }
        }

        // head
        if (visible('head_center')) {
            const hc = xy.head_center;
            ctx.globalAlpha = o.alpha * (P.head_center.h ? 0.45 : 1);
            if (o.head === 'marker') {
                ctx.fillStyle = COLORS.joint;
                ctx.strokeStyle = o.mono || COLORS.head;
                ctx.lineWidth = Math.max(1.5, dotR * 0.4);
                ctx.beginPath(); ctx.arc(hc[0], hc[1], dotR * 0.9, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
            } else {
                // oval turned with the head: its axis runs from the top of the neck through the skull centre
                let ang = 0;
                if (visible('neck_top')) {
                    const nt = xy.neck_top;
                    ang = Math.atan2(hc[0] - nt[0], -(hc[1] - nt[1]));
                }
                ctx.save();
                ctx.translate(hc[0], hc[1]);
                ctx.rotate(ang);
                ctx.fillStyle = o.mono || COLORS.head;
                ctx.beginPath(); ctx.ellipse(0, -unit * 0.12, unit * 0.3, unit * 0.4, 0, 0, 2 * Math.PI); ctx.fill();
                ctx.restore();
            }
        }

        // joint dots, coloured by side
        if (!o.mono) {
            ctx.lineWidth = Math.max(1, dotR * 0.35);
            for (const [n, f] of JOINTS) {
                if (!visible(n)) continue;
                const color = COLORS[sideOf(n)];
                const held = P[n].h;
                ctx.globalAlpha = o.alpha * (held ? 0.6 : 1);
                ctx.fillStyle = held ? COLORS.joint : color;              // held joint: hollow ring
                ctx.strokeStyle = held ? color : (o.onImage ? COLORS.edgeOnImage : COLORS.joint);
                ctx.beginPath(); ctx.arc(xy[n][0], xy[n][1], dotR * f, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
            }
            ctx.globalAlpha = o.alpha;
        }
        ctx.restore();
    }

    /* Angle labels at the joints an exercise measures. joints: [{id, label, points: {left|right|center: [a, b, c]}}]
       (from /api/exercises "angle_joints"); sides: ['left', 'right'] to show. Angle at the middle point, in
       canvas pixels, i.e. the same 2D image angle the server measures. Returns {key: degrees}. */
    function drawAngleLabels(ctx, P, joints, sides, opts) {
        const out = {};
        if (!P || !joints) return out;
        const o = Object.assign({ minVis: 0.5 }, opts);
        const map = o.map || frameMapper(ctx.canvas.width, ctx.canvas.height);
        const W = ctx.canvas.width;
        const font = Math.round(Math.max(12, Math.min(22, W / 52)));
        ctx.save();
        ctx.font = `700 ${font}px Inter, -apple-system, sans-serif`;
        ctx.textBaseline = 'middle';
        const cx = map(P.neck_base)[0];
        for (const j of joints) {
            for (const [side, names] of Object.entries(j.points || {})) {
                if (side !== 'center' && !sides.includes(side)) continue;
                const pts = names.map(n => P[n]);
                if (pts.length !== 3 || pts.some(p => !p || p.v < o.minVis)) continue;
                const [a, b, c] = pts.map(map);
                const u = [a[0] - b[0], a[1] - b[1]], v = [c[0] - b[0], c[1] - b[1]];
                const nu = Math.hypot(u[0], u[1]), nv = Math.hypot(v[0], v[1]);
                if (nu < 1 || nv < 1) continue;
                const deg = Math.acos(Math.max(-1, Math.min(1, (u[0] * v[0] + u[1] * v[1]) / (nu * nv)))) * 180 / Math.PI;
                out[side === 'center' ? j.id : `${side}_${j.id}`] = deg;
                // label outside the angle (opposite both bones of this joint), so it never covers a limb
                const text = `${Math.round(deg)}°`;
                const tw = ctx.measureText(text).width, padX = font * 0.5, bh = font * 1.6, bw = tw + padX * 2 + font * 0.5;
                let dx = -(u[0] / nu + v[0] / nv), dy = -(u[1] / nu + v[1] / nv);
                let dn = Math.hypot(dx, dy);
                if (dn < 0.2) {                       // limb nearly straight: go sideways, away from the body
                    dx = -v[1] / nv; dy = v[0] / nv;
                    if ((b[0] - cx) * dx < 0) { dx = -dx; dy = -dy; }
                    dn = 1;
                }
                dx /= dn; dy /= dn;
                const reach = font * 0.9 + Math.abs(dx) * bw / 2 + Math.abs(dy) * bh / 2;
                let x = b[0] + dx * reach - bw / 2;
                let y = b[1] + dy * reach - bh / 2;
                x = Math.max(4, Math.min(W - bw - 4, x));
                y = Math.max(4, Math.min(ctx.canvas.height - bh - 4, y));
                ctx.globalAlpha = 0.9;
                ctx.fillStyle = '#0d1117';
                ctx.beginPath();
                if (ctx.roundRect) ctx.roundRect(x, y, bw, bh, bh / 2); else ctx.rect(x, y, bw, bh);
                ctx.fill();
                ctx.globalAlpha = 1;
                ctx.fillStyle = COLORS[side] || COLORS.bone;
                ctx.beginPath(); ctx.arc(x + padX * 0.55 + font * 0.18, y + bh / 2, font * 0.2, 0, 2 * Math.PI); ctx.fill();
                ctx.fillStyle = '#ffffff';
                ctx.fillText(text, x + padX * 0.55 + font * 0.55, y + bh / 2 + 0.5);
            }
        }
        ctx.restore();
        return out;
    }

    /* Hands (MediaPipe Hands, 21 points each) with the same rules as the body: grey bones,
       joints coloured by the patient's side. hands: [{side: 'left'|'right'|null, pts: 21 x [x, y]}]. */
    const HAND_BONES = [
        [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
        [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
    ];
    const FINGERTIPS = new Set([4, 8, 12, 16, 20]);

    function drawHands(ctx, hands, opts) {
        if (!hands || !hands.length) return;
        const o = Object.assign({ onImage: true }, opts);
        const map = o.map || frameMapper(ctx.canvas.width, ctx.canvas.height);
        ctx.save();
        ctx.lineCap = 'round';
        for (const hand of hands) {
            const xy = hand.pts.map(p => map({ x: p[0], y: p[1] }));
            const span = Math.hypot(xy[0][0] - xy[9][0], xy[0][1] - xy[9][1]) || 40;   // wrist -> middle knuckle
            const lineW = Math.max(1.5, span * 0.045), dotR = Math.max(2, span * 0.07);
            const color = COLORS[hand.side] || COLORS.head;
            const bones = (stroke, w) => {
                ctx.strokeStyle = stroke; ctx.lineWidth = w;
                for (const [a, b] of HAND_BONES) {
                    ctx.beginPath(); ctx.moveTo(xy[a][0], xy[a][1]); ctx.lineTo(xy[b][0], xy[b][1]); ctx.stroke();
                }
            };
            if (o.onImage) bones(COLORS.edgeOnImage, lineW * 2.2);
            bones(o.onImage ? COLORS.boneOnImage : COLORS.bone, lineW);
            ctx.lineWidth = Math.max(1, dotR * 0.35);
            xy.forEach((p, i) => {
                ctx.fillStyle = color;
                ctx.strokeStyle = o.onImage ? COLORS.edgeOnImage : COLORS.joint;
                const r = i === 0 ? dotR * 1.3 : FINGERTIPS.has(i) ? dotR * 0.8 : dotR;
                ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
            });
        }
        ctx.restore();
    }

    function hiddenParts(P, names, minVis) {
        if (!P) return [];
        const out = [];
        for (const n of names || []) {
            const p = P[n];
            if (!p || p.v >= (minVis == null ? 0.5 : minVis)) continue;
            const key = n.replace(/^(left|right)_/, '').replace(/_(inner|outer)$/, '');
            const label = PART_LABEL[key] || key.replace(/_/g, ' ');
            if (!out.includes(label)) out.push(label);
        }
        return out;
    }

    window.NMStick = { NAMES, COLORS, fromLandmarks, draw, drawHands, drawAngleLabels, hiddenParts, frameMapper, normalisedMapper };
})();
