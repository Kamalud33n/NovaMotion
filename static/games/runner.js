(function () {
const G_HORIZON = 100, G_PLAYER_Y = 372, G_NEAR_HW = 300, G_FOCAL = 10;
const G_MAXD = 50, G_REACT_D = 30, G_DFAR = 2000;
const G_LANE_W = 2 * G_NEAR_HW / 3, G_BEAM_TOP = 125, G_BEAM_T = 35;
const G_SMOOTH_X = 10;
const G_JUDGE_GRACE_S = 0.25;   // an obstacle is judged on the player's last 0.25 s, not one instant (network/status jitter)
const G_TIME_SCALE = 3.0;   // game-time seconds per real second (= the old fixed dt 0.05 at 60 fps)
const G_STRIDE = 5, G_STRIDE_SPEED = 20, G_MAX_Q = 15;
const G_SPAWN_MIN = 32, G_SPAWN_MAX = 42;
const gScale = d => G_FOCAL / (G_FOCAL + d);
const gSy = d => G_HORIZON + (G_PLAYER_Y - G_HORIZON) * gScale(d);
const gLx = (lane, d) => GW / 2 + (lane - 1) * G_LANE_W * gScale(d);

let gameLastSteps = 0;
let GG = null;


function newGameCanvasState() {
    GG = {
        score: 0, lives: 3, obstacles: [], spawnD: 8, lastTypes: [],
        cleared: 0, hits: 0, rt: 0, hist: [],   // obstacle tally + the player's last few hundred ms
        moveQ: 0, roadOff: 0, bg: 0, shake: 0, popups: [], sparks: [], idleT: 0, t: 0,
        player: { lane: 1, x: gLx(1, 0), state: 'RUN', t: 0, flash: 0 },
        thigh: null, kneeLine: null, kneeReachedAt: null, kneePending: [], liftId: 0, usedLift: 0, kneeUp: false, kneeSteps: 0, stepsSeen: 0, playerScreen: null,
    };
}

// Session-page options (game/rehab_runner/worker.py runner_config_schema): which obstacles
// appear and how far apart. "none" = stepping only, for patients who should not crouch or side-step.
function runnerOptions() {
    const cfg = (typeof gameConfigValues === 'function') ? gameConfigValues() : {};
    return { obstacles: cfg.obstacles || 'both', spacing: cfg.spacing || 'normal', knee_lift: cfg.knee_lift || 'medium',
             step_size: cfg.step_size || 'medium' };
}
function runnerGap() {
    const g = G_SPAWN_MIN + Math.random() * (G_SPAWN_MAX - G_SPAWN_MIN);
    return runnerOptions().spacing === 'wide' ? g * 1.7 : g;
}

function spawnGameObstacle() {
    const allowed = runnerOptions().obstacles;
    if (allowed === 'none') return;
    let type = Math.random() < 0.55 ? 'BLOCK' : 'CROUCH';
    const L = GG.lastTypes;
    if (L.length >= 2 && L[L.length - 1] === type && L[L.length - 2] === type)
        type = type === 'BLOCK' ? 'CROUCH' : 'BLOCK';
    if (allowed === 'side') type = 'BLOCK';
    if (allowed === 'crouch') type = 'CROUCH';
    L.push(type); if (L.length > 3) L.shift();
    let lane = 1;
    if (type === 'BLOCK') lane = Math.random() < 0.75 ? GG.player.lane : Math.floor(Math.random() * 3);
    GG.obstacles.push({ type, lane, d: G_MAXD, resolved: false });
}

function spawnSparks(x, y, color, n) {
    for (let i = 0; i < n; i++) {
        const ang = Math.random() * Math.PI * 2, spd = 40 + Math.random() * 90;
        GG.sparks.push({ x, y, vx: Math.cos(ang) * spd, vy: Math.sin(ang) * spd - 30, life: 0.5 + Math.random() * 0.3, color });
    }
}

function updateGamePlayer(realDt) {
    const p = GG.player, s = gameLiveStatus;
    const xn = Math.max(-1, Math.min(1, Number(s.x_norm) || 0));
    const tx = GW / 2 + xn * G_LANE_W;
    if (s.lane !== undefined) p.lane = s.lane;
    // time-based easing (== the old 0.5 per frame at 60 fps), so it feels the same at any refresh rate / frame time
    p.x += (tx - p.x) * (1 - Math.pow(1 - Math.min(1, 0.05 * G_SMOOTH_X), realDt * 60));
    p.state = s.crouching ? 'CROUCH' : 'RUN';
    if (p.flash > 0) p.flash -= 3 * realDt;
}

function updateGameCanvas(realDt) {
    // Real elapsed time (not a fixed step per animation frame), so the game runs at the same
    // speed on a 30 Hz / 60 Hz / 144 Hz screen and a slow frame doesn't slow the world down.
    const dt = realDt * G_TIME_SCALE;
    GG.t += dt;
    updateGamePlayer(realDt);
    // Remember where the player was / whether they were crouching for the last ~0.4 s
    // (real time), so an obstacle can be judged fairly - see below.
    GG.rt += realDt;
    GG.hist.push({ t: GG.rt, x: GG.player.x, crouch: GG.player.state === 'CROUCH' });
    while (GG.hist.length && GG.rt - GG.hist[0].t > 0.4) GG.hist.shift();
    GG.popups.forEach(o => { o.life -= dt; o.y -= 40 * dt; });
    GG.popups = GG.popups.filter(o => o.life > 0);
    GG.sparks.forEach(o => { o.life -= dt; o.x += o.vx * dt; o.y += o.vy * dt; o.vy += 160 * dt; });
    GG.sparks = GG.sparks.filter(o => o.life > 0);
    if (GG.shake > 0) GG.shake -= dt;

    // world advances by however many steps the server counted since the last poll
    const steps = gameLiveStatus.steps || 0;
    const stepDelta = Math.max(0, steps - gameLastSteps);
    gameLastSteps = steps;
    if (stepDelta > 0) { GG.moveQ = Math.min(G_MAX_Q, GG.moveQ + stepDelta * G_STRIDE); noteSteps(stepDelta); }

    let adv = 0;
    if (GG.moveQ > 0) { adv = Math.min(GG.moveQ, G_STRIDE_SPEED * dt); GG.moveQ -= adv; }
    const nearest = GG.obstacles.filter(o => !o.resolved).sort((a, b) => a.d - b.d)[0];
    if (nearest && nearest.type === 'CROUCH' && nearest.d <= G_REACT_D && GG.player.state === 'CROUCH')
        adv = Math.max(adv, G_STRIDE_SPEED * dt);
    GG.idleT = adv > 0 ? 0 : GG.idleT + dt;
    GG.roadOff += adv; GG.bg += adv * 0.6;

    GG.spawnD -= adv;
    if (GG.spawnD <= 0) { spawnGameObstacle(); GG.spawnD = runnerGap(); }

    const p = GG.player;
    for (const o of GG.obstacles) {
        o.d -= adv;
        if (!o.resolved && o.d <= 0.8) {
            o.resolved = true;
            // Judge the player's last G_JUDGE_GRACE_S seconds instead of a single instant.
            // The status reaches the page ~10-20x/s (more on a slow connection), so one
            // late/flickering sample used to turn a correct dodge/crouch into an OUCH.
            // BLOCK: a hit only if the player stayed in the obstacle's lane the whole window.
            // CROUCH: a hit only if the player was not crouching at any point in the window.
            const recent = GG.hist.filter(h => GG.rt - h.t <= G_JUDGE_GRACE_S);
            let hit = false;
            if (o.type === 'BLOCK') {
                const inLane = x => Math.abs(x - gLx(o.lane, 0)) < G_LANE_W * 0.55;
                hit = recent.length ? recent.every(h => inLane(h.x)) : inLane(p.x);
            } else {
                hit = recent.length ? !recent.some(h => h.crouch) : p.state !== 'CROUCH';
            }
            if (hit) GG.hits++; else GG.cleared++;
            if (hit) {
                GG.lives--; p.flash = 0.5; GG.shake = 0.25;
                GG.popups.push({ x: (GG.playerScreen || {}).x || p.x, y: ((GG.playerScreen || {}).y || G_PLAYER_Y) - 200, text: 'Ouch!', color: '#ff3b30', life: 0.8 });
                spawnSparks((GG.playerScreen || {}).x || p.x, ((GG.playerScreen || {}).y || G_PLAYER_Y) - 40, '#ff5a5a', 10);
                if (GG.lives <= 0) GG.lives = 3; // keep the session going — a miss never ends therapy
            } else {
                GG.score += 10;
                GG.popups.push({ x: (GG.playerScreen || {}).x || p.x, y: ((GG.playerScreen || {}).y || G_PLAYER_Y) - 200, text: '+10  Nice!', color: '#34c759', life: 0.8 });
                spawnSparks((GG.playerScreen || {}).x || p.x, ((GG.playerScreen || {}).y || G_PLAYER_Y) - 40, '#5fdc8a', 8);
            }
        }
    }
    GG.obstacles = GG.obstacles.filter(o => o.d > -6);
}

// ---- Camera view (Balloon Pop style) -------------------------------------------------
// Background = the live camera picture the session page already draws (#poseStream, mirrored;
// no skeleton in this game). Lanes, obstacles and the knee-lift line are drawn on top. The joints
// are still measured (window.NMLivePose) for the knee line and the ring under the feet.
// Nothing is recorded: this is the same on-screen picture as the exercise view.
const R_HORIZON = 0.45;            // horizon height when no body is visible (fraction of the canvas)
const R_LANE_FRAC = 0.24;          // lane width at the feet, fraction of the canvas width
const KNEE_FRAC = { low: 0.30, medium: 0.45, high: 0.60 };   // knee rise, fraction of the thigh

let rLay = { ox: 0, oy: 0, cw: GW, ch: GH, ok: false };
function rLayout(cv) {
    const asp = cv && cv.width && cv.height ? cv.width / cv.height : 4 / 3;
    const S = Math.max(GW / asp, GH);
    rLay = { cw: asp * S, ch: S, ox: (GW - asp * S) / 2, oy: (GH - S) / 2, ok: true };
}
const rX = x => rLay.ox + x * rLay.cw;
const rY = y => rLay.oy + y * rLay.ch;

// live landmarks published by session.js (camRenderLoop): rows[j] = [x, y, visibility], 0..1
function rPose() {
    const L = window.NMLivePose;
    if (!L || !L.rows || performance.now() - L.t > 500) return null;
    const pt = j => { const r = L.rows[j]; return r && r[2] > 0.5 ? [rX(r[0]), rY(r[1])] : null; };
    const mid = (a, b) => a && b ? [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] : (a || b);
    return {
        nose: pt(0), sh: mid(pt(11), pt(12)), hip: mid(pt(23), pt(24)),
        kneeL: pt(25), kneeR: pt(26), feet: mid(pt(27), pt(28)), hipL: pt(23), hipR: pt(24),
    };
}

function rGeometry() {
    const P = rPose();
    // horizon a little above hip height: where the floor meets the wall behind the patient
    const HY = P && P.hip ? Math.min(GH * 0.6, Math.max(GH * 0.35, P.hip[1] - GH * 0.04)) : GH * R_HORIZON;
    const FY = P && P.feet ? Math.min(GH * 0.98, Math.max(GH * 0.72, P.feet[1] + 10)) : GH * 0.92;
    // Lanes = the server's own lanes (game/rehab_runner/worker.py _track): centred where the
    // patient stood at calibration, as wide as the side-step that changes lane. Drawing them from
    // the same numbers keeps the track under the patient's feet. Before calibration: under the hips.
    const tr = gameLiveStatus && gameLiveStatus.track;
    let cx, laneW;
    if (tr && rLay.ok) {
        cx = rX(tr.cx);
        laneW = Math.max(24, tr.lane_w * rLay.cw);
    } else {
        cx = P && P.hip ? P.hip[0] : GW / 2;
        laneW = GW * R_LANE_FRAC;
    }
    const headY = P && (P.nose || P.sh) ? (P.nose || P.sh)[1] : GH * 0.28;
    return { P, HY, FY, cx, laneW, headY };
}
const rFloorY = (g, d) => g.HY + (g.FY - g.HY) * gScale(d);
// Width perspective is softened so the runway stays wide into the distance instead of
// narrowing to a thin line; at the patient's feet (d = 0) it is exactly the server's lane width.
const rWScale = d => 0.42 + 0.58 * gScale(d);
const rLaneX = (g, lane, d) => g.cx + (lane - 1) * g.laneW * rWScale(d);

function rRound(x, y, w, h, r) {
    gctx.beginPath();
    if (gctx.roundRect) gctx.roundRect(x, y, w, h, r); else gctx.rect(x, y, w, h);
}

const COL = {
    wall: '#ff3b30', wallTop: '#ff7a70', wallSide: '#b3241c',
    bar: '#ffd60a', barDark: '#1c1c1e', lane: '#ffffff', mine: '#34c759',
    duck: '#ffd60a', step: '#0a84ff', amber: '#ff9f0a', red: '#ff3b30', green: '#34c759',
};
const rNow = () => performance.now() / 1000;
function rAlpha(hex, a) {               // '#rrggbb' + alpha -> rgba()
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${n >> 16 & 255},${n >> 8 & 255},${n & 255},${a})`;
}
function rShadow(blur, color) { gctx.shadowColor = color || 'rgba(0,0,0,0.45)'; gctx.shadowBlur = blur; gctx.shadowOffsetY = blur / 4; }
function rNoShadow() { gctx.shadowBlur = 0; gctx.shadowOffsetY = 0; gctx.shadowColor = 'transparent'; }

function drawRunnerBackground() {
    const cv = document.getElementById('poseStream');
    gctx.fillStyle = '#1c1c1e'; gctx.fillRect(0, 0, GW, GH);
    if (cv && cv.width > 1) {
        rLayout(cv);
        gctx.drawImage(cv, rLay.ox, rLay.oy, rLay.cw, rLay.ch);
    }
    // the camera picture stays as it is; only thin shades top and bottom so the HUD and the
    // floor lanes read on any room
    const top = gctx.createLinearGradient(0, 0, 0, GH * 0.2);
    top.addColorStop(0, 'rgba(0,0,0,0.45)'); top.addColorStop(1, 'rgba(0,0,0,0)');
    gctx.fillStyle = top; gctx.fillRect(0, 0, GW, GH * 0.2);
    const bot = gctx.createLinearGradient(0, GH * 0.7, 0, GH);
    bot.addColorStop(0, 'rgba(0,0,0,0)'); bot.addColorStop(1, 'rgba(0,0,0,0.30)');
    gctx.fillStyle = bot; gctx.fillRect(0, GH * 0.7, GW, GH * 0.3);
}

function drawRunnerFloor(g) {
    const far = G_MAXD;
    const edgeX = (k, d) => g.cx + (k - 1.5) * g.laneW * rWScale(d);
    const yFar = rFloorY(g, far), yNear = g.FY + 22;
    const quad = (k0, k1) => {
        gctx.beginPath(); gctx.moveTo(edgeX(k0, far), yFar); gctx.lineTo(edgeX(k1, far), yFar);
        gctx.lineTo(edgeX(k1, 0), yNear); gctx.lineTo(edgeX(k0, 0), yNear); gctx.closePath();
    };
    gctx.save();
    // runway shoulders: a darker strip either side so the track reads as a wide road
    gctx.fillStyle = 'rgba(15,23,42,0.22)'; quad(-0.7, 0); gctx.fill(); quad(3, 3.7); gctx.fill();
    // track: a light glassy strip, the patient's lane green
    gctx.fillStyle = 'rgba(255,255,255,0.12)'; quad(0, 3); gctx.fill();
    const l = GG.player.lane;
    const mine = gctx.createLinearGradient(0, yFar, 0, yNear);
    mine.addColorStop(0, rAlpha(COL.mine, 0.05)); mine.addColorStop(1, rAlpha(COL.mine, 0.38));
    gctx.fillStyle = mine; quad(l, l + 1); gctx.fill();
    // rungs that move toward the patient while they step
    for (let i = 0; i < 12; i++) {
        const d = ((i * 5 - GG.roadOff * 0.8) % 60 + 60) % 60;
        if (d > far) continue;
        gctx.strokeStyle = `rgba(255,255,255,${0.10 + 0.30 * gScale(d)})`;
        gctx.lineWidth = Math.max(1, 3 * gScale(d));
        gctx.beginPath(); gctx.moveTo(edgeX(0, d), rFloorY(g, d)); gctx.lineTo(edgeX(3, d), rFloorY(g, d)); gctx.stroke();
    }
    // lane lines: solid white with a dark edge (visible on light and dark floors)
    for (let k = 0; k <= 3; k++) {
        const outer = k === 0 || k === 3;
        gctx.lineCap = 'round';
        gctx.strokeStyle = 'rgba(0,0,0,0.45)'; gctx.lineWidth = outer ? 8 : 4;
        gctx.beginPath(); gctx.moveTo(edgeX(k, far), yFar); gctx.lineTo(edgeX(k, 0), yNear); gctx.stroke();
        const mineEdge = k === l || k === l + 1;
        gctx.strokeStyle = mineEdge ? COL.mine : 'rgba(255,255,255,0.95)'; gctx.lineWidth = outer ? 4 : 2;
        gctx.beginPath(); gctx.moveTo(edgeX(k, far), yFar); gctx.lineTo(edgeX(k, 0), yNear); gctx.stroke();
    }
    gctx.restore();
}

function drawRunnerObstacle(g, o) {
    const sc = gScale(o.d), near = o.d < G_REACT_D * 1.3, t = rNow();
    const fade = Math.min(1, 0.55 + sc * 1.8);                 // far ones fade in, still clearly visible
    gctx.save();
    gctx.globalAlpha = fade;
    if (o.type === 'BLOCK') {
        const x = rLaneX(g, o.lane, o.d), y = rFloorY(g, o.d);
        const w = g.laneW * 0.96 * rWScale(o.d), h = (g.FY - g.HY) * 0.6 * sc, depth = 22 * sc;
        // floor shadow
        gctx.fillStyle = 'rgba(0,0,0,0.35)';
        gctx.beginPath(); gctx.ellipse(x, y + 2, w * 0.62, Math.max(2, w * 0.12), 0, 0, 7); gctx.fill();
        // 3D block: top + side faces, solid front
        const side = o.lane === 0 ? 1 : o.lane === 2 ? -1 : 0;          // which side face shows
        gctx.fillStyle = COL.wallTop;
        gctx.beginPath(); gctx.moveTo(x - w / 2, y - h); gctx.lineTo(x + w / 2, y - h);
        gctx.lineTo(x + w / 2 - side * depth * 0.6, y - h - depth); gctx.lineTo(x - w / 2 - side * depth * 0.6, y - h - depth); gctx.closePath(); gctx.fill();
        if (side) {
            const ex = side > 0 ? x + w / 2 : x - w / 2;
            gctx.fillStyle = COL.wallSide;
            gctx.beginPath(); gctx.moveTo(ex, y); gctx.lineTo(ex, y - h); gctx.lineTo(ex - side * depth * 0.6, y - h - depth);
            gctx.lineTo(ex - side * depth * 0.6, y - depth); gctx.closePath(); gctx.fill();
        }
        rShadow(10 * sc + 2);
        const body = gctx.createLinearGradient(0, y - h, 0, y);
        body.addColorStop(0, '#ff5a50'); body.addColorStop(1, '#d92b20');
        gctx.fillStyle = body; rRound(x - w / 2, y - h, w, h, 6 * sc); gctx.fill();
        rNoShadow();
        const pulse = near ? 0.6 + 0.4 * Math.sin(t * 12) : 1;
        gctx.strokeStyle = near ? `rgba(255,255,255,${pulse})` : '#ffffff'; gctx.lineWidth = Math.max(1.5, (near ? 5 : 3) * sc);
        rRound(x - w / 2, y - h, w, h, 6 * sc); gctx.stroke();
        // icon
        const r = Math.max(6, Math.min(w, h) * 0.26);
        gctx.fillStyle = '#ffffff'; gctx.beginPath(); gctx.arc(x, y - h / 2, r, 0, 7); gctx.fill();
        gctx.strokeStyle = COL.wall; gctx.lineWidth = Math.max(2, r * 0.32); gctx.lineCap = 'round';
        gctx.beginPath(); gctx.moveTo(x - r * 0.45, y - h / 2 - r * 0.45); gctx.lineTo(x + r * 0.45, y - h / 2 + r * 0.45);
        gctx.moveTo(x + r * 0.45, y - h / 2 - r * 0.45); gctx.lineTo(x - r * 0.45, y - h / 2 + r * 0.45); gctx.stroke();
        // dodge arrow when it is close and in the patient's lane
        if (near && o.lane === GG.player.lane) {
            const dir = o.lane === 0 ? 1 : o.lane === 2 ? -1 : (GG.player.x > GW / 2 ? 1 : -1);
            const ax = x + dir * (w / 2 + 34 * sc + 18), ay = y - h / 2, s2 = Math.max(16, 34 * sc);
            rShadow(8);
            gctx.fillStyle = COL.amber;
            gctx.beginPath(); gctx.arc(ax, ay, s2, 0, 7); gctx.fill();
            rNoShadow();
            gctx.fillStyle = '#ffffff';
            gctx.beginPath();
            gctx.moveTo(ax + dir * s2 * 0.55, ay); gctx.lineTo(ax - dir * s2 * 0.2, ay - s2 * 0.5);
            gctx.lineTo(ax - dir * s2 * 0.2, ay - s2 * 0.2); gctx.lineTo(ax - dir * s2 * 0.55, ay - s2 * 0.2);
            gctx.lineTo(ax - dir * s2 * 0.55, ay + s2 * 0.2); gctx.lineTo(ax - dir * s2 * 0.2, ay + s2 * 0.2);
            gctx.lineTo(ax - dir * s2 * 0.2, ay + s2 * 0.5); gctx.closePath(); gctx.fill();
        }
    } else {
        // hazard barrier at head height: duck under it
        const y = g.HY + (g.headY - g.HY) * sc, half = 1.5 * g.laneW * rWScale(o.d) * 1.03;
        const th = Math.max(6, 34 * sc), floorY = rFloorY(g, o.d), pw = Math.max(3, 10 * sc);
        // posts
        gctx.fillStyle = '#3a3a3c';
        gctx.fillRect(g.cx - half, y, pw, floorY - y);
        gctx.fillRect(g.cx + half - pw, y, pw, floorY - y);
        gctx.fillStyle = 'rgba(0,0,0,0.3)';
        [g.cx - half + pw / 2, g.cx + half - pw / 2].forEach(px => { gctx.beginPath(); gctx.ellipse(px, floorY, pw * 1.4, pw * 0.4, 0, 0, 7); gctx.fill(); });
        // striped bar
        rShadow(10 * sc + 2);
        gctx.fillStyle = COL.bar; rRound(g.cx - half, y, half * 2, th, th * 0.3); gctx.fill();
        rNoShadow();
        gctx.save();
        rRound(g.cx - half, y, half * 2, th, th * 0.3); gctx.clip();
        gctx.fillStyle = COL.barDark;
        const step = th * 1.6;
        for (let sx = g.cx - half - th; sx < g.cx + half + th; sx += step) {
            gctx.beginPath(); gctx.moveTo(sx, y + th); gctx.lineTo(sx + th * 0.8, y + th); gctx.lineTo(sx + th * 1.6, y); gctx.lineTo(sx + th * 0.8, y); gctx.closePath(); gctx.fill();
        }
        gctx.restore();
        const pulse = near ? 0.6 + 0.4 * Math.sin(t * 12) : 1;
        gctx.strokeStyle = `rgba(255,255,255,${near ? pulse : 0.95})`; gctx.lineWidth = Math.max(1.5, (near ? 4 : 2.5) * sc);
        rRound(g.cx - half, y, half * 2, th, th * 0.3); gctx.stroke();
        // label
        const fs = Math.max(10, 22 * sc);
        gctx.font = `bold ${fs}px Arial`; gctx.textAlign = 'center';
        const lw = gctx.measureText('DUCK ⬇').width + fs;
        gctx.fillStyle = COL.barDark; rRound(g.cx - lw / 2, y - fs * 1.7, lw, fs * 1.4, fs * 0.7); gctx.fill();
        gctx.fillStyle = COL.bar; gctx.fillText('DUCK ⬇', g.cx, y - fs * 0.62);
    }
    gctx.restore();
}

// a thin coloured frame around the screen while something in the patient's way is close
function drawDangerEdge() {
    const o = GG.obstacles.find(o => !o.resolved && o.d < G_REACT_D && (o.type === 'CROUCH' || o.lane === GG.player.lane));
    if (!o) return;
    const a = 0.55 + 0.35 * Math.sin(rNow() * 10);
    gctx.save();
    gctx.strokeStyle = rAlpha(o.type === 'CROUCH' ? COL.bar : COL.wall, a);
    gctx.lineWidth = 10; rRound(5, 5, GW - 10, GH - 10, 18); gctx.stroke();
    gctx.restore();
}

// Knee-lift line: how high the knee should come up on each step (option "Knee-lift line").
function kneeLineFrac() { return KNEE_FRAC[runnerOptions().knee_lift] || 0; }

function updateKneeLift(g) {
    const frac = kneeLineFrac(), P = g.P;
    GG.kneeLine = null;
    if (!frac || !P || !P.hip || !(P.kneeL || P.kneeR) || GG.player.state === 'CROUCH') return;
    const lowKnee = Math.max(P.kneeL ? P.kneeL[1] : -1e9, P.kneeR ? P.kneeR[1] : -1e9);   // standing leg
    const thighNow = lowKnee - P.hip[1];
    if (thighNow > 10) GG.thigh = GG.thigh ? Math.max(GG.thigh * 0.995, thighNow) : thighNow;
    if (!GG.thigh) return;
    const lineY = P.hip[1] + GG.thigh * (1 - frac);
    const highKnee = Math.min(P.kneeL ? P.kneeL[1] : 1e9, P.kneeR ? P.kneeR[1] : 1e9);
    const reached = highKnee <= lineY;
    if (reached && !GG.kneeUp) GG.liftId += 1;          // a new lift starts
    GG.kneeUp = reached;
    if (reached) {
        GG.kneeReachedAt = GG.rt;
        // a step counted just before the knee got there (the step registers as the foot lifts)
        GG.kneePending = GG.kneePending.filter(t => GG.rt - t <= KNEE_WINDOW_S);
        if (GG.kneePending.length && GG.liftId > GG.usedLift) {
            GG.kneeSteps += 1; GG.kneePending.shift(); GG.usedLift = GG.liftId;
        }
    }
    GG.kneeLine = { y: lineY, x: P.hip[0], reached };
}

// A step counts as a good knee lift when the knee reaches the line within KNEE_WINDOW_S before
// or after the step is counted (the server counts a step as the foot leaves the floor, often
// before the knee peaks). One lift is never credited to two steps.
const KNEE_WINDOW_S = 0.6;
function noteSteps(n) {
    GG.stepsSeen += n;
    if (!kneeLineFrac()) return;
    GG.kneePending = GG.kneePending.filter(t => GG.rt - t <= KNEE_WINDOW_S);
    const fresh = GG.kneeReachedAt != null && GG.rt - GG.kneeReachedAt <= KNEE_WINDOW_S && GG.liftId > GG.usedLift;
    if (fresh) { GG.kneeSteps += 1; GG.usedLift = GG.liftId; n -= 1; }      // one lift, one step
    for (let i = 0; i < n; i++) GG.kneePending.push(GG.rt);
}

function drawKneeLine() {
    const k = GG.kneeLine;
    if (!k) return;
    const half = GW * 0.12, col = k.reached ? COL.green : '#ffffff';
    gctx.save();
    gctx.lineCap = 'round';
    gctx.strokeStyle = 'rgba(0,0,0,0.5)'; gctx.lineWidth = 8; gctx.setLineDash([16, 10]);
    gctx.beginPath(); gctx.moveTo(k.x - half, k.y); gctx.lineTo(k.x + half, k.y); gctx.stroke();
    gctx.strokeStyle = col; gctx.lineWidth = 4;
    gctx.beginPath(); gctx.moveTo(k.x - half, k.y); gctx.lineTo(k.x + half, k.y); gctx.stroke();
    gctx.setLineDash([]);
    const label = k.reached ? '✓ Good knee lift' : 'Knee up to here';
    gctx.font = 'bold 15px Arial';
    const lw = gctx.measureText(label).width + 20;
    const right = k.x + half + 10 + lw < GW - 8;
    const lx = right ? k.x + half + 10 : k.x - half - 10 - lw;
    gctx.fillStyle = k.reached ? COL.green : 'rgba(0,0,0,0.65)'; rRound(lx, k.y - 14, lw, 28, 14); gctx.fill();
    gctx.fillStyle = '#ffffff'; gctx.textAlign = 'left'; gctx.fillText(label, lx + 10, k.y + 5);
    gctx.restore();
}

function drawRunnerPlayer(g) {
    // a ring under the patient's feet: green running, amber crouching, red on a hit
    const p = GG.player, P = g.P, t = rNow();
    const x = P && P.feet ? P.feet[0] : rLaneX(g, p.lane, 0), y = g.FY;
    const flashing = p.flash > 0 && Math.floor(p.flash * 20) % 2 === 0;
    const col = flashing ? COL.red : p.state === 'CROUCH' ? COL.amber : COL.green;
    const rx = g.laneW * 0.4, k = 1 + 0.05 * Math.sin(t * 6);
    gctx.save();
    gctx.fillStyle = rAlpha(col, 0.25); gctx.beginPath(); gctx.ellipse(x, y, rx, 16, 0, 0, 7); gctx.fill();
    gctx.strokeStyle = 'rgba(0,0,0,0.45)'; gctx.lineWidth = 8;
    gctx.beginPath(); gctx.ellipse(x, y, rx * k, 15 * k, 0, 0, 7); gctx.stroke();
    gctx.strokeStyle = col; gctx.lineWidth = 4;
    gctx.beginPath(); gctx.ellipse(x, y, rx * k, 15 * k, 0, 0, 7); gctx.stroke();
    gctx.restore();
    GG.playerScreen = { x, y };
}

function gameCue() {
    let best = null;
    for (const o of GG.obstacles) {
        if (o.resolved || o.d <= 0) continue;
        if (o.type === 'BLOCK' && o.lane !== GG.player.lane) continue;
        if (!best || o.d < best.d) best = o;
    }
    if (!best) return null;
    if (best.type === 'CROUCH') return { kind: 'duck', text: '⬇  DUCK — bend your knees and hold' };
    const t = best.lane === 0 ? 'SIDE-STEP RIGHT  ➡' : best.lane === 2 ? '⬅  SIDE-STEP LEFT' : '⬅  SIDE-STEP LEFT or RIGHT  ➡';
    return { kind: 'wall', text: t };
}
function gameCueText() { const c = gameCue(); return c ? c.text : ''; }

function rCard(x, y, w, h) {
    gctx.fillStyle = 'rgba(20,20,24,0.72)'; rRound(x, y, w, h, 14); gctx.fill();
}

function drawHud(s) {
    gctx.save();
    gctx.textAlign = 'left';
    // steps + progress to the target
    const target = s.target_steps, steps = s.steps || 0;
    const w1 = 210;
    rCard(14, 12, w1, 58);
    gctx.fillStyle = 'rgba(255,255,255,0.7)'; gctx.font = 'bold 12px Arial'; gctx.fillText('STEPS', 28, 32);
    gctx.fillStyle = '#ffffff'; gctx.font = 'bold 24px Arial';
    gctx.fillText(target ? `${steps} / ${target}` : String(steps), 28, 58);
    if (target) {
        gctx.fillStyle = 'rgba(255,255,255,0.18)'; rRound(110, 46, 98, 8, 4); gctx.fill();
        gctx.fillStyle = COL.green; rRound(110, 46, Math.max(8, 98 * Math.min(1, steps / target)), 8, 4); gctx.fill();
    }
    // score
    rCard(14 + w1 + 10, 12, 120, 58);
    gctx.fillStyle = 'rgba(255,255,255,0.7)'; gctx.font = 'bold 12px Arial'; gctx.fillText('SCORE', 14 + w1 + 24, 32);
    gctx.fillStyle = COL.amber; gctx.font = 'bold 24px Arial'; gctx.fillText(String(GG.score), 14 + w1 + 24, 58);
    // knee lift
    if (kneeLineFrac()) {
        const x3 = 14 + w1 + 10 + 130;
        rCard(x3, 12, 150, 58);
        gctx.fillStyle = 'rgba(255,255,255,0.7)'; gctx.font = 'bold 12px Arial'; gctx.fillText('KNEE LIFT', x3 + 14, 32);
        gctx.fillStyle = COL.green; gctx.font = 'bold 24px Arial';
        gctx.fillText(`${GG.kneeSteps} / ${GG.stepsSeen}`, x3 + 14, 58);
    }
    // lives
    const lw = 128;
    rCard(GW - lw - 70, 12, lw, 58);
    gctx.font = '24px Arial'; gctx.textAlign = 'center';
    gctx.fillText('❤️'.repeat(Math.max(0, GG.lives)) + '🤍'.repeat(3 - Math.max(0, GG.lives)), GW - lw / 2 - 70, 50);
    gctx.restore();
}

function drawCueBanner(cue) {
    const styles = {
        wall: { bg: COL.wall, fg: '#ffffff' },
        duck: { bg: COL.bar, fg: '#1c1c1e' },
        step: { bg: COL.step, fg: '#ffffff' },
    };
    const st = styles[cue.kind] || styles.step;
    gctx.save();
    gctx.font = 'bold 28px Arial'; gctx.textAlign = 'center';
    const w = gctx.measureText(cue.text).width + 48, h = 52, x = GW / 2 - w / 2, y = 84;
    rShadow(14);
    gctx.fillStyle = st.bg; rRound(x, y, w, h, 26); gctx.fill();
    rNoShadow();
    gctx.fillStyle = st.fg; gctx.fillText(cue.text, GW / 2, y + 36);
    gctx.restore();
}

function renderGameCanvas() {
    const s = gameLiveStatus;
    gctx.save();
    if (GG.shake > 0) gctx.translate((Math.random() - .5) * 12, (Math.random() - .5) * 12);

    drawRunnerBackground();
    const g = rGeometry();
    drawRunnerFloor(g);
    [...GG.obstacles].sort((a, b) => b.d - a.d).forEach(o => drawRunnerObstacle(g, o));
    drawRunnerPlayer(g);
    updateKneeLift(g);
    drawKneeLine();
    drawDangerEdge();

    GG.sparks.forEach(o => {
        gctx.globalAlpha = Math.max(0, o.life / 0.6); gctx.fillStyle = o.color;
        gctx.beginPath(); gctx.arc(o.x, o.y, 4, 0, 7); gctx.fill();
        gctx.globalAlpha = 1;
    });
    GG.popups.forEach(o => {
        gctx.globalAlpha = Math.max(0, o.life / 0.8);
        gctx.font = 'bold 40px Arial'; gctx.textAlign = 'center';
        gctx.lineWidth = 6; gctx.strokeStyle = 'rgba(0,0,0,0.6)'; gctx.strokeText(o.text, o.x, o.y);
        gctx.fillStyle = o.color; gctx.fillText(o.text, o.x, o.y);
        gctx.globalAlpha = 1;
    });

    drawHud(s);

    if (!s.calibrated) {
        gctx.fillStyle = 'rgba(0,0,0,.6)'; gctx.fillRect(0, 0, GW, GH);
        gctx.fillStyle = '#ffffff'; gctx.font = 'bold 30px Arial'; gctx.textAlign = 'center';
        gctx.fillText(s.calibrating ? 'Calibrating… stand still' : 'Waiting for camera…', GW / 2, GH / 2 - 10);
        gctx.font = '18px Arial';
        gctx.fillText(s.message || '', GW / 2, GH / 2 + 24);
    } else {
        let c = gameCue();
        if (!c && GG.idleT > 1.5) c = { kind: 'step', text: 'March on the spot to move forward' };
        if (c) drawCueBanner(c);
        if (s.person !== 'ok') {
            gctx.fillStyle = 'rgba(0,0,0,.55)'; gctx.fillRect(0, 0, GW, GH);
            gctx.fillStyle = '#ffffff'; gctx.font = 'bold 24px Arial'; gctx.textAlign = 'center';
            gctx.fillText(s.message || 'Step back so your whole body is in view', GW / 2, GH / 2);
        }
    }
    gctx.restore();
}

registerGame({
    id: 'rehab_runner',
    patientView: false,      // the patient's own camera view is the game screen
    canvasSize: [960, 600],
    canUpdate: s => !!s.calibrated && s.person === 'ok',
    create(s) {
        newGameCanvasState();
        gameLastSteps = s.steps || 0;
    },
    update(s, realDt) { updateGameCanvas(realDt); },
    render(s) { renderGameCanvas(); },
    cards: [
        { id: 'gameLaneDisplay', label: 'Lane Position', init: 'Center' },
        { id: 'gameCrouchDisplay', label: 'Crouch', init: 'No' },
    ],
    hud(data) {
        const laneNames = { 0: 'Left', 1: 'Center', 2: 'Right' };
        hudText('gameLaneDisplay', laneNames[data.lane] ?? '--');
        hudText('gameCrouchDisplay', data.crouching ? 'Yes' : 'No');
    },
    // the page-side tally survives a refresh (static/session_resume.js)
    saveState() {
        return GG ? { score: GG.score, lives: GG.lives, cleared: GG.cleared, hits: GG.hits,
                      kneeSteps: GG.kneeSteps, stepsSeen: GG.stepsSeen } : null;
    },
    restoreState(st) {
        if (!GG || !st) return;
        ['score', 'lives', 'cleared', 'hits', 'kneeSteps', 'stepsSeen'].forEach(k => {
            if (typeof st[k] === 'number') GG[k] = st[k];
        });
    },
    buildSession(summary) {
        const steps = summary.steps || 0;
        const targetSteps = summary.target_steps;
        const judged = GG ? GG.cleared + GG.hits : 0;
        const clearRate = judged > 0 ? (GG.cleared / judged) * 100 : null;
        const progress = targetSteps ? Math.min(100, (steps / targetSteps) * 100) : null;
        const accuracy = clearRate != null ? clearRate : (progress != null ? progress : (steps > 0 ? 100 : 0));
        return {
            total_reps: targetSteps || steps,
            completed_reps: steps,
            accuracy_percentage: +accuracy.toFixed(1),
            recovery_score: +accuracy.toFixed(1),
            session_data: {
                left_steps: summary.left_steps || 0,
                right_steps: summary.right_steps || 0,
                final_score: GG ? GG.score : 0,
                lives_remaining: GG ? GG.lives : 3,
                obstacles_cleared: GG ? GG.cleared : 0,
                obstacles_hit: GG ? GG.hits : 0,
                options: runnerOptions(),          // obstacles / spacing / knee line chosen for this session
                knee_lift_steps: GG && kneeLineFrac() ? GG.kneeSteps : null,   // steps with the knee up to the line
                knee_lift_counted: GG && kneeLineFrac() ? GG.stepsSeen : null,
                clear_rate: clearRate != null ? +clearRate.toFixed(1) : null,
                target_progress: progress != null ? +progress.toFixed(1) : null,
            },
        };
    },
    result(summary, reason) {
        const steps = summary.steps || 0;
        const targetSteps = summary.target_steps;
        const cleared = GG ? GG.cleared : 0;
        const judged = GG ? GG.cleared + GG.hits : 0;
        return {
            rows: [
                ['Steps', `${steps}${targetSteps ? ' / ' + targetSteps : ''}`],
                ['Target Met', targetSteps ? (steps >= targetSteps ? 'Yes' : 'No') : '—'],
                ['Finish Reason', finishReasonLabel(reason)],
            ],
            subtitle: GG ? ` · Score ${GG.score}` + (judged ? ` · Cleared ${cleared}/${judged}` : '')
                + (kneeLineFrac() && GG.stepsSeen ? ` · Knee lift ${GG.kneeSteps}/${GG.stepsSeen}` : '') : '',
        };
    },
});
})();