// Browser-side pose / hand detection (MediaPipe Tasks Vision, self-hosted in static/vendor/mediapipe).
//
// The clinic PC runs the model itself and the page sends only the keypoints to the server over
// /ws/camera (services/browser_keypoints.py), instead of every camera frame. ~0.1-0.2 Mbps per
// session instead of 2-5 Mbps, and the patient video never leaves this PC.
//
// Like the server path (cv2.flip before inference), the models run on the MIRRORED frame, so x
// values, left_/right_ pose names and the "Left"/"Right" hand labels mean exactly what they
// meant when the server ran the models.
//
// window.NMBrowserPose:
//   load() / loadHands()       -> Promise<boolean>  load the pose / hand model once (true = ready)
//   isReady() / handsReady()   -> boolean
//   detect(video, w, h)        -> body keypoint message {t: 'kp', w, h, lm, wl}
//   detectHands(video, w, h)   -> hand keypoint message {t: 'kp', w, h, hands: [{label, score, lm}]}
//   resetTracker()             -> forget the person being tracked (server focus lock asks for it)
//   stats()                    -> {delegate, avgMs, handAvgMs}  average model time per frame
(function () {
    'use strict';

    const BASE = '/static/vendor/mediapipe';
    const POSE_MODEL_URL = `${BASE}/models/pose_landmarker_lite.task`;   // lite = server's POSE_MODEL_COMPLEXITY=0
    const HAND_MODEL_URL = `${BASE}/models/hand_landmarker.task`;
    const MIN_CONF = 0.3;                                                // same as config.MEDIAPIPE_MIN_CONFIDENCE
    const MAX_HANDS = 2;                                                 // same as config.create_hands()
    const LOAD_TIMEOUT_MS = 30000;
    // The Tasks HandLandmarker reports handedness the opposite way to the legacy mp.solutions.hands
    // the server used, on the same mirrored image (checked on assets/hero.jpeg: the raised right
    // hand is "Right" on the server, "Left" here). Swap so the label means what it always meant.
    const SWAP_LABEL = { Left: 'Right', Right: 'Left' };

    let fileset = null;        // Promise of {vision, files}: the wasm runtime, shared by both models
    let delegate = null;
    let canvas = null, ctx2d = null;
    let lastTs = 0;

    const r4 = v => Math.round(v * 10000) / 10000;
    const num = v => (typeof v === 'number' && isFinite(v)) ? v : 0;

    function runtime() {
        if (!fileset) {
            fileset = (async () => {
                if (!window.WebAssembly || !window.isSecureContext) throw new Error('WebAssembly / secure context unavailable');
                const vision = await import(`${BASE}/vision_bundle.mjs`);
                const files = await vision.FilesetResolver.forVisionTasks(`${BASE}/wasm`);
                canvas = document.createElement('canvas');
                ctx2d = canvas.getContext('2d');
                return { vision, files };
            })();
            fileset.catch(() => { fileset = null; });   // a later attempt may try again
        }
        return fileset;
    }

    // GPU first (fast on any integrated GPU), CPU if this PC/browser has no usable WebGL2.
    async function createTask(cls, options) {
        const { vision, files } = await runtime();
        const make = d => vision[cls].createFromOptions(files, {
            ...options, baseOptions: { ...options.baseOptions, delegate: d }, runningMode: 'VIDEO',
        });
        if (delegate !== 'CPU') {
            try {
                const t = await make('GPU');
                delegate = 'GPU';
                return t;
            } catch (e) {
                console.warn(`[pose] GPU delegate unavailable for ${cls}, using CPU:`, e);
            }
        }
        delegate = 'CPU';
        return make('CPU');
    }

    function nextTs() {
        let ts = performance.now();
        if (ts <= lastTs) ts = lastTs + 0.1;   // VIDEO mode needs strictly increasing timestamps
        lastTs = ts;
        return ts;
    }

    // Draw the frame mirrored, like the server's cv2.flip(frame, 1).
    function mirrored(video, w, h) {
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
        ctx2d.setTransform(-1, 0, 0, 1, w, 0);
        ctx2d.drawImage(video, 0, 0, w, h);
        ctx2d.setTransform(1, 0, 0, 1, 0, 0);
        return canvas;
    }

    // The first detection compiles the GPU shaders and can take a second or more. Do it while the
    // page still says "Loading model", on a blank frame, so the session never starts with a freeze.
    function warmUp(task, name) {
        const t0 = performance.now();
        try {
            canvas.width = 480; canvas.height = 270;
            ctx2d.fillStyle = '#000';
            ctx2d.fillRect(0, 0, canvas.width, canvas.height);
            task.detectForVideo(canvas, nextTs());
            console.info(`[pose] ${name} warm-up took ${Math.round(performance.now() - t0)} ms`);
        } catch (e) {
            console.warn(`[pose] ${name} warm-up failed (the first frame will be slower):`, e);
        }
    }

    // One lazily loaded model: load() resolves true once ready, false if it cannot run here.
    function lazyModel(name, cls, options) {
        const m = { task: null, loading: null, avgMs: 0 };
        m.load = () => {
            if (m.task) return Promise.resolve(true);
            if (!m.loading) {
                const timeout = new Promise((_, rej) =>
                    setTimeout(() => rej(new Error('model load timed out')), LOAD_TIMEOUT_MS));
                m.loading = Promise.race([createTask(cls, options), timeout]).then(task => {
                    m.task = task;
                    warmUp(task, name);
                    console.info(`[pose] browser ${name} model ready (${delegate})`);
                    return true;
                }).catch(e => {
                    console.warn(`[pose] browser ${name} detection unavailable, frames go to the server:`, e);
                    m.loading = null;
                    return false;
                });
            }
            return m.loading;
        };
        m.run = (video, w, h) => {
            if (!m.task) throw new Error(`${name} model not loaded`);
            const img = mirrored(video, w, h);
            const t0 = performance.now();
            const res = m.task.detectForVideo(img, nextTs());
            const ms = performance.now() - t0;
            m.avgMs = m.avgMs ? m.avgMs * 0.9 + ms * 0.1 : ms;
            return res;
        };
        return m;
    }

    const pose = lazyModel('pose', 'PoseLandmarker', {
        baseOptions: { modelAssetPath: POSE_MODEL_URL },
        numPoses: 1,
        minPoseDetectionConfidence: MIN_CONF,
        minPosePresenceConfidence: MIN_CONF,
        minTrackingConfidence: MIN_CONF,
        outputSegmentationMasks: false,
    });

    const hands = lazyModel('hand', 'HandLandmarker', {
        baseOptions: { modelAssetPath: HAND_MODEL_URL },
        numHands: MAX_HANDS,
        minHandDetectionConfidence: MIN_CONF,
        minHandPresenceConfidence: MIN_CONF,
        minTrackingConfidence: MIN_CONF,
    });

    function poseRows(points) {
        if (!points || points.length !== 33) return null;
        return points.map(p => [
            r4(num(p.x)), r4(num(p.y)), r4(num(p.z)),
            // visibility is filled by current MediaPipe builds; treat a missing value as visible
            Math.round((typeof p.visibility === 'number' && isFinite(p.visibility) ? p.visibility : 1) * 1000) / 1000,
        ]);
    }

    function detect(video, w, h) {
        const res = pose.run(video, w, h);
        const lm = poseRows(res && res.landmarks && res.landmarks[0]);
        const wl = lm ? poseRows(res.worldLandmarks && res.worldLandmarks[0]) : null;
        return { t: 'kp', w, h, lm, wl };
    }

    function detectHands(video, w, h) {
        const res = hands.run(video, w, h);
        const out = [];
        const lms = (res && res.landmarks) || [];
        const handed = (res && (res.handedness || res.handednesses)) || [];
        for (let i = 0; i < lms.length && out.length < MAX_HANDS; i++) {
            const cat = handed[i] && handed[i][0];
            const label = cat && SWAP_LABEL[cat.categoryName];
            if (!label || !lms[i] || lms[i].length !== 21) continue;
            out.push({
                label,
                score: Math.round(num(cat.score) * 1000) / 1000,
                lm: lms[i].map(p => [r4(num(p.x)), r4(num(p.y)), r4(num(p.z))]),
            });
        }
        return { t: 'kp', w, h, hands: out };
    }

    function resetTracker() {
        if (!pose.task) return;
        // Re-applying options rebuilds the task graph, which drops the tracked person.
        pose.task.setOptions({ minTrackingConfidence: MIN_CONF }).catch(e =>
            console.warn('[pose] tracker reset failed:', e));
    }

    window.NMBrowserPose = {
        load: pose.load,
        loadHands: hands.load,
        detect,
        detectHands,
        resetTracker,
        isReady: () => !!pose.task,
        handsReady: () => !!hands.task,
        stats: () => ({ delegate, avgMs: Math.round(pose.avgMs * 10) / 10, handAvgMs: Math.round(hands.avgMs * 10) / 10 }),
    };
})();
