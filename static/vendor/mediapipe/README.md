# MediaPipe Tasks Vision (self-hosted)

Served from our own server so the clinic PC never loads code or models from an
external CDN.

- Package: `@mediapipe/tasks-vision` 1.2.3 (Apache-2.0), files copied from the npm tarball:
  - `vision_bundle.mjs`
  - `wasm/vision_wasm_internal.js`, `wasm/vision_wasm_internal.wasm`
- Model: `models/pose_landmarker_lite.task`
  (storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest)
  Lite matches the server's default `POSE_MODEL_COMPLEXITY=0`.
- Model: `models/hand_landmarker.task`
  (storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest)
  Loaded only when a hand exercise is picked.

Used by `static/pose_browser.js`.
