"use strict";
/*
 * In-browser inference engine: the same pipeline as the Python server
 * (src/face.py, src/inference.py, src/tracking.py, app/main.py), running on the
 * visitor's own device with ONNX Runtime Web. Used by the static online demo;
 * images never leave the device.
 *
 *   YuNet face detector  ->  similarity-transform alignment (UTKFace layout)
 *   ->  MobileNetV3 age/gender model  ->  calibrated 80 % age interval
 */
(() => {
  const MAX_SIDE = 1600; // same limit as the server (app/main.py)
  const SCORE_THRESHOLD = 0.7, NMS_THRESHOLD = 0.3, MIN_FACE = 40;
  const EYE_CENTER = [0.49, 0.29], EYE_DISTANCE = 0.40; // UTKFace crop geometry
  const STRIDES = [8, 16, 32];

  let detector, model, modelSize = 224, calibration;
  const detCanvas = document.createElement("canvas");
  const detCtx = detCanvas.getContext("2d", { willReadFrequently: true });
  const cropCanvas = document.createElement("canvas");
  const cropCtx = cropCanvas.getContext("2d", { willReadFrequently: true });

  async function load(base = "models/") {
    ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);
    const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
    [detector, model, calibration] = await Promise.all([
      ort.InferenceSession.create(base + "face_detection_yunet_2023mar.onnx", opts),
      ort.InferenceSession.create(base + "age_gender_mobilenetv3.onnx", opts),
      fetch(base + "age_calibration.json").then((r) => r.json()),
    ]);
    cropCanvas.width = cropCanvas.height = modelSize;
  }

  // ---------------------------------------------------------------- detection
  function iou(a, b) {
    const ix = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]));
    const iy = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
    const inter = ix * iy, union = a[2] * a[3] + b[2] * b[3] - inter;
    return union > 0 ? inter / union : 0;
  }

  async function detect(source, w, h) {
    // Like cv2.FaceDetectorYN: run at the image's own size (capped at MAX_SIDE),
    // zero-padded to a multiple of 32. BGR, NCHW, pixels 0-255.
    const s = Math.min(1, MAX_SIDE / Math.max(w, h));
    const dw = Math.round(w * s), dh = Math.round(h * s);
    const W = Math.ceil(dw / 32) * 32, H = Math.ceil(dh / 32) * 32;
    detCanvas.width = W; detCanvas.height = H;
    detCtx.fillStyle = "#000";
    detCtx.fillRect(0, 0, W, H);
    detCtx.drawImage(source, 0, 0, dw, dh);
    const px = detCtx.getImageData(0, 0, W, H).data;
    const n = W * H, input = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      input[i] = px[4 * i + 2];         // B
      input[n + i] = px[4 * i + 1];     // G
      input[2 * n + i] = px[4 * i];     // R
    }
    const out = await detector.run({ input: new ort.Tensor("float32", input, [1, 3, H, W]) });

    const found = [];
    for (const st of STRIDES) {
      const cols = W / st;
      const cls = out[`cls_${st}`].data, obj = out[`obj_${st}`].data;
      const bbox = out[`bbox_${st}`].data, kps = out[`kps_${st}`].data;
      for (let i = 0; i < cls.length; i++) {
        const score = Math.sqrt(Math.min(Math.max(cls[i], 0), 1) * Math.min(Math.max(obj[i], 0), 1));
        if (score < SCORE_THRESHOLD) continue;
        const r = Math.floor(i / cols), c = i % cols;
        const cx = (c + bbox[4 * i]) * st, cy = (r + bbox[4 * i + 1]) * st;
        const bw = Math.exp(bbox[4 * i + 2]) * st, bh = Math.exp(bbox[4 * i + 3]) * st;
        found.push({
          box: [(cx - bw / 2) / s, (cy - bh / 2) / s, bw / s, bh / s],
          score,
          rightEye: [(kps[10 * i] + c) * st / s, (kps[10 * i + 1] + r) * st / s],
          leftEye: [(kps[10 * i + 2] + c) * st / s, (kps[10 * i + 3] + r) * st / s],
        });
      }
    }
    // non-maximum suppression
    found.sort((a, b) => b.score - a.score);
    const kept = [];
    for (const f of found) if (kept.every((k) => iou(k.box, f.box) <= NMS_THRESHOLD)) kept.push(f);

    return kept
      .filter((f) => Math.min(f.box[2], f.box[3]) >= MIN_FACE)
      .map((f) => {
        const x1 = Math.max(0, Math.trunc(f.box[0])), y1 = Math.max(0, Math.trunc(f.box[1]));
        const x2 = Math.min(w, Math.trunc(f.box[0] + f.box[2])), y2 = Math.min(h, Math.trunc(f.box[1] + f.box[3]));
        return { ...f, box: [x1, y1, x2 - x1, y2 - y1] };
      });
  }

  // ---------------------------------------------------------------- alignment + model
  function alignInto(source, face, batch, offset) {
    // same similarity transform as cv2.getRotationMatrix2D in src/face.py
    const [rx, ry] = face.rightEye, [lx, ly] = face.leftEye;
    const mx = (rx + lx) / 2, my = (ry + ly) / 2;
    const dist = Math.max(Math.hypot(lx - rx, ly - ry), 1e-3);
    const scale = EYE_DISTANCE * modelSize / dist;
    const angle = Math.atan2(ly - ry, lx - rx);
    const a = scale * Math.cos(angle), b = scale * Math.sin(angle);
    const tx = (1 - a) * mx - b * my + EYE_CENTER[0] * modelSize - mx;
    const ty = b * mx + (1 - a) * my + EYE_CENTER[1] * modelSize - my;

    cropCtx.setTransform(1, 0, 0, 1, 0, 0);
    cropCtx.fillStyle = "#808080";
    cropCtx.fillRect(0, 0, modelSize, modelSize);
    cropCtx.setTransform(a, -b, b, a, tx, ty);
    cropCtx.drawImage(source, 0, 0);
    const px = cropCtx.getImageData(0, 0, modelSize, modelSize).data;
    for (let i = 0, j = offset; i < px.length; i += 4) { // NHWC RGB, 0-255 (normalised inside the model)
      batch[j++] = px[i]; batch[j++] = px[i + 1]; batch[j++] = px[i + 2];
    }
  }

  function interval(age) {
    const bins = calibration.bins;
    const hw = (bins.find((b) => b.from <= age && age < b.to) || bins[bins.length - 1]).half_width;
    return [Math.max(0, age - hw), Math.min(100, age + hw)];
  }

  // ---------------------------------------------------------------- tracker (src/tracking.py)
  class Tracker {
    constructor(alpha = 0.15, iouThreshold = 0.3, maxMissed = 10) {
      Object.assign(this, { alpha, iouThreshold, maxMissed, tracks: [], nextId: 1 });
    }
    update(results) {
      const pairs = [];
      this.tracks.forEach((t, ti) => results.forEach((r, ri) => pairs.push([iou(t.box, r.box), ti, ri])));
      pairs.sort((p, q) => q[0] - p[0]);
      const usedT = new Set(), usedR = new Set(), out = new Array(results.length);
      for (const [score, ti, ri] of pairs) {
        if (score < this.iouThreshold || usedT.has(ti) || usedR.has(ri)) continue;
        usedT.add(ti); usedR.add(ri);
        const t = this.tracks[ti], r = results[ri];
        t.box = r.box;
        t.age += this.alpha * (r.age - t.age);
        t.genderProb += this.alpha * (r.genderProb - t.genderProb);
        t.missed = 0;
        out[ri] = t;
      }
      this.tracks.forEach((t, ti) => { if (!usedT.has(ti)) t.missed += 1; });
      results.forEach((r, ri) => {
        if (usedR.has(ri)) return;
        const t = { id: this.nextId++, box: r.box, age: r.age, genderProb: r.genderProb, missed: 0 };
        this.tracks.push(t);
        out[ri] = t;
      });
      this.tracks = this.tracks.filter((t) => t.missed <= this.maxMissed);
      return results.map((r, i) => ({ ...r, id: out[i].id, age: out[i].age, genderProb: out[i].genderProb }));
    }
  }

  // ---------------------------------------------------------------- public API
  async function predict(source, tracker = null) {
    const start = performance.now();
    const w = source.naturalWidth || source.videoWidth || source.width;
    const h = source.naturalHeight || source.videoHeight || source.height;
    const faces = await detect(source, w, h);

    let results = [];
    if (faces.length) {
      const size = modelSize * modelSize * 3, batch = new Float32Array(faces.length * size);
      faces.forEach((f, i) => alignInto(source, f, batch, i * size));
      const out = await model.run({ image: new ort.Tensor("float32", batch, [faces.length, modelSize, modelSize, 3]) });
      results = faces.map((f, i) => ({
        id: i + 1, box: f.box,
        age: Math.min(100, Math.max(0, out.age.data[i])),
        genderProb: out.gender.data[i], // probability of "female"
      }));
    }
    if (tracker) results = tracker.update(results);

    const coverage = calibration.coverage_target;
    const list = results.map((r) => {
      const age = Math.round(r.age * 10) / 10;
      const [lo, hi] = interval(age);
      const female = r.genderProb >= 0.5;
      return {
        id: r.id,
        box: { x: r.box[0], y: r.box[1], w: r.box[2], h: r.box[3] },
        age,
        age_range: [Math.round(lo * 10) / 10, Math.round(hi * 10) / 10],
        age_range_confidence: coverage,
        gender: female ? "female" : "male",
        gender_confidence: Math.round((female ? r.genderProb : 1 - r.genderProb) * 1000) / 1000,
      };
    });
    list.sort((p, q) => (q.box.x + q.box.w) - (p.box.x + p.box.w)); // right to left (RTL)
    return { width: w, height: h, faces: list, time_ms: Math.round((performance.now() - start) * 10) / 10 };
  }

  window.LocalEngine = { load, predict, Tracker };
})();
