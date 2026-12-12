"use strict";

// Frame and card colour by predicted gender: pink for women, blue for men.
const GENDER_COLOR = { female: "#ff4fd8", male: "#4f8bff" };
const colorFor = (f) => GENDER_COLOR[f.gender];
const fa = (n, d = 0) => Number(n).toLocaleString("fa-IR", { maximumFractionDigits: d, minimumFractionDigits: d });
const GENDER = { female: "زن", male: "مرد" };
const RING = 163.4; // circumference of the confidence ring (r = 26)
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const $ = (id) => document.getElementById(id);
const els = {
  island: $("island"), islandText: $("island-text"),
  seg: document.querySelector(".segmented"), tabPhoto: $("tab-photo"), tabCamera: $("tab-camera"),
  stage: $("stage"), drop: $("drop"), file: $("file"), view: $("view"),
  photo: $("photo"), video: $("video"), overlay: $("overlay"),
  another: $("another"), stop: $("stop"), meter: $("meter"),
  cards: $("cards"), count: $("count"), empty: $("empty"), emptyText: $("empty-text"),
  scale: $("scale-track"),
};

let mode = "photo";
let last = null;     // last prediction (for redrawing the overlay on resize)
let camera = null;   // { stream, ws, timer }

// Static online demo: the model runs in the browser (engine.js), no server.
const engine = window.LocalEngine || null;
let engineReady = null;

// ------------------------------------------------------------------ Dynamic Island
let islandTimer = null;
function island(text, kind = "ok", hold = 2600) {
  clearTimeout(islandTimer);
  els.island.dataset.kind = kind;
  els.islandText.textContent = text;
  els.island.classList.add("show");
  if (hold) islandTimer = setTimeout(() => els.island.classList.remove("show"), hold);
}
const hideIsland = () => els.island.classList.remove("show");

// ------------------------------------------------------------------ helpers
function countUp(el, to) {
  const from = Number(el.dataset.v || 0);
  el.dataset.v = to;
  if (reduceMotion || from === to) { el.textContent = fa(to); return; }
  const start = performance.now(), dur = 900;
  const step = (t) => {
    const p = Math.min(1, (t - start) / dur);
    const eased = 1 - Math.pow(1 - p, 4);
    el.textContent = fa(Math.round(from + (to - from) * eased));
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function setBusy(on) {
  els.stage.classList.toggle("busy", on);
  els.stage.style.setProperty("--stage-h", `${els.stage.clientHeight}px`);
}

// ------------------------------------------------------------------ results
// The number on screen only changes when the smoothed estimate moves by at least
// 1.5 years (hysteresis), so it does not flicker between e.g. 24 and 25 in live video.
const shownAge = new Map();
function displayAge(f) {
  const prev = shownAge.get(f.id);
  const next = prev === undefined || Math.abs(f.age - prev) >= 1.5 ? Math.round(f.age) : prev;
  shownAge.set(f.id, next);
  return next;
}

function cardFor(face, index) {
  const li = document.createElement("li");
  li.className = "card";
  li.dataset.id = face.id;
  li.style.setProperty("--c", colorFor(face));
  li.style.setProperty("--i", index);
  li.innerHTML = `
    <div class="card-head"><span class="card-dot"></span><span class="who"></span><span class="gender"></span></div>
    <div class="card-age"><span class="num" data-v="0">۰</span><span class="unit">سال</span></div>
    <div class="ring" title="اطمینان مدل به جنسیت">
      <svg viewBox="0 0 62 62"><circle class="bg" cx="31" cy="31" r="26"/><circle class="fg" cx="31" cy="31" r="26"/></svg>
      <b></b>
    </div>
    <div class="card-range">
      <p class="verdict"></p>
      <div class="range-bar"><span class="range-fill"></span><span class="range-dot"></span></div>
    </div>`;
  return li;
}

function updateCard(li, f, n, fresh) {
  const age = displayAge(f);
  // interval follows the displayed number, so the sentence and the number always agree
  const shift = age - f.age;
  const lo = Math.max(0, Math.round(f.age_range[0] + shift));
  const hi = Math.min(100, Math.round(f.age_range[1] + shift));
  const conf = Math.round(f.gender_confidence * 100);
  const key = `${n}|${age}|${lo}|${hi}|${f.gender}|${conf}`;
  if (li.dataset.key === key) return;          // nothing visible changed
  li.dataset.key = key;

  li.style.setProperty("--c", colorFor(f));
  li.querySelector(".who").textContent = `نفر ${fa(n)}`;
  li.querySelector(".gender").textContent = GENDER[f.gender];
  const num = li.querySelector(".num");
  if (fresh) countUp(num, age); else { num.dataset.v = age; num.textContent = fa(age); }
  li.querySelector(".ring b").textContent = `${fa(conf)}٪`;
  requestAnimationFrame(() => {
    li.querySelector(".ring .fg").style.strokeDashoffset = RING * (1 - f.gender_confidence);
  });
  li.querySelector(".verdict").innerHTML =
    `با اطمینان ${fa(Math.round(f.age_range_confidence * 100))}٪، سن این شخص بین ` +
    `<b>${fa(lo)}</b> تا <b>${fa(hi)}</b> سال است.`;
  const fill = li.querySelector(".range-fill");
  fill.style.left = `${lo}%`;
  fill.style.width = `${hi - lo}%`;
  li.querySelector(".range-dot").style.left = `${Math.min(100, Math.max(0, age))}%`;
}

function render(pred) {
  last = pred;
  // the server lists faces right to left; the camera view is mirrored, so flip the order there
  const faces = pred ? (mode === "camera" ? [...pred.faces].reverse() : pred.faces) : [];
  if (!pred) shownAge.clear();
  drawOverlay();
  els.count.textContent = `${fa(faces.length)} چهره`;

  // cards are keyed by face id: existing ones update in place, new ones spring in
  const keep = new Set(faces.map((f) => String(f.id)));
  for (const li of [...els.cards.children]) {
    if (!keep.has(li.dataset.id) && !li.classList.contains("leaving")) {
      li.classList.add("leaving");
      li.addEventListener("animationend", () => li.remove(), { once: true });
    }
  }
  faces.forEach((f, i) => {
    let li = els.cards.querySelector(`.card[data-id="${f.id}"]:not(.leaving)`);
    const fresh = !li;
    if (fresh) li = cardFor(f, i);
    updateCard(li, f, i + 1, fresh);
    // move the node only when its position is wrong: re-inserting a node restarts its animation
    const live = [...els.cards.children].filter((c) => !c.classList.contains("leaving"));
    if (live[i] !== li) els.cards.insertBefore(li, live[i] || null);
  });

  // age scale
  const pins = new Map([...els.scale.children].map((p) => [p.dataset.id, p]));
  for (const f of faces) {
    let pin = pins.get(String(f.id));
    if (!pin) {
      pin = document.createElement("span");
      pin.className = "scale-pin";
      pin.dataset.id = f.id;
      pin.innerHTML = "<b></b><i></i>";
      els.scale.appendChild(pin);
    }
    pins.delete(String(f.id));
    pin.style.setProperty("--c", colorFor(f));
    const a = shownAge.get(f.id) ?? Math.round(f.age);
    pin.style.left = `${Math.min(97, Math.max(3, a))}%`;
    pin.querySelector("b").textContent = fa(a);
  }
  pins.forEach((p) => p.remove());

  els.empty.hidden = faces.length > 0;
  if (!pred) {
    els.emptyText.textContent = "یک عکس بدهید یا دوربین را روشن کنید تا سن و جنسیت هر چهره اینجا نمایش داده شود.";
  } else if (!faces.length) {
    els.emptyText.textContent = mode === "camera"
      ? "چهره‌ای دیده نمی‌شود. رو به دوربین قرار بگیرید و نور صورت را بیشتر کنید."
      : "در این عکس چهره‌ای پیدا نشد. عکسی انتخاب کنید که صورت از روبه‌رو و واضح دیده شود.";
  }
}

// ------------------------------------------------------------------ overlay (neon boxes)
function drawOverlay() {
  const c = els.overlay;
  const W = c.clientWidth, H = c.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  c.width = W * ratio; c.height = H * ratio;
  const ctx = c.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (!last || !last.width) return;

  const s = Math.min(W / last.width, H / last.height);
  const w = last.width * s, ox = (W - w) / 2, oy = (H - last.height * s) / 2;
  const fs = Math.max(13, Math.min(18, w / 40));
  ctx.font = `800 ${fs}px Vazirmatn, sans-serif`;

  for (const f of last.faces) {
    let x = f.box.x * s;
    const y = oy + f.box.y * s, bw = f.box.w * s, bh = f.box.h * s;
    if (mode === "camera") x = w - x - bw;     // the video is shown mirrored
    x += ox;
    const col = colorFor(f);
    const L = Math.min(bw, bh) * 0.28, r = Math.min(12, L / 2);

    // soft fill + neon corner brackets
    ctx.fillStyle = col + "14";
    ctx.beginPath(); ctx.roundRect(x, y, bw, bh, r); ctx.fill();
    ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.lineCap = "round";
    ctx.shadowColor = col; ctx.shadowBlur = 14;
    ctx.beginPath();
    ctx.moveTo(x, y + L); ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y); ctx.lineTo(x + L, y);
    ctx.moveTo(x + bw - L, y); ctx.lineTo(x + bw - r, y); ctx.quadraticCurveTo(x + bw, y, x + bw, y + r); ctx.lineTo(x + bw, y + L);
    ctx.moveTo(x + bw, y + bh - L); ctx.lineTo(x + bw, y + bh - r); ctx.quadraticCurveTo(x + bw, y + bh, x + bw - r, y + bh); ctx.lineTo(x + bw - L, y + bh);
    ctx.moveTo(x + L, y + bh); ctx.lineTo(x + r, y + bh); ctx.quadraticCurveTo(x, y + bh, x, y + bh - r); ctx.lineTo(x, y + bh - L);
    ctx.stroke();
    ctx.shadowBlur = 0;

    // label chip above the face
    const label = `${fa(shownAge.get(f.id) ?? Math.round(f.age))} سال، ${GENDER[f.gender]}`;
    const tw = ctx.measureText(label).width + 22, th = fs * 1.9;
    const lx = Math.max(ox, Math.min(x + bw / 2 - tw / 2, ox + w - tw));
    const ly = y - th - 8 >= oy ? y - th - 8 : y + bh + 8;
    ctx.fillStyle = "rgba(4,5,13,0.78)";
    ctx.strokeStyle = col; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.roundRect(lx, ly, tw, th, th / 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#fff";
    ctx.direction = "rtl"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(label, lx + tw / 2, ly + th / 2 + 1);
  }
}
new ResizeObserver(drawOverlay).observe(els.overlay);

// ------------------------------------------------------------------ photo mode
async function analysePhoto(file) {
  if (!file) return;
  if (!/^image\/(jpeg|png|webp)$/.test(file.type)) {
    island("این فایل عکس نیست. JPEG، PNG یا WebP انتخاب کنید", "error", 4000);
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    island("حجم عکس بیشتر از ۱۰ مگابایت است", "error", 4000);
    return;
  }
  render(null);
  els.photo.src = URL.createObjectURL(file);
  await els.photo.decode().catch(() => {});
  els.drop.hidden = true;
  els.view.hidden = false;
  els.photo.hidden = false;
  els.view.classList.remove("enter"); void els.view.offsetWidth; els.view.classList.add("enter");
  els.stage.classList.add("has-media");
  els.another.hidden = false;
  els.meter.textContent = "";
  setBusy(true);
  island("در حال تحلیل چهره‌ها…", "busy", 0);

  try {
    const pause = new Promise((r) => setTimeout(r, reduceMotion ? 0 : 650)); // let the scan read as a moment
    let data;
    if (engine) {
      await engineReady;
      [data] = await Promise.all([engine.predict(els.photo), pause]);
    } else {
      const body = new FormData();
      body.append("file", file);
      const [res] = await Promise.all([fetch("api/predict", { method: "POST", body }), pause]);
      data = await res.json();
      if (!res.ok) throw new Error(data.detail || "خطای سرور");
    }
    setBusy(false);
    render(data);
    els.meter.textContent = `${fa(data.time_ms)} میلی‌ثانیه`;
    island(data.faces.length ? `${fa(data.faces.length)} چهره پیدا شد` : "چهره‌ای پیدا نشد",
      data.faces.length ? "ok" : "error");
  } catch (err) {
    setBusy(false);
    island(`بررسی انجام نشد: ${err.message}`, "error", 5000);
  }
}

els.file.addEventListener("change", () => analysePhoto(els.file.files[0]));
for (const t of [els.drop, els.stage]) {
  t.addEventListener("dragover", (e) => { if (mode !== "photo") return; e.preventDefault(); els.stage.classList.add("dragging"); });
  t.addEventListener("dragleave", () => els.stage.classList.remove("dragging"));
  t.addEventListener("drop", (e) => {
    if (mode !== "photo") return;
    e.preventDefault();
    els.stage.classList.remove("dragging");
    analysePhoto(e.dataTransfer.files[0]);
  });
}
els.another.addEventListener("click", () => els.file.click());

function resetPhoto() {
  els.stage.classList.remove("has-media");
  els.view.hidden = true;
  els.photo.hidden = true;
  els.drop.hidden = false;
  els.another.hidden = true;
  els.file.value = "";
  els.meter.textContent = "";
  render(null);
}

// ------------------------------------------------------------------ camera mode
async function startCamera() {
  render(null);
  els.drop.hidden = true;
  els.photo.hidden = true;
  els.view.hidden = false;
  els.video.hidden = false;
  island("در حال روشن کردن دوربین…", "busy", 0);
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" } });
  } catch {
    island("اجازه دوربین داده نشد. از تنظیمات مرورگر فعالش کنید", "error", 6000);
    els.emptyText.textContent = "برای حالت زنده، در نوار آدرس مرورگر روی آیکون دوربین بزنید و اجازه دسترسی بدهید.";
    return;
  }
  if (mode !== "camera") { stream.getTracks().forEach((t) => t.stop()); return; }
  els.video.srcObject = stream;
  await els.video.play();
  els.stage.classList.add("has-media");
  els.view.classList.remove("enter"); void els.view.offsetWidth; els.view.classList.add("enter");
  els.stop.hidden = false;

  if (engine) return runLocalCamera(stream);

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/api/stream`);
  const grab = document.createElement("canvas");
  let busy = false, frames = 0, since = performance.now();
  camera = { stream, ws, timer: null };

  const send = () => {
    if (!camera || ws.readyState !== WebSocket.OPEN || busy || !els.video.videoWidth) return;
    const k = Math.min(1, 480 / els.video.videoWidth);
    grab.width = els.video.videoWidth * k;
    grab.height = els.video.videoHeight * k;
    grab.getContext("2d").drawImage(els.video, 0, 0, grab.width, grab.height);
    busy = true;
    grab.toBlob((b) => (b ? ws.send(b) : (busy = false)), "image/jpeg", 0.8);
  };

  ws.onopen = () => { island("دوربین زنده فعال شد", "ok"); camera.timer = setInterval(send, 30); };
  ws.onmessage = (e) => {
    busy = false;
    const data = JSON.parse(e.data);
    if (data.error) return;
    render(data);
    frames += 1;
    const now = performance.now();
    if (now - since > 1000) {
      els.meter.textContent = `${fa(frames * 1000 / (now - since))} فریم در ثانیه`;
      frames = 0; since = now;
    }
  };
  ws.onerror = () => island("ارتباط با سرور قطع شد. صفحه را دوباره باز کنید", "error", 6000);
}

// Live camera with the in-browser engine: one frame at a time, as fast as the device allows.
async function runLocalCamera(stream) {
  await engineReady;
  const tracker = new engine.Tracker(0.15);
  const session = { stream, ws: null, timer: null };
  camera = session;
  island("دوربین زنده فعال شد", "ok");
  let frames = 0, since = performance.now();
  while (camera === session) {
    if (els.video.videoWidth) {
      try { render(await engine.predict(els.video, tracker)); } catch { /* skip a bad frame */ }
      if (camera !== session) break;
      frames += 1;
      const now = performance.now();
      if (now - since > 1000) {
        els.meter.textContent = `${fa(frames * 1000 / (now - since))} فریم در ثانیه`;
        frames = 0; since = now;
      }
    }
    await new Promise((r) => requestAnimationFrame(r));
  }
}

function stopCamera() {
  if (!camera) return;
  clearInterval(camera.timer);
  if (camera.ws) camera.ws.close();
  camera.stream.getTracks().forEach((t) => t.stop());
  camera = null;
  els.video.srcObject = null;
  els.stop.hidden = true;
}

els.stop.addEventListener("click", () => { selectMode("photo"); island("دوربین خاموش شد", "ok"); });

// ------------------------------------------------------------------ tabs
function selectMode(next) {
  if (next === mode && (next === "photo" || camera)) return;
  stopCamera();
  mode = next;
  els.seg.dataset.mode = next;
  els.tabPhoto.setAttribute("aria-selected", String(next === "photo"));
  els.tabCamera.setAttribute("aria-selected", String(next === "camera"));
  els.video.hidden = next !== "camera";
  els.meter.textContent = "";
  hideIsland();
  if (next === "photo") resetPhoto(); else startCamera();
}
els.tabPhoto.addEventListener("click", () => selectMode("photo"));
els.tabCamera.addEventListener("click", () => selectMode("camera"));

render(null);
if (engine) {
  island("در حال بارگذاری مدل…", "busy", 0);
  engineReady = engine.load()
    .then(() => island("مدل آماده است؛ عکس‌ها از دستگاه شما خارج نمی‌شوند", "ok", 3200))
    .catch(() => island("بارگذاری مدل انجام نشد. صفحه را دوباره باز کنید", "error", 8000));
} else {
  setTimeout(() => island("مدل آماده است", "ok", 2200), 400);
}
