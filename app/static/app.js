"use strict";

// One colour per person (by face id), not by gender.
const PALETTE = ["#2f4fd0", "#c27c00", "#0e8285", "#8a3a76", "#4f7a28", "#b0472d"];
const colorFor = (id) => PALETTE[(id - 1) % PALETTE.length];
const fa = (n, digits = 0) =>
  Number(n).toLocaleString("fa-IR", { maximumFractionDigits: digits, minimumFractionDigits: digits });
const GENDER = { female: "زن", male: "مرد" };

const $ = (id) => document.getElementById(id);
const els = {
  tabPhoto: $("tab-photo"), tabCamera: $("tab-camera"),
  drop: $("drop"), file: $("file"), view: $("view"),
  photo: $("photo"), video: $("video"), overlay: $("overlay"),
  status: $("status"), another: $("another"), stop: $("stop"), meter: $("meter"),
  faces: $("faces"), empty: $("empty"), track: $("ruler-track"), ticks: $("ruler-ticks"),
};

let mode = "photo";
let last = null;            // last prediction, for redrawing on resize
let camera = null;          // { stream, ws, timer }

// ------------------------------------------------------------------ status
function setStatus(text, isError = false) {
  els.status.textContent = text;
  els.status.classList.toggle("error", isError);
}

// ------------------------------------------------------------------ ruler ticks
for (let a = 0; a <= 100; a += 10) {
  const t = document.createElement("span");
  t.className = "tick";
  t.style.left = `${a}%`;
  t.textContent = fa(a);
  els.ticks.appendChild(t);
}

// ------------------------------------------------------------------ rendering
function renderResults(pred) {
  last = pred;
  drawOverlay();
  const faces = pred ? pred.faces : [];

  els.faces.replaceChildren(...faces.map((f) => {
    const li = document.createElement("li");
    li.className = "face";
    li.style.setProperty("--c", colorFor(f.id));
    li.innerHTML = `
      <div class="face-age">${fa(f.age)}<small>سال</small></div>
      <div class="face-detail">
        بین ${fa(f.age_range[0])} تا ${fa(f.age_range[1])} سال<br>
        <strong>${GENDER[f.gender]}</strong>، با اطمینان ${fa(f.gender_confidence * 100)}٪
      </div>`;
    return li;
  }));

  if (!pred) {
    els.empty.textContent = "هنوز تصویری بررسی نشده است.";
  } else if (faces.length === 0) {
    els.empty.textContent = mode === "camera"
      ? "چهره‌ای در تصویر نیست. رو به دوربین بنشینید و نور صورت را بیشتر کنید."
      : "در این عکس چهره‌ای پیدا نشد. عکسی انتخاب کنید که صورت از روبه‌رو و واضح دیده شود.";
  }
  els.empty.hidden = faces.length > 0;

  // ruler: keep existing elements so positions animate instead of jumping
  const seen = new Set();
  for (const f of faces) {
    seen.add(String(f.id));
    let band = els.track.querySelector(`.band[data-id="${f.id}"]`);
    let pin = els.track.querySelector(`.pin[data-id="${f.id}"]`);
    if (!band) {
      band = Object.assign(document.createElement("div"), { className: "band" });
      pin = Object.assign(document.createElement("div"), { className: "pin" });
      pin.appendChild(document.createElement("span"));
      band.dataset.id = pin.dataset.id = f.id;
      band.style.setProperty("--c", colorFor(f.id));
      pin.style.setProperty("--c", colorFor(f.id));
      els.track.append(band, pin);
    }
    band.style.left = `${f.age_range[0]}%`;
    band.style.width = `${f.age_range[1] - f.age_range[0]}%`;
    band.style.bottom = "0.35rem";
    pin.style.left = `${Math.min(100, Math.max(0, f.age))}%`;
    pin.firstChild.textContent = fa(f.age);
  }
  for (const el of [...els.track.children]) {
    if (!seen.has(el.dataset.id)) el.remove();
  }
}

function drawOverlay() {
  const c = els.overlay;
  const W = c.clientWidth, H = c.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  c.width = W * ratio; c.height = H * ratio;
  const ctx = c.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (!last || !last.width) return;

  // area actually covered by the image inside the stage (object-fit: contain)
  const s = Math.min(W / last.width, H / last.height);
  const w = last.width * s, ox = (W - w) / 2, oy = (H - last.height * s) / 2;
  ctx.font = `800 ${Math.max(14, Math.round(w / 32))}px Vazirmatn, sans-serif`;
  ctx.textBaseline = "top";
  for (const f of last.faces) {
    let x = f.box.x * s;
    const y = oy + f.box.y * s, bw = f.box.w * s, bh = f.box.h * s;
    if (mode === "camera") x = w - x - bw;          // the video is shown mirrored
    x += ox;
    const col = colorFor(f.id);
    ctx.lineWidth = Math.max(2, w / 300);
    ctx.strokeStyle = col;
    ctx.strokeRect(x, y, bw, bh);

    const label = `${fa(f.age)} سال، ${GENDER[f.gender]}`;
    const tw = ctx.measureText(label).width + 14;
    const th = parseInt(ctx.font.split(" ")[1], 10) * 1.5;
    const ty = y - th >= 0 ? y - th : y + bh;
    ctx.fillStyle = col;
    ctx.fillRect(x, ty, tw, th);
    ctx.fillStyle = "#fff";
    ctx.direction = "rtl";
    ctx.textAlign = "right";
    ctx.fillText(label, x + tw - 7, ty + th * 0.18);
  }
}
window.addEventListener("resize", drawOverlay);

// ------------------------------------------------------------------ photo mode
async function analysePhoto(file) {
  if (!file) return;
  if (!/^image\/(jpeg|png|webp)$/.test(file.type)) {
    setStatus("این نوع فایل پشتیبانی نمی‌شود. یک عکس JPEG، PNG یا WebP انتخاب کنید.", true);
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    setStatus("حجم عکس بیشتر از ۱۰ مگابایت است. عکس کوچک‌تری انتخاب کنید.", true);
    return;
  }
  els.photo.src = URL.createObjectURL(file);
  await els.photo.decode().catch(() => {});
  els.drop.hidden = true;
  els.view.hidden = false;
  els.photo.hidden = false;
  els.another.hidden = false;
  renderResults(null);
  setStatus("در حال بررسی عکس…");

  try {
    const body = new FormData();
    body.append("file", file);
    const res = await fetch("/api/predict", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "خطای سرور");
    setStatus("");
    els.meter.textContent = `${fa(data.faces.length)} چهره در ${fa(data.time_ms)} میلی‌ثانیه`;
    renderResults(data);
  } catch (err) {
    setStatus(`بررسی عکس انجام نشد: ${err.message}`, true);
  }
}

els.file.addEventListener("change", () => analysePhoto(els.file.files[0]));
els.drop.addEventListener("dragover", (e) => { e.preventDefault(); els.drop.classList.add("dragging"); });
els.drop.addEventListener("dragleave", () => els.drop.classList.remove("dragging"));
els.drop.addEventListener("drop", (e) => {
  e.preventDefault();
  els.drop.classList.remove("dragging");
  analysePhoto(e.dataTransfer.files[0]);
});
els.another.addEventListener("click", () => els.file.click());

function resetPhoto() {
  els.view.hidden = true;
  els.drop.hidden = false;
  els.another.hidden = true;
  els.file.value = "";
  els.meter.textContent = "";
  setStatus("");
  renderResults(null);
}

// ------------------------------------------------------------------ camera mode
async function startCamera() {
  els.drop.hidden = true;
  els.view.hidden = false;
  els.photo.hidden = true;
  els.video.hidden = false;
  renderResults(null);
  setStatus("در حال روشن کردن دوربین…");
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" } });
  } catch (err) {
    setStatus("دسترسی به دوربین داده نشد. از تنظیمات مرورگر اجازه دوربین را برای این صفحه فعال کنید.", true);
    return;
  }
  els.video.srcObject = stream;
  await els.video.play();
  els.stop.hidden = false;

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/api/stream`);
  ws.binaryType = "arraybuffer";
  const grab = document.createElement("canvas");
  let busy = false, frames = 0, since = performance.now();
  camera = { stream, ws, timer: null };

  const send = () => {
    if (!camera || ws.readyState !== WebSocket.OPEN || busy || !els.video.videoWidth) return;
    const scale = Math.min(1, 480 / els.video.videoWidth);
    grab.width = els.video.videoWidth * scale;
    grab.height = els.video.videoHeight * scale;
    grab.getContext("2d").drawImage(els.video, 0, 0, grab.width, grab.height);
    busy = true;
    grab.toBlob((blob) => blob ? ws.send(blob) : (busy = false), "image/jpeg", 0.8);
  };

  ws.onopen = () => { setStatus(""); camera.timer = setInterval(send, 30); };
  ws.onmessage = (e) => {
    busy = false;
    const data = JSON.parse(e.data);
    if (data.error) return;
    renderResults(data);
    frames += 1;
    const now = performance.now();
    if (now - since > 1000) {
      els.meter.textContent = `${fa(frames * 1000 / (now - since))} فریم در ثانیه`;
      frames = 0; since = now;
    }
  };
  ws.onerror = () => setStatus("ارتباط با سرور قطع شد. صفحه را دوباره باز کنید.", true);
}

function stopCamera() {
  if (!camera) return;
  clearInterval(camera.timer);
  camera.ws.close();
  camera.stream.getTracks().forEach((t) => t.stop());
  camera = null;
  els.video.srcObject = null;
  els.stop.hidden = true;
}

els.stop.addEventListener("click", () => { stopCamera(); selectMode("photo"); });

// ------------------------------------------------------------------ tabs
function selectMode(next) {
  if (next === mode && (next === "photo" || camera)) return;
  stopCamera();
  mode = next;
  els.tabPhoto.setAttribute("aria-selected", String(next === "photo"));
  els.tabCamera.setAttribute("aria-selected", String(next === "camera"));
  els.video.hidden = next !== "camera";
  els.meter.textContent = "";
  if (next === "photo") resetPhoto(); else startCamera();
}
els.tabPhoto.addEventListener("click", () => selectMode("photo"));
els.tabCamera.addEventListener("click", () => selectMode("camera"));

renderResults(null);
