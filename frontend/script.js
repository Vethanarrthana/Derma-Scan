const $ = id => document.getElementById(id);
const video = $("video"), preview = $("preview"), canvas = $("canvas");
let stream = null, timer = null, run = 0;
const notes = {
  healthy: "No listed disease was matched. This does not rule out a problem.",
  disease: "This is the model's closest match. Get it confirmed by a dermatologist.",
  unsure: "Retake the photo closer, sharper and in better light.",
  no_skin: "Fill the box with skin and try again."
};
function show(d) {
  document.body.className = d.status;
  $("title").textContent = d.title;
  $("note").textContent = notes[d.status];
  $("bars").replaceChildren(...d.top.map(t => {
    const el = document.createElement("div"), fill = document.createElement("i");
    el.className = "bar";
    el.textContent = `${t.label}: ${(t.confidence * 100).toFixed(1)}%`;
    fill.style.width = `${t.confidence * 100}%`;
    el.append(fill); return el;
  }));
}
async function send(blob, id) {
  const body = new FormData(); body.append("file", blob, "skin.jpg");
  try {
    const r = await fetch("/api/predict", { method: "POST", body });
    const d = await r.json();
    if (id !== run) return;
    if (!r.ok) throw new Error(d.detail);
    show(d);
  } catch (e) {
    if (id !== run) return;
    document.body.className = ""; $("title").textContent = "Couldn't scan";
    $("note").textContent = e.message; $("bars").replaceChildren();
  }
}
function stop() {
  run++; clearTimeout(timer);
  stream?.getTracks().forEach(t => t.stop()); stream = null;
  $("cam").textContent = "Start live scan";
}
function loop(id) {
  if (id !== run) return;
  const s = Math.min(video.videoWidth, video.videoHeight) * 0.7;
  if (!s) { timer = setTimeout(() => loop(id), 300); return; }
  canvas.width = canvas.height = 448;
  canvas.getContext("2d").drawImage(video, (video.videoWidth - s) / 2, (video.videoHeight - s) / 2, s, s, 0, 0, 448, 448);
  canvas.toBlob(async b => { await send(b, id); if (id === run) timer = setTimeout(() => loop(id), 1500); }, "image/jpeg", 0.9);
}
$("cam").onclick = async () => {
  if (stream) return stop();
  stop(); const id = run;
  try {
    const s = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    if (id !== run) return s.getTracks().forEach(t => t.stop());
    stream = s; video.srcObject = s; video.hidden = false; preview.hidden = true;
    $("cam").textContent = "Stop scan"; loop(id);
  } catch { $("note").textContent = "Camera unavailable. Allow access or upload a photo."; }
};
$("file").onchange = e => {
  const f = e.target.files[0]; if (!f) return;
  stop(); preview.src = URL.createObjectURL(f); preview.hidden = false; video.hidden = true;
  $("title").textContent = "Scanning…"; send(f, run); e.target.value = "";
};
