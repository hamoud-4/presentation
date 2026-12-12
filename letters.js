// Arabic sign language letters
const $ = (id) => document.getElementById(id);
const video = $("webcam"), canvas = $("overlay"), ctx = canvas.getContext("2d");
const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18";
const TASKS = "https://storage.googleapis.com/mediapipe-models";

// Settings

const MODEL = "MLP"; // "CNN" or "MLP"
const LETTER_SHAPE = MODEL === "MLP" ? [1, 63] : [1, 21, 3];
const HOLD_MS = 600, LETTER_MIN_CONF = 0.72, ALPHA = 0.65;

let labels, model, handLandmarker, drawer, handConns;
let lastVideoTime = -1;

// Load a Keras 3 model: TensorFlow.js needs a few names changed in model.json
function fixModel(json) {
  const text = JSON.stringify(json.modelTopology).replaceAll('"batch_shape"', '"batch_input_shape"');
  json.modelTopology = JSON.parse(text, (key, value) =>
    key === "dtype" && value && typeof value === "object" ? value.config?.name ?? "float32" : value);

  const { name, layers = [] } = json.modelTopology.model_config?.config ?? {};
  for (const { class_name, config } of layers) {
    if (class_name !== "Bidirectional") continue;
    for (const side of [config.layer, config.backward_layer]) {
      if (side?.config.name) side.config.name = side.config.name.replace(/^(forward|backward)_/, "");
    }
  }
  for (const w of json.weightsManifest.flatMap((g) => g.weights)) {
    w.name = w.name.replace(`${name}/`, "").replace("/lstm_cell/", "/");
  }
  return json;
}

const loadModel = (url) => tf.loadLayersModel(url, {
  fetchFunc: async (path, init) => {
    const response = await fetch(path, init);
    if (!response.ok || !path.endsWith("model.json")) return response;
    return new Response(JSON.stringify(fixModel(await response.json())));
  }
});

// Helpers
function drawSkeleton(points, connections, dots = points) {
  drawer.drawConnectors(points, connections, { color: "#fff", lineWidth: 1 });
  drawer.drawLandmarks(dots, { color: "#2563eb", fillColor: "#2563eb", radius: 2 });
}

function predict(data, shape) {
  const probs = tf.tidy(() => model.predict(tf.tensor(data, shape)).dataSync());
  const best = probs.indexOf(Math.max(...probs));
  return { best, prob: probs[best] };
}

// make the hand independent of position and size
function normalizeHand(lms, flip = 1) {
  const wrist = lms[0];
  const pts = lms.map((p) => [(p.x - wrist.x) * flip, p.y - wrist.y, p.z - wrist.z]);
  const scale = Math.hypot(...pts[9]) || 1;
  return pts.flat().map((v) => v / scale);
}

let smoothed = null, candidate = "", holdStart = 0, typed = "";

function smooth(raw) {
  smoothed = raw.map((p, i) => {
    const old = smoothed?.[i] ?? p;
    const mix = (k) => ALPHA * p[k] + (1 - ALPHA) * old[k];
    return { x: mix("x"), y: mix("y"), z: mix("z") };
  });
  return smoothed;
}

function processLetter(now) {
  const res = handLandmarker.detectForVideo(video, now);
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!res.landmarks.length) {
    smoothed = null; candidate = ""; typed = "";
    showLetter("؟", "مفيش");
    return;
  }

  const lms = smooth(res.landmarks[0]);
  const isLeft = res.handedness[0]?.[0]?.categoryName === "Left";
  drawSkeleton(lms, handConns);

  // Fix the camera stretch (training images were square)
  const ratio = video.videoWidth / video.videoHeight;
  const square = lms.map((p) => ({ x: p.x * ratio, y: p.y, z: p.z * ratio }));
  const { best, prob } = predict(normalizeHand(square, isLeft ? -1 : 1), LETTER_SHAPE);
  const letter = labels.index_to_arabic[best] ?? "؟";
  showLetter(letter, isLeft ? "شمال" : "يمين");
  typeWhenHeld(letter, prob, now);
}

function showLetter(letter, hand) {
  $("arabicChar").textContent = letter;
  $("handInfo").textContent = `الإيد: ${hand}`;
}

// Type a letter after holding it
function typeWhenHeld(letter, prob, now) {
  if (prob < LETTER_MIN_CONF) holdStart = now;
  else if (letter !== candidate) { candidate = letter; holdStart = now; }
  else if (letter !== typed && now - holdStart >= HOLD_MS) { $("sentenceBox").textContent += letter; typed = letter; }
}

// Buttons and keyboard
function edit(change) {
  $("sentenceBox").textContent = change($("sentenceBox").textContent);
  typed = "";
  holdStart = performance.now();
}
window.addSpace = () => edit((t) => t + " ");
window.backspaceText = () => edit((t) => t.slice(0, -1));
window.clearText = () => edit(() => "");

const KEYS = { Space: addSpace, Backspace: backspaceText, Escape: clearText };
addEventListener("keydown", (e) => {
  if (!Object.hasOwn(KEYS, e.code)) return;
  e.preventDefault();
  KEYS[e.code]();
});

// Start
function loop() {
  requestAnimationFrame(loop);
  if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  const now = performance.now();
  processLetter(now);
}

try {
  $("statusText").textContent = "بيحمل النظام...";
  const response = await fetch("../ArSL21L_output/tfjs_models/labels.json");
  if (!response.ok) throw new Error("Failed to load labels.json");
  labels = await response.json();
  model = await loadModel(`../ArSL21L_output/tfjs_models/${MODEL}/model.json`);

  const mp = await import(`${MP}/vision_bundle.mjs`);
  const vision = await mp.FilesetResolver.forVisionTasks(`${MP}/wasm`);
  const options = (path, settings) => ({
    baseOptions: { modelAssetPath: `${TASKS}/${path}`, delegate: "GPU" },
    runningMode: "VIDEO",
    ...settings
  });
  handLandmarker = await mp.HandLandmarker.createFromOptions(vision, options(
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    { numHands: 1 }
  ));
  handConns = mp.HandLandmarker.HAND_CONNECTIONS;
  drawer = new mp.DrawingUtils(ctx);

  video.srcObject = await navigator.mediaDevices.getUserMedia({
    video: { width: 640, height: 480, facingMode: "user" }
  });
  await video.play();
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  $("statusText").textContent = "جاهز";
  requestAnimationFrame(loop);
} catch (e) {
  $("statusText").textContent = "حصلت مشكلة: " + e.message;
  console.error(e);
}