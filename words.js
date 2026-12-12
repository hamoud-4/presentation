const $ = (id) => document.getElementById(id);
const video = $("webcam"), canvas = $("overlay"), ctx = canvas.getContext("2d");
const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18";
const TASKS = "https://storage.googleapis.com/mediapipe-models";
const OUTPUT = "../ESL_output/tfjs_models";

// Settings
const MODEL = "cnn_lstm"; // "lstm" or "cnn_lstm"
const SEQ_LEN = 16, FEATURES = 171;
const WORD_MIN_CONF = 0.60;           // lower = more results
const MOTION_THRESHOLD = 0.025;       // hand shape movement
const WRIST_MOTION_THRESHOLD = 0.012; // wrist movement
const REST_LINE = 1.3;                // hands below this line are resting
const TWO_HAND_SHARE = 0.25;          // below this = one-hand sign
const MAX_GAP = 4;                    // max missing frames to fill
const MIN_MOVES_AFTER_HOLD = 3;       // movements needed to start a new sign
const SIGN_END_PAUSE = 1200;          // ms of stillness that ends a sign
const HANDS_LOST_PAUSE = 250;         // ms before hands count as gone
const MIN_SIGN_FRAMES = 8, MAX_SIGN_FRAMES = 400;
const POSE_INDICES = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24];

const zeros = (n) => Array(n).fill(0);

let labels, model, handLandmarker, poseLandmarker, drawer, handConns, poseConns;
let size, padX, padY, squareCtx, lastVideoTime = -1;
let signFrames = [], motionFrames = 0, movingCount = 0, lastMotionTime = null, lastHandsTime = 0;
let previousHands = null, waitingForMotion = false, afterHold = false;

// TensorFlow.js needs a few Keras 3 names fixed in model.json
function fixModel(json) {
  const text = JSON.stringify(json.modelTopology).replaceAll('"batch_shape"', '"batch_input_shape"');
  json.modelTopology = JSON.parse(text, (key, value) =>
    key === "dtype" && value && typeof value === "object" ? value.config?.name ?? "float32" : value);

  const name = json.modelTopology.model_config?.config?.name;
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

// Convert square-frame positions back to the screen, then draw
function draw(landmarks, connections) {
  const points = landmarks.map((p) => ({
    ...p,
    x: (p.x * size - padX) / canvas.width,
    y: (p.y * size - padY) / canvas.height
  }));
  drawer.drawConnectors(points, connections, { color: "#fff", lineWidth: 1 });
  drawer.drawLandmarks(points, { color: "#2563eb", radius: 2 });
}

// Make the hand independent of position and size
function normalizeHand(lms) {
  const wrist = lms[0];
  const pts = lms.map((p) => [p.x - wrist.x, p.y - wrist.y, p.z - wrist.z]);
  const scale = Math.hypot(...pts[9]) || 1;
  return pts.flat().map((v) => v / scale);
}

// Center and scale the pose using the shoulders
function normalizePose(lms) {
  const pts = POSE_INDICES.map((i) => [lms[i].x, lms[i].y, lms[i].z]);
  const l = pts[7], r = pts[8];
  const center = l.map((v, i) => (v + r[i]) / 2);
  const scale = Math.hypot(...l.map((v, i) => v - r[i])) || 1;
  return pts.flatMap((p) => p.map((v, i) => (v - center[i]) / scale));
}

function isRaised(wrist, body) {
  if (!body) return true;
  const l = body[11], r = body[12];
  return wrist.y - (l.y + r.y) / 2 < REST_LINE * Math.hypot(l.x - r.x, l.y - r.y);
}

// Left hand = slot 0, right hand = slot 1
function readHands({ landmarks, handedness }, body) {
  const hands = [];
  landmarks.forEach((lms, i) => {
    if (!isRaised(lms[0], body)) return;
    draw(lms, handConns);
    const { categoryName, score } = handedness[i][0];
    hands.push({ slot: categoryName === "Left" ? 0 : 1, score, wrist: lms[0], values: normalizeHand(lms) });
  });
  // Two hands can't be on the same side
  hands.sort((a, b) => b.score - a.score);
  if (hands.length === 2 && hands[0].slot === hands[1].slot) hands[1].slot = 1 - hands[0].slot;
  return hands;
}

function readFrame(now) {
  // Square mirrored copy of the video
  squareCtx.fillStyle = "black";
  squareCtx.fillRect(0, 0, size, size);
  squareCtx.save();
  squareCtx.translate(size, 0);
  squareCtx.scale(-1, 1);
  squareCtx.drawImage(video, padX, padY, canvas.width, canvas.height);
  squareCtx.restore();

  const handResult = handLandmarker.detectForVideo(squareCtx.canvas, now);
  const body = poseLandmarker.detectForVideo(squareCtx.canvas, now).landmarks[0];

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (body) draw(body, poseConns);
  return { hands: readHands(handResult, body), pose: body ? normalizePose(body) : null };
}

function isMoving(hands, previous) {
  if (!previous || hands.length !== previous.length) return true;
  const distance = (a, b) => Math.hypot(a.wrist.x - b.wrist.x, a.wrist.y - b.wrist.y);

  return hands.some((hand) => {
    const old = previous.reduce((a, b) => (distance(hand, b) < distance(hand, a) ? b : a));
    const change = hand.values.reduce((sum, v, i) => sum + Math.abs(v - old.values[i]), 0);
    return distance(hand, old) > WRIST_MOTION_THRESHOLD || change / hand.values.length > MOTION_THRESHOLD;
  });
}

// Fill short gaps
function fillGaps(track) {
  let last = -1;
  track.forEach((value, i) => {
    if (!value) return;
    if (last >= 0 && i - last - 1 <= MAX_GAP) track.fill(track[last], last + 1, i);
    last = i;
  });
  return track;
}

// Build the model input
function buildFeatures(frames) {
  const handIn = (frame, slot) => frame.hands.find((h) => h.slot === slot);
  const tracks = [0, 1].map((slot) => frames.map((f) => handIn(f, slot)?.values));

  const bothCount = frames.filter((f) => f.hands.length === 2).length;
  if (bothCount < frames.length * TWO_HAND_SHARE) {
    // One-hand sign: keep one hand only
    const votes = [0, 0];
    frames.forEach((f) => f.hands.forEach((h) => { votes[h.slot] += h.score; }));
    const main = votes[0] > votes[1] ? 0 : 1;
    tracks[main] = frames.map((f) => (handIn(f, main) ?? f.hands[0])?.values);
    tracks[1 - main] = [];
  }

  const [left, right] = tracks.map(fillGaps);
  const pose = fillGaps(frames.map((f) => f.pose));
  return frames.map((_, i) => [
    ...(left[i] ?? zeros(63)),
    ...(right[i] ?? zeros(63)),
    ...(pose[i] ?? zeros(POSE_INDICES.length * 3))
  ]);
}

// Pick 16 frames and predict
function predictSign(frames) {
  const features = buildFeatures(frames);
  const sequence = Array.from({ length: SEQ_LEN }, (_, i) =>
    features[Math.floor((i * (features.length - 1)) / (SEQ_LEN - 1))]);
  const probs = tf.tidy(() => model.predict(tf.tensor([sequence], [1, SEQ_LEN, FEATURES])).dataSync());
  const prob = Math.max(...probs);
  const confident = prob >= WORD_MIN_CONF;
  $("predictedWord").textContent = confident ? labels[probs.indexOf(prob)]?.arabic ?? "؟" : "؟";
  $("confBadge").textContent = confident ? `${Math.round(prob * 100)}%` : "--";
}

function finishSign(handsStillRaised) {
  const frames = signFrames, end = Math.max(motionFrames, MIN_SIGN_FRAMES);
  const real = !afterHold || movingCount >= MIN_MOVES_AFTER_HOLD;

  // Reset for the next sign
  signFrames = [];
  motionFrames = movingCount = 0;
  lastMotionTime = null;
  waitingForMotion = afterHold = handsStillRaised;
  if (!handsStillRaised) previousHands = null;

  // slice() removes the still frames at the end
  if (real && frames.length >= MIN_SIGN_FRAMES) predictSign(frames.slice(0, end));
}

// Detect when a sign starts and ends
function processSign(frame, now) {
  if (!frame.hands.length) {
    if (now - lastHandsTime >= HANDS_LOST_PAUSE) finishSign(false);
    return;
  }
  lastHandsTime = now;

  const moving = isMoving(frame.hands, previousHands);
  previousHands = frame.hands;
  if (waitingForMotion && !moving) return;
  waitingForMotion = false;

  signFrames.push(frame);
  if (signFrames.length > MAX_SIGN_FRAMES) {
    signFrames.shift(); // too long: drop the oldest frame
    motionFrames--;
  }
  if (moving) movingCount++;
  if (moving || lastMotionTime === null) {
    lastMotionTime = now;
    motionFrames = signFrames.length;
  }

  if (signFrames.length >= MIN_SIGN_FRAMES && now - lastMotionTime >= SIGN_END_PAUSE) finishSign(true);
}

function loop() {
  requestAnimationFrame(loop);
  if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  const now = performance.now();
  processSign(readFrame(now), now);
}

// Start
try {
  $("statusText").textContent = "بيحمل النظام...";
  const response = await fetch(`${OUTPUT}/labels.json`);
  if (!response.ok) throw new Error("Failed to load labels.json");
  labels = await response.json();
  model = await loadModel(`${OUTPUT}/${MODEL}/model.json`);

  const mp = await import(`${MP}/vision_bundle.mjs`);
  const vision = await mp.FilesetResolver.forVisionTasks(`${MP}/wasm`);
  const create = (Landmarker, path, settings) => Landmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: `${TASKS}/${path}`, delegate: "GPU" },
    runningMode: "VIDEO",
    ...settings
  });
  handLandmarker = await create(mp.HandLandmarker,
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    { numHands: 2, minHandDetectionConfidence: 0.35 });
  poseLandmarker = await create(mp.PoseLandmarker,
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    { minPoseDetectionConfidence: 0.35 });
  handConns = mp.HandLandmarker.HAND_CONNECTIONS;
  poseConns = mp.PoseLandmarker.POSE_CONNECTIONS;
  drawer = new mp.DrawingUtils(ctx);

  video.srcObject = await navigator.mediaDevices.getUserMedia({
    video: { width: 640, height: 480, facingMode: "user" }
  });
  await video.play();
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.style.transform = "none"; // the frame is already mirrored in readFrame

  // Square canvas for MediaPipe
  size = Math.max(canvas.width, canvas.height);
  padX = Math.floor((size - canvas.width) / 2);
  padY = Math.floor((size - canvas.height) / 2);
  squareCtx = Object.assign(document.createElement("canvas"), { width: size, height: size }).getContext("2d");

  $("statusText").textContent = "جاهز";
  requestAnimationFrame(loop);
} catch (e) {
  $("statusText").textContent = "حصلت مشكلة: " + e.message;
  console.error(e);
}