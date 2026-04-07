const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");

const statusEl = document.getElementById("status");
const predEl = document.getElementById("pred");
const transcriptEl = document.getElementById("transcript");

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const clearBtn = document.getElementById("clearBtn");
const guidedBtn = document.getElementById("guidedBtn");
const captureBtn = document.getElementById("captureBtn");
const trainButtons = [...document.querySelectorAll("button[data-word]")];

const WORDS = ["GOOD MORNING", "YES", "NO", "HOW ARE YOU"];
const trainingData = Object.fromEntries(WORDS.map((w) => [w, []]));
let centroids = Object.fromEntries(WORDS.map((w) => [w, null]));

let latestFeature = null;
let recognizing = false;
let lastAcceptedAt = 0;
let transcript = [];
let trainMode = null;
let trainUntil = 0;
let guidedRunning = false;
let captureMode = false;
let captureUntil = 0;
let captureBuffer = [];

let neutralMouthOpen = 0.02;
let lastMouthOpen = 0.02;
let mouthMotionEma = 0;
let lastPredWord = null;
let stablePredCount = 0;

const LIPS_INDEXES = [
  61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
  291, 308, 324, 318, 402, 317, 14, 87, 178, 88,
  95, 185, 40, 39, 37, 0, 267, 269, 270, 409,
  415, 310, 311, 312, 13, 82, 81, 42, 183, 78,
];

function setStatus(msg) {
  statusEl.textContent = `Status: ${msg}`;
}

function resetPredictionLatch() {
  lastPredWord = null;
  stablePredCount = 0;
}

function dist(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

function meanVector(vectors) {
  if (!vectors.length) return null;
  const len = vectors[0].length;
  const sum = new Array(len).fill(0);
  for (const v of vectors) {
    for (let i = 0; i < len; i += 1) sum[i] += v[i];
  }
  return sum.map((x) => x / vectors.length);
}

function cosineSimilarity(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (!na || !nb) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function extractFeature(landmarks) {
  const lipPoints = LIPS_INDEXES.map((i) => landmarks[i]);

  let cx = 0;
  let cy = 0;
  lipPoints.forEach((p) => {
    cx += p.x;
    cy += p.y;
  });
  cx /= lipPoints.length;
  cy /= lipPoints.length;

  const left = landmarks[61];
  const right = landmarks[291];
  const norm = dist(left, right) || 1e-6;

  const feature = [];
  lipPoints.forEach((p) => {
    feature.push((p.x - cx) / norm, (p.y - cy) / norm);
  });

  const upper = landmarks[13];
  const lower = landmarks[14];
  feature.push(dist(upper, lower) / norm);

  return feature;
}

function updateSpeechActivity(mouthOpen, isTraining) {
  const delta = Math.abs(mouthOpen - lastMouthOpen);
  lastMouthOpen = mouthOpen;
  mouthMotionEma = 0.85 * mouthMotionEma + 0.15 * delta;

  const looksNeutral = mouthMotionEma < 0.0035 && mouthOpen < neutralMouthOpen + 0.018;
  if (!isTraining && looksNeutral) {
    neutralMouthOpen = 0.98 * neutralMouthOpen + 0.02 * mouthOpen;
  }

  return mouthOpen > neutralMouthOpen + 0.009 || mouthMotionEma > 0.0022;
}

function updateCentroids() {
  for (const w of WORDS) {
    centroids[w] = meanVector(trainingData[w]);
  }
}

function inferWord(feature) {
  const scores = [];

  for (const w of WORDS) {
    if (!centroids[w]) continue;
    scores.push({ word: w, score: cosineSimilarity(feature, centroids[w]) });
  }

  if (!scores.length) return { word: null, score: -1, margin: 0 };
  scores.sort((a, b) => b.score - a.score);

  let best = scores[0];
  const second = scores[1] || { word: null, score: 0 };
  const margin = best.score - second.score;

  return { word: best.word, score: best.score, margin: best.score - second.score };
}

function maybeAppendWord(word, score) {
  const now = performance.now();
  const threshold = 0.9;
  const cooldownMs = 1400;

  if (score < threshold) return false;
  if (now - lastAcceptedAt < cooldownMs) return false;

  transcript.push(word);
  transcriptEl.textContent = `Transcript: ${transcript.join(" ")}`;
  lastAcceptedAt = now;
  return true;
}

function predictFromCaptureBuffer() {
  if (!captureBuffer.length) {
    setStatus("No lip movement captured. Try Capture Word again.");
    predEl.textContent = "Current: Capture failed (no motion)";
    return;
  }

  const avgFeature = meanVector(captureBuffer);
  const { word, score, margin } = inferWord(avgFeature);
  if (!word) {
    setStatus("Train words first.");
    return;
  }

  if (score < 0.88 || margin < 0.006) {
    predEl.textContent = `Current: Uncertain (${word}, conf: ${score.toFixed(3)})`;
    setStatus("Low confidence. Capture again with clearer lip motion.");
    return;
  }

  predEl.textContent = `Current: ${word} (conf: ${score.toFixed(3)}, gap: ${margin.toFixed(3)})`;
  transcript.push(word);
  transcriptEl.textContent = `Transcript: ${transcript.join(" ")}`;
  setStatus(`Captured: ${word}`);
}

function startTrainingWord(word, durationMs = 2000) {
  trainingData[word] = [];
  trainMode = word;
  trainUntil = performance.now() + durationMs;
  resetPredictionLatch();
  setStatus(`Training ${word} for ${Math.round(durationMs / 1000)} seconds. Mouth "${word}" repeatedly.`);
}

function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function setupCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 960, height: 540 },
    audio: false,
  });
  video.srcObject = stream;

  await new Promise((resolve) => {
    video.onloadedmetadata = () => resolve();
  });

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
}

function drawLipMesh(landmarks) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "rgba(14, 165, 233, 0.9)";
  LIPS_INDEXES.forEach((idx) => {
    const p = landmarks[idx];
    ctx.beginPath();
    ctx.arc((1 - p.x) * canvas.width, p.y * canvas.height, 1.7, 0, 2 * Math.PI);
    ctx.fill();
  });
}

const faceMesh = new FaceMesh({
  locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`,
});

faceMesh.setOptions({
  maxNumFaces: 1,
  refineLandmarks: true,
  minDetectionConfidence: 0.7,
  minTrackingConfidence: 0.7,
});

faceMesh.onResults((results) => {
  if (!results.multiFaceLandmarks || !results.multiFaceLandmarks.length) {
    predEl.textContent = "Current: No face detected";
    resetPredictionLatch();
    return;
  }

  const landmarks = results.multiFaceLandmarks[0];
  drawLipMesh(landmarks);

  latestFeature = extractFeature(landmarks);
  const mouthOpen = latestFeature[latestFeature.length - 1];
  const speakingActive = updateSpeechActivity(mouthOpen, Boolean(trainMode));

  if (trainMode && performance.now() < trainUntil) {
    trainingData[trainMode].push(latestFeature);
    predEl.textContent = `Current: Training ${trainMode} (${trainingData[trainMode].length} samples)`;
    return;
  }

  if (trainMode && performance.now() >= trainUntil) {
    trainMode = null;
    updateCentroids();
    setStatus("Training captured. Train others or start recognition.");
  }

  if (captureMode && performance.now() < captureUntil) {
    if (speakingActive) captureBuffer.push(latestFeature);
    predEl.textContent = `Current: Capturing... ${captureBuffer.length} frames`;
    return;
  }

  if (captureMode && performance.now() >= captureUntil) {
    captureMode = false;
    predictFromCaptureBuffer();
    return;
  }

  if (!recognizing || !latestFeature) return;

  if (!speakingActive) {
    predEl.textContent = "Current: Waiting lip movement";
    resetPredictionLatch();
    return;
  }

  const { word, score, margin } = inferWord(latestFeature);
  if (!word) {
    predEl.textContent = "Current: Train words first";
    resetPredictionLatch();
    return;
  }

  if (word === lastPredWord) {
    stablePredCount += 1;
  } else {
    lastPredWord = word;
    stablePredCount = 1;
  }

  predEl.textContent = `Current: ${word} (conf: ${score.toFixed(3)}, gap: ${margin.toFixed(3)}, stable: ${stablePredCount}/2)`;

  if (margin < 0.008) return;

  if (stablePredCount >= 2 && maybeAppendWord(word, score)) {
    resetPredictionLatch();
  }
});

async function main() {
  try {
    await setupCamera();
    setStatus("Camera ready. Train each word before recognition.");

    const camera = new Camera(video, {
      onFrame: async () => {
        await faceMesh.send({ image: video });
      },
      width: video.videoWidth,
      height: video.videoHeight,
    });

    camera.start();
  } catch (err) {
    console.error(err);
    setStatus("Failed to initialize camera. Allow webcam permission and use HTTPS or localhost.");
  }
}

trainButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const word = btn.dataset.word;
    if (!latestFeature) {
      setStatus("Face not detected yet. Look at camera first.");
      return;
    }

    startTrainingWord(word, 2000);
  });
});

guidedBtn.addEventListener("click", async () => {
  if (guidedRunning) return;
  if (!latestFeature) {
    setStatus("Face not detected yet. Look at camera first.");
    return;
  }

  guidedRunning = true;
  recognizing = false;
  resetPredictionLatch();
  const sequence = ["GOOD MORNING", "YES", "NO", "HOW ARE YOU"];

  try {
    for (const word of sequence) {
      setStatus(`Get ready for ${word}...`);
      await wait(1000);
      startTrainingWord(word, 2000);
      await wait(2200);
      updateCentroids();
      setStatus(`${word} captured.`);
      await wait(500);
    }

    recognizing = true;
    setStatus("Guided training complete. Recognition running.");
  } finally {
    guidedRunning = false;
  }
});

startBtn.addEventListener("click", () => {
  const ready = WORDS.filter((w) => !!centroids[w]).length;
  if (ready < 3) {
    setStatus("Train at least 3 words before starting recognition.");
    return;
  }
  recognizing = true;
  resetPredictionLatch();
  setStatus("Recognition running.");
});

stopBtn.addEventListener("click", () => {
  recognizing = false;
  resetPredictionLatch();
  setStatus("Recognition stopped.");
});

clearBtn.addEventListener("click", () => {
  transcript = [];
  transcriptEl.textContent = "Transcript: ";
  setStatus("Transcript cleared.");
});

captureBtn.addEventListener("click", () => {
  const ready = WORDS.filter((w) => !!centroids[w]).length;
  if (ready < 3) {
    setStatus("Train at least 3 words first.");
    return;
  }
  if (!latestFeature) {
    setStatus("Face not detected yet. Look at camera first.");
    return;
  }

  recognizing = false;
  resetPredictionLatch();
  captureMode = true;
  captureBuffer = [];
  captureUntil = performance.now() + 1000;
  setStatus("Capture started: mouth ONE word now.");
});

main();
