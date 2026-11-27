import * as ort from "onnxruntime-web";
import {
  DEFAULT_INFERENCE_OPTIONS,
  getClassMeta,
  MODEL_PATH,
} from "./labels";

export const INPUT_SIZE = 640;
export const ROAD_ROI_TOP_RATIO = DEFAULT_INFERENCE_OPTIONS.roiTopRatio;
const MIN_CANDIDATE_CONF = 0.04; // Supports slider down to 0.05 without re-running ONNX

export type LoadPhase = "downloading" | "compiling" | "inferring" | "ready";

export interface ModelProgress {
  phase: LoadPhase;
  /** 0 to 100 */
  percent: number;
  loadedMb?: number;
  totalMb?: number;
}

export interface PostProcessOptions {
  confThreshold?: number;
  iouThreshold?: number;
  roadRoiFilter?: boolean;
  /** Ratio 0.00 to 0.60 (default 0.35) */
  roiTopRatio?: number;
  agnosticNms?: boolean;
}

export interface InferenceOptions extends PostProcessOptions {
  onProgress?: (progress: ModelProgress) => void;
}

export interface Detection {
  id: string;
  classId: number;
  code: string;
  name: string;
  label: string;
  color: string;
  confidence: number;
  /** Bounding box in original source pixel coordinates */
  box: {
    x1: number;
    y1: number;
    x2: number;
    y2: number;
    width: number;
    height: number;
  };
}

export interface RawAnchorCandidate {
  anchorIndex: number;
  classId: number;
  confidence: number;
  box: Detection["box"];
}

export interface RawInferenceOutput {
  candidates: RawAnchorCandidate[];
  inferenceMs: number;
  numClasses: number;
  srcW: number;
  srcH: number;
}

export interface InferenceResult {
  detections: Detection[];
  inferenceMs: number;
  numClasses: number;
  filteredByRoi: number;
}

export type ImageSource = HTMLImageElement | HTMLCanvasElement | HTMLVideoElement;

let cachedSession: ort.InferenceSession | null = null;
let sessionPromise: Promise<ort.InferenceSession> | null = null;
let modelCheckPromise: Promise<boolean> | null = null;
let ortConfigured = false;
const progressListeners = new Set<(progress: ModelProgress) => void>();

// Reusable letterbox canvas & CHW tensor buffer to avoid per-frame GC spikes on mobile
let letterboxCanvas: HTMLCanvasElement | null = null;
let letterboxCtx: CanvasRenderingContext2D | null = null;
const reusableTensorBuffer = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);

function configureOrt() {
  if (ortConfigured) return;
  ort.env.wasm.wasmPaths = "/ort/";
  ort.env.wasm.numThreads = 1;
  ortConfigured = true;
}

function notifyProgress(progress: ModelProgress) {
  for (const listener of progressListeners) {
    listener(progress);
  }
}

export function isSessionCached(): boolean {
  return cachedSession !== null;
}

export async function checkModelExists(): Promise<boolean> {
  if (cachedSession) return true;
  if (modelCheckPromise) return modelCheckPromise;

  // Use a 1-byte Range GET instead of HEAD to avoid Chromium dev net::ERR_ABORTED noise
  modelCheckPromise = fetch(MODEL_PATH, {
    method: "GET",
    headers: { Range: "bytes=0-0" },
  })
    .then(async (res) => {
      await res.arrayBuffer().catch(() => null);
      return res.ok || res.status === 206;
    })
    .catch(() => {
      modelCheckPromise = null;
      return false;
    });

  return modelCheckPromise;
}

async function fetchModelBytesWithProgress(): Promise<Uint8Array> {
  const res = await fetch(MODEL_PATH);
  if (!res.ok) {
    throw new Error(
      `Model file ${MODEL_PATH} was not found (HTTP ${res.status}). Place best.onnx inside public/models/best.onnx.`
    );
  }

  const contentLength = Number(res.headers.get("Content-Length") || 0);
  const totalMb = contentLength > 0 ? contentLength / (1024 * 1024) : 12.2;

  if (!res.body) {
    const buf = await res.arrayBuffer();
    notifyProgress({
      phase: "downloading",
      percent: 100,
      loadedMb: totalMb,
      totalMb,
    });
    return new Uint8Array(buf);
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      received += value.byteLength;
      const pct =
        contentLength > 0
          ? Math.min(99, Math.round((received / contentLength) * 100))
          : 60;
      notifyProgress({
        phase: "downloading",
        percent: pct,
        loadedMb: received / (1024 * 1024),
        totalMb,
      });
    }
  }

  const fullBytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    fullBytes.set(chunk, offset);
    offset += chunk.byteLength;
  }

  notifyProgress({
    phase: "downloading",
    percent: 100,
    loadedMb: received / (1024 * 1024),
    totalMb,
  });

  return fullBytes;
}

async function getSession(
  onProgress?: (progress: ModelProgress) => void
): Promise<ort.InferenceSession> {
  if (cachedSession) return cachedSession;

  if (onProgress) {
    progressListeners.add(onProgress);
  }

  if (!sessionPromise) {
    configureOrt();
    sessionPromise = (async () => {
      try {
        notifyProgress({
          phase: "downloading",
          percent: 5,
          loadedMb: 0,
          totalMb: 12.2,
        });

        const modelBytes = await fetchModelBytesWithProgress();

        notifyProgress({
          phase: "compiling",
          percent: 100,
        });

        const session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });

        cachedSession = session;
        modelCheckPromise = Promise.resolve(true);
        notifyProgress({ phase: "ready", percent: 100 });
        return session;
      } catch (err) {
        sessionPromise = null;
        throw err;
      } finally {
        progressListeners.clear();
      }
    })();
  }

  try {
    return await sessionPromise;
  } finally {
    if (onProgress) {
      progressListeners.delete(onProgress);
    }
  }
}

function getSourceDimensions(source: ImageSource): { srcW: number; srcH: number } {
  if (source instanceof HTMLVideoElement) {
    return { srcW: source.videoWidth, srcH: source.videoHeight };
  }
  if (source instanceof HTMLCanvasElement) {
    return { srcW: source.width, srcH: source.height };
  }
  return { srcW: source.naturalWidth, srcH: source.naturalHeight };
}

interface LetterboxResult {
  tensorData: Float32Array;
  srcW: number;
  srcH: number;
  scale: number;
  padX: number;
  padY: number;
}

function preprocessLetterbox(source: ImageSource): LetterboxResult {
  const { srcW, srcH } = getSourceDimensions(source);
  if (!srcW || !srcH) {
    throw new Error("Invalid source dimensions for YOLOv8 preprocessing.");
  }

  const scale = Math.min(INPUT_SIZE / srcW, INPUT_SIZE / srcH);
  const newW = Math.round(srcW * scale);
  const newH = Math.round(srcH * scale);
  const padX = Math.floor((INPUT_SIZE - newW) / 2);
  const padY = Math.floor((INPUT_SIZE - newH) / 2);

  if (!letterboxCanvas || !letterboxCtx) {
    letterboxCanvas = document.createElement("canvas");
    letterboxCanvas.width = INPUT_SIZE;
    letterboxCanvas.height = INPUT_SIZE;
    letterboxCtx = letterboxCanvas.getContext("2d", {
      willReadFrequently: true,
    });
  }

  if (!letterboxCtx) {
    throw new Error("Canvas 2D context is not available in this browser.");
  }

  // Standard Ultralytics YOLOv8 letterbox gray padding (114, 114, 114)
  letterboxCtx.fillStyle = "rgb(114, 114, 114)";
  letterboxCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  letterboxCtx.drawImage(source, padX, padY, newW, newH);

  const { data } = letterboxCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const planeSize = INPUT_SIZE * INPUT_SIZE;
  const inv255 = 1 / 255.0;

  for (let i = 0; i < planeSize; i++) {
    const offset = i * 4;
    reusableTensorBuffer[i] = data[offset] * inv255; // R
    reusableTensorBuffer[planeSize + i] = data[offset + 1] * inv255; // G
    reusableTensorBuffer[2 * planeSize + i] = data[offset + 2] * inv255; // B
  }

  return {
    tensorData: reusableTensorBuffer,
    srcW,
    srcH,
    scale,
    padX,
    padY,
  };
}

function computeIoU(a: Detection["box"], b: Detection["box"]): number {
  const interX1 = Math.max(a.x1, b.x1);
  const interY1 = Math.max(a.y1, b.y1);
  const interX2 = Math.min(a.x2, b.x2);
  const interY2 = Math.min(a.y2, b.y2);

  const interW = Math.max(0, interX2 - interX1);
  const interH = Math.max(0, interY2 - interY1);
  const interArea = interW * interH;
  if (interArea === 0) return 0;

  const areaA = a.width * a.height;
  const areaB = b.width * b.height;
  return interArea / (areaA + areaB - interArea);
}

function applyNMS(
  candidates: Detection[],
  iouThreshold: number,
  agnosticNms: boolean
): Detection[] {
  const sorted = [...candidates].sort((a, b) => b.confidence - a.confidence);
  const kept: Detection[] = [];

  for (const cand of sorted) {
    let suppressed = false;
    for (const existing of kept) {
      const sameGroup = agnosticNms || existing.classId === cand.classId;
      if (sameGroup && computeIoU(existing.box, cand.box) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push(cand);
    }
  }

  return kept;
}

/**
 * Runs YOLOv8n ONNX forward pass ONCE and extracts raw candidate anchors
 * mapped to original image pixel coordinates so interactive slider / ROI drags
 * can re-filter in < 0.1 ms without re-running ONNX WASM.
 */
export async function runYoloRawInference(
  source: ImageSource,
  onProgress?: (progress: ModelProgress) => void
): Promise<RawInferenceOutput> {
  const session = await getSession(onProgress);
  onProgress?.({ phase: "inferring", percent: 100 });

  const { tensorData, srcW, srcH, scale, padX, padY } =
    preprocessLetterbox(source);

  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const inputTensor = new ort.Tensor("float32", tensorData, [
    1,
    3,
    INPUT_SIZE,
    INPUT_SIZE,
  ]);

  const start = performance.now();
  let outputs: ort.InferenceSession.OnnxValueMapType | null = null;

  try {
    outputs = await session.run({ [inputName]: inputTensor });
    const inferenceMs = performance.now() - start;

    const outputTensor = outputs[outputName];
    const dims = outputTensor.dims;
    const raw = outputTensor.data as Float32Array;

    // YOLOv8 default ONNX shape: [1, 4 + numClasses, numAnchors] (e.g. [1, 8, 8400])
    const isChannelFirst = dims[1] < dims[2];
    const numAttrs = isChannelFirst ? dims[1] : dims[2];
    const numAnchors = isChannelFirst ? dims[2] : dims[1];
    const numClasses = numAttrs - 4;

    const candidates: RawAnchorCandidate[] = [];

    const readVal = (attr: number, anchor: number) =>
      isChannelFirst
        ? raw[attr * numAnchors + anchor]
        : raw[anchor * numAttrs + attr];

    for (let i = 0; i < numAnchors; i++) {
      let bestClass = -1;
      let bestScore = -1;

      for (let c = 0; c < numClasses; c++) {
        const score = readVal(4 + c, i);
        if (score > bestScore) {
          bestScore = score;
          bestClass = c;
        }
      }

      if (bestScore < MIN_CANDIDATE_CONF || bestClass < 0) continue;

      const cx = readVal(0, i);
      const cy = readVal(1, i);
      const bw = readVal(2, i);
      const bh = readVal(3, i);

      const x1 = Math.max(0, Math.min(srcW, (cx - bw / 2 - padX) / scale));
      const y1 = Math.max(0, Math.min(srcH, (cy - bh / 2 - padY) / scale));
      const x2 = Math.max(0, Math.min(srcW, (cx + bw / 2 - padX) / scale));
      const y2 = Math.max(0, Math.min(srcH, (cy + bh / 2 - padY) / scale));

      const width = x2 - x1;
      const height = y2 - y1;
      if (width <= 1 || height <= 1) continue;

      candidates.push({
        anchorIndex: i,
        classId: bestClass,
        confidence: bestScore,
        box: { x1, y1, x2, y2, width, height },
      });
    }

    return {
      candidates,
      inferenceMs,
      numClasses,
      srcW,
      srcH,
    };
  } finally {
    inputTensor.dispose();
    if (outputs) {
      for (const tensor of Object.values(outputs)) {
        tensor.dispose();
      }
    }
  }
}

/**
 * Pure, synchronous (< 0.1 ms) post-processing on cached RawInferenceOutput.
 * Enables 60fps real-time updates while dragging the Horizon ROI line or sliders.
 */
export function postProcessYolo(
  raw: RawInferenceOutput,
  options: PostProcessOptions = {}
): InferenceResult {
  const confThreshold =
    options.confThreshold ?? DEFAULT_INFERENCE_OPTIONS.confThreshold;
  const iouThreshold =
    options.iouThreshold ?? DEFAULT_INFERENCE_OPTIONS.iouThreshold;
  const roadRoiFilter =
    options.roadRoiFilter ?? DEFAULT_INFERENCE_OPTIONS.roadRoiFilter;
  const roiTopRatio =
    options.roiTopRatio ?? DEFAULT_INFERENCE_OPTIONS.roiTopRatio;
  const agnosticNms =
    options.agnosticNms ?? DEFAULT_INFERENCE_OPTIONS.agnosticNms;

  const roiCutoffY = roiTopRatio * raw.srcH;
  const filtered: Detection[] = [];
  let filteredByRoi = 0;

  for (const cand of raw.candidates) {
    if (cand.confidence < confThreshold) continue;

    const yc = (cand.box.y1 + cand.box.y2) / 2;
    if (roadRoiFilter && roiTopRatio > 0 && yc < roiCutoffY) {
      filteredByRoi += 1;
      continue;
    }

    const meta = getClassMeta(cand.classId);
    filtered.push({
      id: `det-${cand.classId}-${cand.anchorIndex}`,
      classId: cand.classId,
      code: meta.code,
      name: meta.name,
      label: meta.label,
      color: meta.color,
      confidence: cand.confidence,
      box: cand.box,
    });
  }

  const detections = applyNMS(filtered, iouThreshold, agnosticNms);

  return {
    detections,
    inferenceMs: raw.inferenceMs,
    numClasses: raw.numClasses,
    filteredByRoi,
  };
}

export async function runYoloInference(
  source: ImageSource,
  options: InferenceOptions = {}
): Promise<InferenceResult> {
  const raw = await runYoloRawInference(source, options.onProgress);
  return postProcessYolo(raw, options);
}
