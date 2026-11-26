import * as ort from "onnxruntime-web";
import { getClassMeta, MODEL_PATHS, type ModelVariant } from "./labels";

export const INPUT_SIZE = 640;

export interface Detection {
  id: string;
  classId: number;
  code: string;
  label: string;
  color: string;
  confidence: number;
  /** Bounding box in original image pixel coordinates */
  box: {
    x1: number;
    y1: number;
    x2: number;
    y2: number;
    width: number;
    height: number;
  };
}

export interface InferenceResult {
  variant: ModelVariant;
  detections: Detection[];
  inferenceMs: number;
  numClasses: number;
}

const sessionCache = new Map<ModelVariant, ort.InferenceSession>();
let ortConfigured = false;

function configureOrt() {
  if (ortConfigured) return;
  ort.env.wasm.wasmPaths = "/ort/";
  ort.env.wasm.numThreads = 1;
  ortConfigured = true;
}

export async function checkModelExists(variant: ModelVariant): Promise<boolean> {
  try {
    const res = await fetch(MODEL_PATHS[variant], { method: "HEAD" });
    return res.ok;
  } catch {
    return false;
  }
}

async function getSession(variant: ModelVariant): Promise<ort.InferenceSession> {
  const cached = sessionCache.get(variant);
  if (cached) return cached;

  configureOrt();
  const modelUrl = MODEL_PATHS[variant];
  const exists = await checkModelExists(variant);
  if (!exists) {
    throw new Error(
      `File model ${modelUrl} belum ditemukan. Ekspor model ke ONNX lalu simpan di public${modelUrl}.`
    );
  }

  const session = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });

  sessionCache.set(variant, session);
  return session;
}

interface LetterboxResult {
  tensorData: Float32Array;
  scale: number;
  padX: number;
  padY: number;
}

function preprocessLetterbox(image: HTMLImageElement): LetterboxResult {
  const srcW = image.naturalWidth;
  const srcH = image.naturalHeight;

  const scale = Math.min(INPUT_SIZE / srcW, INPUT_SIZE / srcH);
  const newW = Math.round(srcW * scale);
  const newH = Math.round(srcH * scale);
  const padX = Math.floor((INPUT_SIZE - newW) / 2);
  const padY = Math.floor((INPUT_SIZE - newH) / 2);

  const canvas = document.createElement("canvas");
  canvas.width = INPUT_SIZE;
  canvas.height = INPUT_SIZE;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    throw new Error("Canvas 2D context tidak tersedia di browser.");
  }

  // Standard Ultralytics YOLOv8 letterbox gray padding (114, 114, 114)
  ctx.fillStyle = "rgb(114, 114, 114)";
  ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  ctx.drawImage(image, padX, padY, newW, newH);

  const { data } = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const planeSize = INPUT_SIZE * INPUT_SIZE;
  const tensorData = new Float32Array(3 * planeSize);

  for (let i = 0; i < planeSize; i++) {
    const offset = i * 4;
    tensorData[i] = data[offset] / 255.0; // R
    tensorData[planeSize + i] = data[offset + 1] / 255.0; // G
    tensorData[2 * planeSize + i] = data[offset + 2] / 255.0; // B
  }

  return { tensorData, scale, padX, padY };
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

function applyNMS(candidates: Detection[], iouThreshold: number): Detection[] {
  const sorted = [...candidates].sort((a, b) => b.confidence - a.confidence);
  const kept: Detection[] = [];

  for (const cand of sorted) {
    let suppressed = false;
    for (const existing of kept) {
      if (
        existing.classId === cand.classId &&
        computeIoU(existing.box, cand.box) > iouThreshold
      ) {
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

export async function runYoloInference(
  image: HTMLImageElement,
  variant: ModelVariant,
  confThreshold = 0.25,
  iouThreshold = 0.45
): Promise<InferenceResult> {
  const session = await getSession(variant);
  const { tensorData, scale, padX, padY } = preprocessLetterbox(image);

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
    // Also support transposed [1, numAnchors, 4 + numClasses]
    const isChannelFirst = dims[1] < dims[2];
    const numAttrs = isChannelFirst ? dims[1] : dims[2];
    const numAnchors = isChannelFirst ? dims[2] : dims[1];
    const numClasses = numAttrs - 4;

    const imgW = image.naturalWidth;
    const imgH = image.naturalHeight;
    const candidates: Detection[] = [];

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

      if (bestScore < confThreshold || bestClass < 0) continue;

      const cx = readVal(0, i);
      const cy = readVal(1, i);
      const bw = readVal(2, i);
      const bh = readVal(3, i);

      const x1 = Math.max(0, Math.min(imgW, (cx - bw / 2 - padX) / scale));
      const y1 = Math.max(0, Math.min(imgH, (cy - bh / 2 - padY) / scale));
      const x2 = Math.max(0, Math.min(imgW, (cx + bw / 2 - padX) / scale));
      const y2 = Math.max(0, Math.min(imgH, (cy + bh / 2 - padY) / scale));

      const width = x2 - x1;
      const height = y2 - y1;
      if (width <= 1 || height <= 1) continue;

      const meta = getClassMeta(bestClass, numClasses);
      candidates.push({
        id: `${variant}-${bestClass}-${i}`,
        classId: bestClass,
        code: meta.code,
        label: meta.label,
        color: meta.color,
        confidence: bestScore,
        box: { x1, y1, x2, y2, width, height },
      });
    }

    const detections = applyNMS(candidates, iouThreshold);

    return {
      variant,
      detections,
      inferenceMs,
      numClasses,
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
