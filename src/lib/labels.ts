export interface DamageClassInfo {
  id: number;
  code: string;
  name: string;
  description: string;
  color: string;
  metrics: {
    precision: string;
    recall: string;
    map50: string;
    map5095: string;
    instances: number;
  };
}

export const RDD_CLASSES: DamageClassInfo[] = [
  {
    id: 0,
    code: "D00",
    name: "Longitudinal Crack",
    description: "Linear surface cracks running parallel to the traffic flow direction.",
    color: "#EF4444",
    metrics: {
      precision: "60.9%",
      recall: "52.4%",
      map50: "55.6%",
      map5095: "29.3%",
      instances: 2430,
    },
  },
  {
    id: 1,
    code: "D10",
    name: "Transverse Crack",
    description: "Perpendicular fractures cutting across the pavement lane width.",
    color: "#F59E0B",
    metrics: {
      precision: "54.3%",
      recall: "45.6%",
      map50: "46.4%",
      map5095: "20.3%",
      instances: 959,
    },
  },
  {
    id: 2,
    code: "D20",
    name: "Alligator Crack",
    description: "Interconnected fatigue cracking forming a dense web-like pattern.",
    color: "#A855F7",
    metrics: {
      precision: "66.8%",
      recall: "62.3%",
      map50: "67.6%",
      map5095: "35.8%",
      instances: 1034,
    },
  },
  {
    id: 3,
    code: "D40",
    name: "Pothole",
    description: "Localized bowl-shaped depressions in the asphalt surface.",
    color: "#06B6D4",
    metrics: {
      precision: "53.8%",
      recall: "42.8%",
      map50: "44.5%",
      map5095: "19.7%",
      instances: 584,
    },
  },
];

export function getClassMeta(classId: number): {
  code: string;
  name: string;
  label: string;
  color: string;
} {
  const cls = RDD_CLASSES[classId];
  if (cls) {
    return {
      code: cls.code,
      name: cls.name,
      label: `${cls.code} · ${cls.name}`,
      color: cls.color,
    };
  }

  return {
    code: `CLS:${classId}`,
    name: `Class ${classId}`,
    label: `Class ${classId}`,
    color: "#FF5A1C",
  };
}

export const MODEL_PATH = "/models/best.onnx";

export const DEFAULT_INFERENCE_OPTIONS = {
  confThreshold: 0.25,
  iouThreshold: 0.5,
  roadRoiFilter: true,
  roiTopPercent: 35,
  roiTopRatio: 0.35,
  agnosticNms: true,
} as const;

export const PAPER_EVALUATION = {
  architecture: "YOLOv8n (ONNX opset 12)",
  epochs: "25 Epochs",
  optimizer: "AdamW",
  inputSize: "640 × 640",
  dataset: "RDD2022 (China_Drone excluded)",
  trainImages: "20,596",
  valImages: "3,599",
  valInstances: "5,007",
  parameters: "3.13M Params (12.2 MB)",
  flops: "8.6 GFLOPs",
  runtime: "Client-Side ONNX (WASM)",
  testSummary: {
    mAP50: "48.25%",
    optimalF1: "50.8%",
    optimalConf: "0.25",
  },
  overall: {
    precision: "58.9%",
    recall: "50.8%",
    f1Score: "50.8%",
    mAP50: "48.3%",
    mAP5095: "26.3%",
  },
};
