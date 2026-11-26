export interface DamageClassInfo {
  id: number;
  code: string;
  name: string;
  nameId: string;
  description: string;
  color: string;
  bgClass: string;
  textClass: string;
  borderClass: string;
}

export const RDD_CLASSES: DamageClassInfo[] = [
  {
    id: 0,
    code: "D00",
    name: "Longitudinal Crack",
    nameId: "Retak Memanjang",
    description: "Retakan searah jalur kendaraan pada permukaan aspal.",
    color: "#ef4444",
    bgClass: "bg-red-500/10",
    textClass: "text-red-500",
    borderClass: "border-red-500/30",
  },
  {
    id: 1,
    code: "D10",
    name: "Transverse Crack",
    nameId: "Retak Melintang",
    description: "Retakan tegak lurus terhadap arah jalur kendaraan.",
    color: "#f59e0b",
    bgClass: "bg-amber-500/10",
    textClass: "text-amber-500",
    borderClass: "border-amber-500/30",
  },
  {
    id: 2,
    code: "D20",
    name: "Alligator Crack",
    nameId: "Retak Buaya",
    description: "Retakan saling berhubungan membentuk pola seperti kulit buaya.",
    color: "#a855f7",
    bgClass: "bg-purple-500/10",
    textClass: "text-purple-500",
    borderClass: "border-purple-500/30",
  },
  {
    id: 3,
    code: "D40",
    name: "Pothole",
    nameId: "Lubang Jalan",
    description: "Kerusakan berlubang pada permukaan jalan yang membahayakan.",
    color: "#06b6d4",
    bgClass: "bg-cyan-500/10",
    textClass: "text-cyan-500",
    borderClass: "border-cyan-500/30",
  },
];

export const COCO_CLASSES: string[] = [
  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
  "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
  "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
  "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
  "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
  "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
  "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
  "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
  "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
  "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
  "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
  "toothbrush",
];

export function getClassMeta(classId: number, numClasses: number): {
  code: string;
  label: string;
  color: string;
} {
  if (numClasses === RDD_CLASSES.length && RDD_CLASSES[classId]) {
    const cls = RDD_CLASSES[classId];
    return {
      code: cls.code,
      label: `${cls.code} · ${cls.name}`,
      color: cls.color,
    };
  }

  if (numClasses === COCO_CLASSES.length && COCO_CLASSES[classId]) {
    return {
      code: `COCO:${classId}`,
      label: COCO_CLASSES[classId],
      color: "#64748b",
    };
  }

  return {
    code: `CLS:${classId}`,
    label: `Class ${classId}`,
    color: "#3b82f6",
  };
}

export const MODEL_PATHS = {
  finetuned: "/models/yolov8n-finetuned.onnx",
  baseline: "/models/yolov8n-baseline.onnx",
} as const;

export type ModelVariant = keyof typeof MODEL_PATHS;

export const PAPER_EVALUATION = {
  architecture: "YOLOv8n (Nano)",
  dataset: "RDD2022 (4 Target Classes)",
  inputSize: "640 × 640",
  mAP50: "60.26%",
  mAP5095: "32.48%",
  runtime: "Client-Side ONNX (WebAssembly)",
};
