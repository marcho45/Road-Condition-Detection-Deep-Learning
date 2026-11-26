"use client";

import { AlertTriangle, Loader2 } from "lucide-react";
import { DetectionCanvas } from "./DetectionCanvas";
import type { InferenceResult } from "@/lib/yoloOnnx";

export type ViewMode = "finetuned" | "baseline" | "compare";

interface CompareViewProps {
  image: HTMLImageElement;
  viewMode: ViewMode;
  isRunning: boolean;
  finetunedResult: InferenceResult | null;
  baselineResult: InferenceResult | null;
  finetunedError: string | null;
  baselineError: string | null;
}

function ErrorBox({ title, message }: { title: string; message: string }) {
  return (
    <div className="flex flex-col justify-center rounded-2xl border border-amber-500/30 bg-amber-500/10 p-6 text-amber-800 dark:text-amber-300">
      <div className="flex items-center gap-2 font-semibold text-sm">
        <AlertTriangle className="h-4 w-4 shrink-0" />
        <span>{title}</span>
      </div>
      <p className="mt-2 text-xs leading-relaxed opacity-90">{message}</p>
      <div className="mt-4 rounded-xl bg-slate-950 p-3 font-mono text-[11px] text-slate-200 overflow-x-auto">
        <p className="text-slate-400"># Jalankan di Google Colab untuk export ONNX:</p>
        <p>from ultralytics import YOLO</p>
        <p>YOLO(&quot;best.pt&quot;).export(format=&quot;onnx&quot;, imgsz=640, simplify=True)</p>
      </div>
    </div>
  );
}

export function CompareView({
  image,
  viewMode,
  isRunning,
  finetunedResult,
  baselineResult,
  finetunedError,
  baselineError,
}: CompareViewProps) {
  if (isRunning) {
    return (
      <div className="flex min-h-[320px] flex-col items-center justify-center rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-8 text-center">
        <Loader2 className="h-8 w-8 animate-spin text-blue-600 dark:text-blue-400" />
        <p className="mt-3 text-sm font-semibold text-slate-900 dark:text-slate-100">
          Menjalankan inferensi YOLOv8n (ONNX) di browser...
        </p>
        <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
          Pemrosesan pertama memerlukan waktu sebentar untuk memuat file model ke memori.
        </p>
      </div>
    );
  }

  if (viewMode === "compare") {
    return (
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {baselineError ? (
          <ErrorBox title="Model Baseline Belum Siap" message={baselineError} />
        ) : (
          <DetectionCanvas
            image={image}
            detections={baselineResult?.detections ?? []}
            title="Model Sebelum Fine-Tuning (Baseline)"
            subtitle="yolov8n-baseline.onnx"
            inferenceMs={baselineResult?.inferenceMs}
            filenamePrefix="baseline-detection"
          />
        )}

        {finetunedError ? (
          <ErrorBox title="Model Fine-Tuned Belum Siap" message={finetunedError} />
        ) : (
          <DetectionCanvas
            image={image}
            detections={finetunedResult?.detections ?? []}
            title="Model Sesudah Fine-Tuning (RDD2022)"
            subtitle="yolov8n-finetuned.onnx • D00, D10, D20, D40"
            inferenceMs={finetunedResult?.inferenceMs}
            filenamePrefix="finetuned-detection"
          />
        )}
      </div>
    );
  }

  if (viewMode === "baseline") {
    return baselineError ? (
      <ErrorBox title="Model Baseline Belum Siap" message={baselineError} />
    ) : (
      <DetectionCanvas
        image={image}
        detections={baselineResult?.detections ?? []}
        title="Model Sebelum Fine-Tuning (Baseline)"
        subtitle="yolov8n-baseline.onnx"
        inferenceMs={baselineResult?.inferenceMs}
        filenamePrefix="baseline-detection"
      />
    );
  }

  return finetunedError ? (
    <ErrorBox title="Model Fine-Tuned Belum Siap" message={finetunedError} />
  ) : (
    <DetectionCanvas
      image={image}
      detections={finetunedResult?.detections ?? []}
      title="Model Sesudah Fine-Tuning (RDD2022)"
      subtitle="yolov8n-finetuned.onnx • D00, D10, D20, D40"
      inferenceMs={finetunedResult?.inferenceMs}
      filenamePrefix="finetuned-detection"
    />
  );
}
