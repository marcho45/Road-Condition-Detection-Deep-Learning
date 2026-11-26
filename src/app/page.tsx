"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Camera,
  CheckCircle2,
  Columns2,
  Cpu,
  Image as ImageIcon,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Upload,
  XCircle,
} from "lucide-react";
import { UploadZone } from "@/components/UploadZone";
import { CameraCapture } from "@/components/CameraCapture";
import { CompareView, type ViewMode } from "@/components/CompareView";
import { MetricsPanel } from "@/components/MetricsPanel";
import { formatBytes, type ValidatedImage } from "@/lib/fileValidator";
import {
  checkModelExists,
  runYoloInference,
  type InferenceResult,
} from "@/lib/yoloOnnx";

type InputTab = "upload" | "camera";

export default function Home() {
  const [inputTab, setInputTab] = useState<InputTab>("upload");
  const [viewMode, setViewMode] = useState<ViewMode>("finetuned");
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [iouThreshold, setIouThreshold] = useState(0.45);

  const [modelStatus, setModelStatus] = useState<{
    finetuned: boolean | null;
    baseline: boolean | null;
  }>({ finetuned: null, baseline: null });

  const [currentImage, setCurrentImage] = useState<ValidatedImage | null>(null);
  const [isRunning, setIsRunning] = useState(false);

  const [finetunedResult, setFinetunedResult] = useState<InferenceResult | null>(null);
  const [baselineResult, setBaselineResult] = useState<InferenceResult | null>(null);
  const [finetunedError, setFinetunedError] = useState<string | null>(null);
  const [baselineError, setBaselineError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([
      checkModelExists("finetuned"),
      checkModelExists("baseline"),
    ]).then(([ft, base]) => {
      if (active) setModelStatus({ finetuned: ft, baseline: base });
    });
    return () => {
      active = false;
    };
  }, []);

  // Revoke previous preview URL on image change / unmount
  useEffect(() => {
    return () => {
      if (currentImage?.previewUrl) {
        URL.revokeObjectURL(currentImage.previewUrl);
      }
    };
  }, [currentImage]);

  const executeDetection = useCallback(
    async (
      validated: ValidatedImage,
      mode: ViewMode,
      conf: number,
      iou: number
    ) => {
      setIsRunning(true);
      setFinetunedError(null);
      setBaselineError(null);

      try {
        if (mode === "finetuned" || mode === "compare") {
          try {
            const res = await runYoloInference(
              validated.image,
              "finetuned",
              conf,
              iou
            );
            setFinetunedResult(res);
          } catch (err) {
            setFinetunedResult(null);
            setFinetunedError(
              err instanceof Error
                ? err.message
                : "Gagal menjalankan model fine-tuned."
            );
          }
        }

        if (mode === "baseline" || mode === "compare") {
          try {
            const res = await runYoloInference(
              validated.image,
              "baseline",
              conf,
              iou
            );
            setBaselineResult(res);
          } catch (err) {
            setBaselineResult(null);
            setBaselineError(
              err instanceof Error
                ? err.message
                : "Gagal menjalankan model baseline."
            );
          }
        }
      } finally {
        setIsRunning(false);
      }
    },
    []
  );

  const handleImageReady = (validated: ValidatedImage) => {
    setCurrentImage(validated);
    setFinetunedResult(null);
    setBaselineResult(null);
    executeDetection(validated, viewMode, confThreshold, iouThreshold);
  };

  const handleViewModeChange = (nextMode: ViewMode) => {
    setViewMode(nextMode);
    if (currentImage) {
      executeDetection(currentImage, nextMode, confThreshold, iouThreshold);
    }
  };

  const handleRerun = () => {
    if (currentImage) {
      executeDetection(currentImage, viewMode, confThreshold, iouThreshold);
    }
  };

  const handleReset = () => {
    setCurrentImage(null);
    setFinetunedResult(null);
    setBaselineResult(null);
    setFinetunedError(null);
    setBaselineError(null);
  };

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
      {/* Header */}
      <header className="sticky top-0 z-20 border-b border-slate-200 dark:border-slate-800 bg-white/85 dark:bg-slate-950/85 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-600 text-white shadow-sm">
              <Cpu className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight sm:text-lg">
                Road Condition Detection
              </h1>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                YOLOv8n (RDD2022) • Client-Side ONNX Runtime Web
              </p>
            </div>
          </div>

          {/* Model file status pills */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-medium ${
                modelStatus.finetuned
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
                  : "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400"
              }`}
            >
              {modelStatus.finetuned ? (
                <CheckCircle2 className="h-3.5 w-3.5" />
              ) : (
                <XCircle className="h-3.5 w-3.5" />
              )}
              Fine-Tuned ONNX
            </span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-medium ${
                modelStatus.baseline
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
                  : "border-slate-300 dark:border-slate-700 bg-slate-100 dark:bg-slate-900 text-slate-600 dark:text-slate-400"
              }`}
            >
              {modelStatus.baseline ? (
                <CheckCircle2 className="h-3.5 w-3.5" />
              ) : (
                <XCircle className="h-3.5 w-3.5" />
              )}
              Baseline ONNX
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-6 px-4 py-6 sm:px-6">
        {/* Controls & Input Card */}
        <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 shadow-sm space-y-5">
          {/* Input method & view mode toggles */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="inline-flex rounded-xl bg-slate-100 dark:bg-slate-800 p-1">
              <button
                type="button"
                onClick={() => setInputTab("upload")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
                  inputTab === "upload"
                    ? "bg-white dark:bg-slate-950 text-slate-900 dark:text-white shadow-sm"
                    : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white"
                }`}
              >
                <Upload className="h-3.5 w-3.5" />
                Upload Foto
              </button>
              <button
                type="button"
                onClick={() => setInputTab("camera")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
                  inputTab === "camera"
                    ? "bg-white dark:bg-slate-950 text-slate-900 dark:text-white shadow-sm"
                    : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white"
                }`}
              >
                <Camera className="h-3.5 w-3.5" />
                Kamera Langsung
              </button>
            </div>

            <div className="inline-flex rounded-xl bg-slate-100 dark:bg-slate-800 p-1">
              {(
                [
                  { id: "finetuned", label: "Fine-Tuned" },
                  { id: "baseline", label: "Baseline" },
                  { id: "compare", label: "Compare 2 Model" },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleViewModeChange(item.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold transition-colors ${
                    viewMode === item.id
                      ? "bg-blue-600 text-white shadow-sm"
                      : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white"
                  }`}
                >
                  {item.id === "compare" && <Columns2 className="h-3.5 w-3.5" />}
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          {/* Upload or Camera */}
          {inputTab === "upload" ? (
            <UploadZone onImageReady={handleImageReady} disabled={isRunning} />
          ) : (
            <CameraCapture onImageReady={handleImageReady} disabled={isRunning} />
          )}

          {/* Threshold Sliders */}
          <div className="grid grid-cols-1 gap-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-4 sm:grid-cols-2 lg:grid-cols-3 lg:items-center">
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <span className="inline-flex items-center gap-1.5 font-medium text-slate-700 dark:text-slate-300">
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                  Confidence Threshold
                </span>
                <span className="font-mono font-bold text-blue-600 dark:text-blue-400">
                  {confThreshold.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.95}
                step={0.05}
                value={confThreshold}
                onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
                className="w-full accent-blue-600"
              />
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <span className="font-medium text-slate-700 dark:text-slate-300">
                  NMS IoU Threshold
                </span>
                <span className="font-mono font-bold text-blue-600 dark:text-blue-400">
                  {iouThreshold.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={iouThreshold}
                onChange={(e) => setIouThreshold(parseFloat(e.target.value))}
                className="w-full accent-blue-600"
              />
            </div>

            <div className="flex flex-wrap items-center justify-end gap-2">
              {currentImage && (
                <>
                  <button
                    type="button"
                    onClick={handleRerun}
                    disabled={isRunning}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-500 transition-colors disabled:opacity-50"
                  >
                    Deteksi Ulang
                  </button>
                  <button
                    type="button"
                    onClick={handleReset}
                    disabled={isRunning}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 dark:border-slate-700 px-3 py-2 text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    Reset
                  </button>
                </>
              )}
            </div>
          </div>

          {/* Validated image info bar */}
          {currentImage && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-emerald-500/10 border border-emerald-500/20 px-4 py-2.5 text-xs text-emerald-800 dark:text-emerald-300">
              <div className="flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 shrink-0" />
                <span className="font-medium">
                  File lolos validasi keamanan ({currentImage.detectedFormat})
                </span>
              </div>
              <div className="flex items-center gap-3 font-mono">
                <span className="inline-flex items-center gap-1">
                  <ImageIcon className="h-3.5 w-3.5" />
                  {currentImage.width}×{currentImage.height} px
                </span>
                <span>{formatBytes(currentImage.sizeBytes)}</span>
              </div>
            </div>
          )}
        </section>

        {/* Detection Canvas / Compare View */}
        {currentImage && (
          <CompareView
            image={currentImage.image}
            viewMode={viewMode}
            isRunning={isRunning}
            finetunedResult={finetunedResult}
            baselineResult={baselineResult}
            finetunedError={finetunedError}
            baselineError={baselineError}
          />
        )}

        {/* Metrics & Paper Evaluation */}
        <MetricsPanel
          finetunedResult={finetunedResult}
          baselineResult={baselineResult}
        />
      </main>
    </div>
  );
}
