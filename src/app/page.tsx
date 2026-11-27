"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Camera,
  CheckCircle2,
  Download,
  Loader2,
  Plus,
  ScanLine,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Upload,
} from "lucide-react";
import { UploadZone } from "@/components/UploadZone";
import { CameraCapture } from "@/components/CameraCapture";
import { DetectionCanvas } from "@/components/DetectionCanvas";
import { MetricsPanel } from "@/components/MetricsPanel";
import { validateImageFile, type ValidatedImage } from "@/lib/fileValidator";
import {
  DEFAULT_INFERENCE_OPTIONS,
  MODEL_PATH,
  PAPER_EVALUATION,
  RDD_CLASSES,
} from "@/lib/labels";
import {
  checkModelExists,
  runYoloInference,
  type InferenceResult,
} from "@/lib/yoloOnnx";

type ActiveTab = "upload" | "camera" | "metrics";

const TAB_ITEMS: ReadonlyArray<{
  id: ActiveTab;
  label: string;
  icon: typeof Upload;
}> = [
  { id: "upload", label: "Upload Photo", icon: Upload },
  { id: "camera", label: "Live Camera", icon: Camera },
  { id: "metrics", label: "Evaluation Metrics", icon: BarChart3 },
];

const CAPSULE_SLOTS = 8;

function CapsuleBars({
  filledCount,
  fillColor,
  emptyBorderColor,
}: {
  filledCount: number;
  fillColor: string;
  emptyBorderColor: string;
}) {
  const clamped = Math.max(0, Math.min(CAPSULE_SLOTS, filledCount));
  return (
    <div className="mt-4 flex items-end gap-1.5" aria-hidden="true">
      {Array.from({ length: CAPSULE_SLOTS }).map((_, i) => {
        const isFilled = i < clamped;
        const heightClass =
          i % 3 === 0 ? "h-8" : i % 2 === 0 ? "h-6" : "h-7";
        return (
          <span
            key={i}
            className={`w-2.5 rounded-full transition-[background-color,opacity] duration-200 ${heightClass}`}
            style={
              isFilled
                ? { backgroundColor: fillColor }
                : {
                    border: `1.5px dashed ${emptyBorderColor}`,
                    backgroundColor: "transparent",
                  }
            }
          />
        );
      })}
    </div>
  );
}

function BentoSwitch({
  id,
  label,
  hint,
  checked,
  onChange,
}: {
  id: string;
  label: string;
  hint: string;
  checked: boolean;
  onChange: (next: boolean) => void;
}) {
  const hintId = `${id}-hint`;
  return (
    <div className="flex items-center justify-between gap-2.5 rounded-2xl bg-white px-3 py-2.5">
      <div className="min-w-0">
        <label
          htmlFor={id}
          className="block cursor-pointer text-[11px] font-bold text-[#1F2612] leading-tight"
        >
          {label}
        </label>
        <span
          id={hintId}
          className="block text-[10px] text-[#5F6854] leading-tight mt-0.5"
        >
          {hint}
        </span>
      </div>
      <button
        id={id}
        type="button"
        role="switch"
        aria-checked={checked}
        aria-describedby={hintId}
        onClick={() => onChange(!checked)}
        className={`relative inline-flex h-6 w-11 shrink-0 cursor-pointer items-center rounded-full transition-colors duration-200 ${
          checked ? "bg-[#FF5A1C]" : "bg-[#C3CCC4]"
        }`}
      >
        <span
          aria-hidden="true"
          className={`inline-block h-4 w-4 rounded-full bg-white shadow-xs transition-transform duration-200 ${
            checked ? "translate-x-6" : "translate-x-1"
          }`}
        />
      </button>
    </div>
  );
}

export default function Home() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("upload");
  const [confThreshold, setConfThreshold] = useState<number>(
    DEFAULT_INFERENCE_OPTIONS.confThreshold
  );
  const [iouThreshold, setIouThreshold] = useState<number>(
    DEFAULT_INFERENCE_OPTIONS.iouThreshold
  );
  const [roadRoiFilter, setRoadRoiFilter] = useState<boolean>(
    DEFAULT_INFERENCE_OPTIONS.roadRoiFilter
  );
  const [agnosticNms, setAgnosticNms] = useState<boolean>(
    DEFAULT_INFERENCE_OPTIONS.agnosticNms
  );

  const [modelReady, setModelReady] = useState<boolean | null>(null);
  const [currentImage, setCurrentImage] = useState<ValidatedImage | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [result, setResult] = useState<InferenceResult | null>(null);
  const [inferenceError, setInferenceError] = useState<string | null>(null);

  const quickUploadInputRef = useRef<HTMLInputElement | null>(null);
  const downloadTriggerRef = useRef<(() => void) | null>(null);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const runIdRef = useRef(0);

  useEffect(() => {
    let active = true;
    checkModelExists().then((exists) => {
      if (active) setModelReady(exists);
    });
    return () => {
      active = false;
    };
  }, []);

  // Revoke previous object URL on image change or unmount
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
      conf: number,
      iou: number,
      roi: boolean,
      agnostic: boolean
    ) => {
      const runId = ++runIdRef.current;
      setIsRunning(true);
      setInferenceError(null);

      try {
        const inferenceResult = await runYoloInference(validated.image, {
          confThreshold: conf,
          iouThreshold: iou,
          roadRoiFilter: roi,
          agnosticNms: agnostic,
        });
        if (runId === runIdRef.current) {
          setResult(inferenceResult);
          setModelReady(true);
        }
      } catch (err) {
        if (runId === runIdRef.current) {
          setResult(null);
          setInferenceError(
            err instanceof Error
              ? err.message
              : "Failed to run YOLOv8n ONNX inference."
          );
        }
      } finally {
        if (runId === runIdRef.current) {
          setIsRunning(false);
        }
      }
    },
    []
  );

  // Automatically re-run inference when threshold sliders or post-processing switches change
  useEffect(() => {
    if (!currentImage) return;
    const timer = setTimeout(() => {
      executeDetection(
        currentImage,
        confThreshold,
        iouThreshold,
        roadRoiFilter,
        agnosticNms
      );
    }, 120);
    return () => clearTimeout(timer);
  }, [
    currentImage,
    confThreshold,
    iouThreshold,
    roadRoiFilter,
    agnosticNms,
    executeDetection,
  ]);

  const handleImageReady = (validated: ValidatedImage) => {
    setCurrentImage(validated);
    setResult(null);
    setInferenceError(null);
    if (activeTab === "metrics") {
      setActiveTab("upload");
    }
  };

  const handleQuickUploadChange = async (
    e: React.ChangeEvent<HTMLInputElement>
  ) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;

    const validated = await validateImageFile(file);
    if (!validated.ok) {
      setActiveTab("upload");
      setInferenceError(validated.error);
      return;
    }
    setActiveTab("upload");
    handleImageReady(validated.data);
  };

  const handleReset = () => {
    runIdRef.current += 1;
    setCurrentImage(null);
    setResult(null);
    setInferenceError(null);
    setIsRunning(false);
  };

  const handleTabKeyDown = (
    e: React.KeyboardEvent<HTMLButtonElement>,
    index: number
  ) => {
    let nextIndex = index;
    if (e.key === "ArrowRight") {
      nextIndex = (index + 1) % TAB_ITEMS.length;
    } else if (e.key === "ArrowLeft") {
      nextIndex = (index - 1 + TAB_ITEMS.length) % TAB_ITEMS.length;
    } else if (e.key === "Home") {
      nextIndex = 0;
    } else if (e.key === "End") {
      nextIndex = TAB_ITEMS.length - 1;
    } else {
      return;
    }

    e.preventDefault();
    setActiveTab(TAB_ITEMS[nextIndex].id);
    tabRefs.current[nextIndex]?.focus();
  };

  const detections = result?.detections ?? [];
  const avgConfidence =
    detections.length > 0
      ? (detections.reduce((acc, d) => acc + d.confidence, 0) /
          detections.length) *
        100
      : null;

  const damageBarCount =
    detections.length === 0
      ? 0
      : Math.min(CAPSULE_SLOTS, Math.max(2, detections.length));

  const accuracyBarCount = result
    ? Math.max(2, Math.min(CAPSULE_SLOTS, Math.round(8 - result.inferenceMs / 120)))
    : 5;

  return (
    <div className="min-h-screen bg-[#F3F6F4] text-[#1F2612]">
      {/* Hidden input for header "+ Upload Photo" CTA */}
      <input
        ref={quickUploadInputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        className="hidden"
        onChange={handleQuickUploadChange}
      />

      <div className="mx-auto flex max-w-[1440px] gap-6 px-4 py-5 sm:px-6 lg:px-8 lg:py-7">
        {/* Floating Left Icon Rail (Desktop) */}
        <aside
          aria-label="Sidebar"
          className="hidden lg:flex w-[68px] shrink-0 flex-col items-center justify-between rounded-[28px] bg-[#5B6E28] py-5 text-[#F3F6F4] sticky top-7 h-[calc(100vh-3.5rem)]"
        >
          {/* Brand Logo */}
          <div
            className="flex h-11 w-11 items-center justify-center rounded-2xl bg-white/15 text-white"
            title="Road Condition Detection"
          >
            <ScanLine className="h-5 w-5" aria-hidden="true" />
          </div>

          {/* Icon Navigation */}
          <nav aria-label="Primary" className="flex flex-col items-center gap-3">
            {TAB_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  title={item.label}
                  aria-label={item.label}
                  aria-current={isActive ? "page" : undefined}
                  className={`bento-btn flex h-11 w-11 items-center justify-center rounded-full ${
                    isActive
                      ? "bg-[#FF5A1C] text-white"
                      : "bg-white/10 text-[#F3F6F4]/85 hover:bg-white/20 hover:text-white"
                  }`}
                >
                  <Icon className="h-5 w-5" />
                </button>
              );
            })}
          </nav>

          {/* Model File Status Dot */}
          <div
            className="flex flex-col items-center gap-1.5"
            title={
              modelReady
                ? "yolov8n-finetuned.onnx: Ready"
                : "yolov8n-finetuned.onnx: Model Missing"
            }
          >
            <span
              className={`h-3 w-3 rounded-full ring-4 ${
                modelReady
                  ? "bg-emerald-400 ring-emerald-400/25"
                  : "bg-[#FF5A1C] ring-[#FF5A1C]/25"
              }`}
            />
            <span className="text-[10px] font-semibold tracking-wide text-[#F3F6F4]/80">
              ONNX
            </span>
          </div>
        </aside>

        {/* Main Workspace */}
        <div className="min-w-0 flex-1 space-y-6">
          {/* Editorial Header */}
          <header className="flex flex-wrap items-start justify-between gap-4">
            <h1 className="text-3xl font-bold leading-[1.15] tracking-tight text-[#1F2612] sm:text-4xl">
              <span className="inline-flex flex-wrap items-center gap-2.5">
                <span>Road Damage</span>
                <span className="inline-flex h-9 w-9 items-center justify-center rounded-full bg-[#E7ECE8] text-[#5B6E28] align-middle">
                  <ScanLine className="h-4 w-4" />
                </span>
                <span>Detection &amp;</span>
              </span>
              <br />
              <span className="mt-1 inline-flex flex-wrap items-center gap-2.5">
                <span className="inline-flex h-9 w-9 items-center justify-center rounded-full bg-[#FF5A1C] text-white align-middle">
                  <Activity className="h-4 w-4" />
                </span>
                <span>Surface Health</span>
              </span>
            </h1>

            <div className="flex flex-wrap items-center gap-2.5">
              {/* Single Model Status Badge */}
              <div className="inline-flex items-center gap-2 rounded-full bg-[#E7ECE8] px-4 py-2 text-xs font-semibold text-[#1F2612]">
                <span
                  className={`h-2.5 w-2.5 rounded-full ${
                    modelReady ? "bg-[#5B6E28]" : "bg-[#FF5A1C]"
                  }`}
                />
                <span>YOLOv8n ONNX</span>
                <span className="text-[#5F6854]">•</span>
                <span
                  className={
                    modelReady ? "text-[#5B6E28]" : "text-[#FF5A1C]"
                  }
                >
                  {modelReady === null
                    ? "Checking..."
                    : modelReady
                    ? "Ready"
                    : "Model Missing"}
                </span>
              </div>

              {/* Primary CTA */}
              <button
                type="button"
                onClick={() => quickUploadInputRef.current?.click()}
                className="bento-btn inline-flex items-center gap-1.5 rounded-full bg-[#FF5A1C] px-5 py-2.5 text-xs font-semibold text-white hover:opacity-95"
              >
                <Plus className="h-4 w-4" />
                Upload Photo
              </button>
            </div>
          </header>

          {/* Accessible Single-Row Horizontal Pill Tabs */}
          <div
            role="tablist"
            aria-label="Dashboard Sections"
            className="flex flex-nowrap items-center gap-2.5 overflow-x-auto pb-1"
          >
            {TAB_ITEMS.map((tab, index) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  ref={(el) => {
                    tabRefs.current[index] = el;
                  }}
                  id={`tab-${tab.id}`}
                  role="tab"
                  aria-selected={isActive}
                  tabIndex={isActive ? 0 : -1}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  onKeyDown={(e) => handleTabKeyDown(e, index)}
                  className="bento-btn flex-none inline-flex items-center gap-2 rounded-full px-5 py-2.5 text-xs font-semibold bg-white text-[#1F2612] hover:bg-[#E7ECE8] aria-selected:bg-[#5B6E28] aria-selected:text-white aria-selected:hover:bg-[#5B6E28]"
                >
                  <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                  {tab.label}
                </button>
              );
            })}
          </div>

          {/* Asymmetric 2-Column Bento Grid (~70% / ~30%) */}
          <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,7fr)_minmax(0,3fr)] items-start">
            {/* LEFT COLUMN (~70%) */}
            <main className="space-y-5 min-w-0">
              {/* Top Row: 3 Bento KPI Cards */}
              <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                {/* 1. Neutral Card: Detected Damages */}
                <div className="flex flex-col justify-between rounded-3xl bg-[#E7ECE8] p-5">
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-xs font-semibold text-[#5F6854]">
                      Detected Damages
                    </span>
                    <span className="rounded-full bg-[#FF5A1C] px-2.5 py-0.5 text-[11px] font-semibold text-white">
                      {avgConfidence !== null
                        ? `${avgConfidence.toFixed(0)}% avg`
                        : "Idle"}
                    </span>
                  </div>

                  <div className="mt-3 flex items-baseline gap-2">
                    <span className="text-4xl font-bold tracking-tight text-[#1F2612]">
                      {detections.length}
                    </span>
                    <span className="text-xs font-medium text-[#5F6854]">
                      {detections.length === 1 ? "issue" : "issues"}
                    </span>
                  </div>

                  <CapsuleBars
                    filledCount={damageBarCount}
                    fillColor="#5B6E28"
                    emptyBorderColor="#C3CCC4"
                  />
                </div>

                {/* 2. Highlight Card: Inference & Accuracy */}
                <div className="flex flex-col justify-between rounded-3xl bg-[#7E8E36] p-5 text-[#F3F6F4]">
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-xs font-semibold text-[#F3F6F4]/90">
                      Inference &amp; Accuracy
                    </span>
                    <span className="rounded-full bg-white/15 px-2.5 py-0.5 text-[11px] font-semibold text-[#F3F6F4]">
                      {result ? "Live" : "mAP@50"}
                    </span>
                  </div>

                  <div className="mt-3 flex items-baseline gap-1.5">
                    <span className="text-4xl font-bold tracking-tight">
                      {result
                        ? `${result.inferenceMs.toFixed(0)}`
                        : PAPER_EVALUATION.overall.mAP50}
                    </span>
                    {result && (
                      <span className="text-sm font-medium text-[#F3F6F4]/85">
                        ms
                      </span>
                    )}
                  </div>

                  <CapsuleBars
                    filledCount={accuracyBarCount}
                    fillColor="#F3F6F4"
                    emptyBorderColor="rgba(243, 246, 244, 0.45)"
                  />
                </div>

                {/* 3. Bold Card: Client-Side AI · Zero Upload */}
                <div className="flex flex-col justify-between rounded-3xl bg-[#5B6E28] p-5 text-[#F3F6F4]">
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-white/15 text-white">
                        <ShieldCheck className="h-4 w-4" />
                      </span>
                      <span className="inline-flex items-center gap-1 rounded-full bg-white/15 px-2.5 py-0.5 text-[11px] font-semibold">
                        <Sparkles className="h-3 w-3" />
                        WASM Local
                      </span>
                    </div>
                    <h2 className="mt-3 text-base font-bold leading-snug">
                      Client-Side AI · Zero Upload
                    </h2>
                    <p className="mt-1 text-xs leading-relaxed text-[#F3F6F4]/80">
                      All inference runs privately inside your browser memory.
                    </p>
                  </div>

                  <div className="mt-4">
                    {currentImage && result ? (
                      <button
                        type="button"
                        onClick={() => downloadTriggerRef.current?.()}
                        className="bento-btn inline-flex w-full items-center justify-center gap-1.5 rounded-full bg-[#FF5A1C] px-4 py-2.5 text-xs font-semibold text-white hover:opacity-95"
                      >
                        <Download className="h-3.5 w-3.5" />
                        Download PNG
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setActiveTab("camera")}
                        className="bento-btn inline-flex w-full items-center justify-center gap-1.5 rounded-full bg-white px-4 py-2.5 text-xs font-semibold text-[#1F2612] hover:bg-[#F3F6F4]"
                      >
                        <Camera className="h-3.5 w-3.5 text-[#5B6E28]" />
                        Open Camera
                      </button>
                    )}
                  </div>
                </div>
              </div>

              {/* Main Bottom Tab Panel */}
              <section
                id={`panel-${activeTab}`}
                role="tabpanel"
                aria-labelledby={`tab-${activeTab}`}
                key={activeTab}
                className="bento-fade-in"
              >
                {activeTab === "metrics" ? (
                  <MetricsPanel result={result} />
                ) : (
                  <div className="space-y-4">
                    {/* Model missing guidance banner */}
                    {modelReady === false && (
                      <div className="rounded-3xl bg-[#E7ECE8] p-5 space-y-3">
                        <div className="flex items-start gap-3">
                          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-[#FF5A1C]/15 text-[#FF5A1C]">
                            <AlertTriangle className="h-4 w-4" />
                          </div>
                          <div className="min-w-0 flex-1">
                            <h3 className="text-sm font-bold text-[#1F2612]">
                              Fine-Tuned ONNX Model Not Found
                            </h3>
                            <p className="mt-1 text-xs leading-relaxed text-[#5F6854]">
                              Place your exported fine-tuned YOLOv8n model at{" "}
                              <code className="rounded bg-white px-1.5 py-0.5 font-mono font-semibold text-[#1F2612]">
                                public{MODEL_PATH}
                              </code>{" "}
                              to enable live road damage detection.
                            </p>
                            <div className="mt-3 overflow-x-auto rounded-2xl bg-[#1F2612] p-3.5 font-mono text-[11px] leading-relaxed text-[#F3F6F4]">
                              <p className="text-[#C3CCC4]">
                                # Run in Google Colab to export best.pt to ONNX:
                              </p>
                              <p>from ultralytics import YOLO</p>
                              <p>
                                YOLO(&quot;best.pt&quot;).export(format=&quot;onnx&quot;,
                                imgsz=640, simplify=True)
                              </p>
                            </div>
                          </div>
                        </div>
                      </div>
                    )}

                    {/* Workspace State: Loading / Error / Canvas / Upload or Camera */}
                    {currentImage ? (
                      isRunning ? (
                        <div className="flex min-h-[340px] flex-col items-center justify-center rounded-3xl bg-[#E7ECE8] p-8 text-center">
                          <div className="flex h-14 w-14 items-center justify-center rounded-full bg-white text-[#5B6E28]">
                            <Loader2 className="h-7 w-7 animate-spin" />
                          </div>
                          <p className="mt-4 text-base font-bold text-[#1F2612]">
                            Running YOLOv8n ONNX inference...
                          </p>
                          <p className="mt-1 text-xs text-[#5F6854]">
                            First run caches the ONNX model in browser memory for
                            instant subsequent detections.
                          </p>
                        </div>
                      ) : inferenceError ? (
                        <div className="rounded-3xl bg-[#E7ECE8] p-6 space-y-4">
                          <div className="flex items-start gap-3">
                            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-[#FF5A1C]/15 text-[#FF5A1C]">
                              <AlertTriangle className="h-5 w-5" />
                            </div>
                            <div>
                              <h3 className="text-sm font-bold text-[#1F2612]">
                                Inference Unavailable
                              </h3>
                              <p className="mt-1 text-xs leading-relaxed text-[#5F6854]">
                                {inferenceError}
                              </p>
                            </div>
                          </div>
                          <button
                            type="button"
                            onClick={handleReset}
                            className="bento-btn inline-flex items-center gap-1.5 rounded-full bg-[#5B6E28] px-4 py-2 text-xs font-semibold text-white hover:opacity-95"
                          >
                            Try Another Photo
                          </button>
                        </div>
                      ) : (
                        <DetectionCanvas
                          image={currentImage.image}
                          detections={detections}
                          inferenceMs={result?.inferenceMs}
                          roadRoiFilter={roadRoiFilter}
                          filteredByRoi={result?.filteredByRoi}
                          imageMeta={{
                            width: currentImage.width,
                            height: currentImage.height,
                            sizeBytes: currentImage.sizeBytes,
                            detectedFormat: currentImage.detectedFormat,
                          }}
                          onReset={handleReset}
                          downloadTriggerRef={downloadTriggerRef}
                        />
                      )
                    ) : activeTab === "camera" ? (
                      <CameraCapture
                        onImageReady={handleImageReady}
                        disabled={isRunning}
                      />
                    ) : (
                      <UploadZone
                        onImageReady={handleImageReady}
                        disabled={isRunning}
                      />
                    )}
                  </div>
                )}
              </section>
            </main>

            {/* RIGHT COLUMN (~30%) */}
            <aside aria-label="Detection Controls & Damage Classes" className="space-y-4 min-w-0">
              {/* Top 2 Control Cards: Sliders + Post-Processing Switches */}
              <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 xl:grid-cols-2">
                {/* Confidence Slider Card */}
                <div className="flex flex-col justify-between rounded-3xl bg-[#E7ECE8] p-4">
                  <div className="flex items-center justify-between gap-1">
                    <label
                      htmlFor="conf-slider"
                      className="text-xs font-semibold text-[#5F6854]"
                    >
                      Confidence
                    </label>
                    <span className="flex h-7 w-7 items-center justify-center rounded-full bg-white text-[#5B6E28]">
                      <SlidersHorizontal className="h-3.5 w-3.5" />
                    </span>
                  </div>
                  <output
                    htmlFor="conf-slider"
                    className="mt-2.5 block font-mono text-2xl font-bold text-[#1F2612]"
                  >
                    {confThreshold.toFixed(2)}
                  </output>
                  <input
                    id="conf-slider"
                    type="range"
                    min={0.05}
                    max={0.95}
                    step={0.05}
                    value={confThreshold}
                    onChange={(e) =>
                      setConfThreshold(parseFloat(e.target.value))
                    }
                    className="bento-slider mt-3 w-full"
                  />
                </div>

                {/* NMS IoU Slider Card */}
                <div className="flex flex-col justify-between rounded-3xl bg-[#E7ECE8] p-4">
                  <div className="flex items-center justify-between gap-1">
                    <label
                      htmlFor="iou-slider"
                      className="text-xs font-semibold text-[#5F6854]"
                    >
                      NMS IoU
                    </label>
                    <span className="flex h-7 w-7 items-center justify-center rounded-full bg-white text-[#FF5A1C]">
                      <CheckCircle2 className="h-3.5 w-3.5" />
                    </span>
                  </div>
                  <output
                    htmlFor="iou-slider"
                    className="mt-2.5 block font-mono text-2xl font-bold text-[#1F2612]"
                  >
                    {iouThreshold.toFixed(2)}
                  </output>
                  <input
                    id="iou-slider"
                    type="range"
                    min={0.1}
                    max={0.9}
                    step={0.05}
                    value={iouThreshold}
                    onChange={(e) =>
                      setIouThreshold(parseFloat(e.target.value))
                    }
                    className="bento-slider mt-3 w-full"
                  />
                </div>
              </div>

              {/* Post-Processing Switches Card */}
              <div className="rounded-3xl bg-[#E7ECE8] p-3.5 space-y-2.5">
                <BentoSwitch
                  id="roi-filter-switch"
                  label="Road ROI Filter (Top 35%)"
                  hint="Ignore sky, trees & buildings"
                  checked={roadRoiFilter}
                  onChange={setRoadRoiFilter}
                />
                <BentoSwitch
                  id="agnostic-nms-switch"
                  label="Agnostic NMS"
                  hint="Suppress cross-class overlap"
                  checked={agnosticNms}
                  onChange={setAgnosticNms}
                />
              </div>

              {/* 4 Vertical Damage Class Cards */}
              <div className="space-y-3">
                {RDD_CLASSES.map((cls) => {
                  const count = detections.filter(
                    (d) => d.code === cls.code
                  ).length;
                  return (
                    <div
                      key={cls.code}
                      className="rounded-3xl bg-[#E7ECE8] p-4 transition-colors duration-200 hover:bg-[#DFE6E1]"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2.5 min-w-0">
                          <span
                            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-white"
                            aria-hidden="true"
                          >
                            <span
                              className="h-3 w-3 rounded-full"
                              style={{ backgroundColor: cls.color }}
                            />
                          </span>
                          <div className="min-w-0">
                            <p className="font-mono text-[11px] font-bold text-[#5F6854]">
                              {cls.code}
                            </p>
                            <h3 className="text-sm font-bold text-[#1F2612] truncate">
                              {cls.name}
                            </h3>
                          </div>
                        </div>

                        <span
                          className={`shrink-0 rounded-full px-3 py-1 font-mono text-xs font-bold transition-colors duration-200 ${
                            count > 0
                              ? "bg-[#FF5A1C] text-white"
                              : "bg-white text-[#1F2612]"
                          }`}
                        >
                          {count}
                        </span>
                      </div>

                      <p className="mt-2.5 text-xs leading-relaxed text-[#5F6854]">
                        {cls.description}
                      </p>
                    </div>
                  );
                })}
              </div>
            </aside>
          </div>
        </div>
      </div>
    </div>
  );
}
