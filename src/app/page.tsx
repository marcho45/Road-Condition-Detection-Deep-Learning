"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Camera,
  Download,
  HelpCircle,
  RotateCcw,
  ScanLine,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import { UploadZone } from "@/components/UploadZone";
import { CameraCapture } from "@/components/CameraCapture";
import { DetectionCanvas } from "@/components/DetectionCanvas";
import { ScanningPreview } from "@/components/ScanningPreview";
import { MetricsPanel } from "@/components/MetricsPanel";
import { GuidedTour } from "@/components/GuidedTour";
import type { ValidatedImage } from "@/lib/fileValidator";
import {
  DEFAULT_INFERENCE_OPTIONS,
  MODEL_PATH,
  PAPER_EVALUATION,
  RDD_CLASSES,
} from "@/lib/labels";
import {
  checkModelExists,
  postProcessYolo,
  runYoloRawInference,
  type InferenceResult,
  type ModelProgress,
  type RawInferenceOutput,
} from "@/lib/yoloOnnx";

type ActiveTab = "upload" | "camera" | "metrics";

const TAB_ITEMS: ReadonlyArray<{
  id: ActiveTab;
  label: string;
  icon: typeof Upload;
}> = [
  { id: "upload", label: "Upload Photo", icon: Upload },
  { id: "camera", label: "Live Camera", icon: Camera },
  { id: "metrics", label: "Evaluation", icon: BarChart3 },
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
  containerId,
  label,
  hint,
  checked,
  onChange,
  children,
}: {
  id: string;
  containerId?: string;
  label: string;
  hint: string;
  checked: boolean;
  onChange: (next: boolean) => void;
  children?: React.ReactNode;
}) {
  const labelId = `${id}-label`;
  const hintId = `${id}-hint`;
  return (
    <div id={containerId} className="rounded-2xl bg-white px-3.5 py-2.5">
      <div className="flex items-center justify-between gap-2.5">
        <div className="min-w-0">
          <label
            id={labelId}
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
          aria-labelledby={labelId}
          aria-describedby={hintId}
          onClick={() => onChange(!checked)}
          className="inline-flex min-h-[44px] min-w-[48px] shrink-0 cursor-pointer items-center justify-end rounded-xl"
        >
          <span
            aria-hidden="true"
            className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors duration-200 ${
              checked ? "bg-[#FF5A1C]" : "bg-[#C3CCC4]"
            }`}
          >
            <span
              className={`inline-block h-4 w-4 rounded-full bg-white shadow-xs transition-transform duration-200 ${
                checked ? "translate-x-6" : "translate-x-1"
              }`}
            />
          </span>
        </button>
      </div>
      {children}
    </div>
  );
}

interface DetectionSettingsControlsProps {
  idPrefix: string;
  confThreshold: number;
  setConfThreshold: (val: number) => void;
  iouThreshold: number;
  setIouThreshold: (val: number) => void;
  roadRoiFilter: boolean;
  setRoadRoiFilter: (val: boolean) => void;
  roiTopPercent: number;
  setRoiTopPercent: (val: number) => void;
  agnosticNms: boolean;
  setAgnosticNms: (val: boolean) => void;
}

function DetectionSettingsControls({
  idPrefix,
  confThreshold,
  setConfThreshold,
  iouThreshold,
  setIouThreshold,
  roadRoiFilter,
  setRoadRoiFilter,
  roiTopPercent,
  setRoiTopPercent,
  agnosticNms,
  setAgnosticNms,
}: DetectionSettingsControlsProps) {
  const confId = `${idPrefix}conf-slider`;
  const confDescId = `${idPrefix}conf-slider-desc`;
  const iouId = `${idPrefix}iou-slider`;
  const iouDescId = `${idPrefix}iou-slider-desc`;
  const roiSliderId = `${idPrefix}roi-percent-slider`;

  return (
    <div className="space-y-3.5">
      <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 xl:grid-cols-1 2xl:grid-cols-2">
        {/* Confidence Slider Card */}
        <div
          id={`${idPrefix}tour-conf`}
          className="flex flex-col justify-between rounded-3xl bg-[#E7ECE8] p-4"
        >
          <div>
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor={confId}
                className="text-xs font-bold text-[#1F2612]"
              >
                Confidence
              </label>
              <span className="rounded-full bg-white px-2 py-0.5 font-mono text-[10px] font-semibold text-[#5F6854]">
                Rec: 0.25
              </span>
            </div>
            <p
              id={confDescId}
              className="mt-1 text-[11px] leading-snug text-[#5F6854]"
            >
              Minimum AI certainty needed to draw a box.
            </p>
          </div>

          <div className="mt-3 flex items-baseline gap-1.5">
            <output
              htmlFor={confId}
              className="font-mono text-2xl font-bold text-[#1F2612]"
            >
              {confThreshold.toFixed(2)}
            </output>
            <span className="text-[11px] font-medium text-[#5F6854]">
              ({Math.round(confThreshold * 100)}% min)
            </span>
          </div>

          <input
            id={confId}
            type="range"
            aria-describedby={confDescId}
            min={0.05}
            max={0.95}
            step={0.05}
            value={confThreshold}
            onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
            className="bento-slider mt-1 w-full"
          />
          <div className="flex items-center justify-between text-[10px] font-medium text-[#5F6854]">
            <span>More sensitive</span>
            <span>Stricter</span>
          </div>
        </div>

        {/* Overlap Filter (NMS IoU) Slider Card */}
        <div
          id={`${idPrefix}tour-iou`}
          className="flex flex-col justify-between rounded-3xl bg-[#E7ECE8] p-4"
        >
          <div>
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor={iouId}
                className="text-xs font-bold text-[#1F2612]"
              >
                Overlap Filter (IoU)
              </label>
              <span className="rounded-full bg-white px-2 py-0.5 font-mono text-[10px] font-semibold text-[#5F6854]">
                Rec: 0.50
              </span>
            </div>
            <p
              id={iouDescId}
              className="mt-1 text-[11px] leading-snug text-[#5F6854]"
            >
              Merges duplicate boxes stacked on the same spot.
            </p>
          </div>

          <div className="mt-3 flex items-baseline gap-1.5">
            <output
              htmlFor={iouId}
              className="font-mono text-2xl font-bold text-[#1F2612]"
            >
              {iouThreshold.toFixed(2)}
            </output>
            <span className="text-[11px] font-medium text-[#5F6854]">
              {iouThreshold <= 0.55 ? "(Clean boxes)" : "(High overlap)"}
            </span>
          </div>

          <input
            id={iouId}
            type="range"
            aria-describedby={iouDescId}
            min={0.1}
            max={0.9}
            step={0.05}
            value={iouThreshold}
            onChange={(e) => setIouThreshold(parseFloat(e.target.value))}
            className="bento-slider mt-1 w-full"
          />
          <div className="flex items-center justify-between text-[10px] font-medium text-[#5F6854]">
            <span>Fewer duplicates</span>
            <span>Allow overlap</span>
          </div>
        </div>
      </div>

      {/* Post-Processing Switches Card (with 0–60% ROI Horizon Slider when ON) */}
      <div className="rounded-3xl bg-[#E7ECE8] p-3.5 space-y-2.5">
        <BentoSwitch
          id={`${idPrefix}agnostic-nms-switch`}
          containerId={`${idPrefix}tour-agnostic`}
          label="One Label per Spot (Agnostic NMS)"
          hint="Prevents one damage area from getting two different class labels."
          checked={agnosticNms}
          onChange={setAgnosticNms}
        />

        <BentoSwitch
          id={`${idPrefix}roi-filter-switch`}
          containerId={`${idPrefix}tour-roi`}
          label={`Ignore Top ${roiTopPercent}% (Sky & Horizon)`}
          hint="Skips upper background area, or drag the horizon line directly on the photo."
          checked={roadRoiFilter}
          onChange={setRoadRoiFilter}
        >
          {roadRoiFilter && (
            <div className="bento-fade-in mt-2.5 border-t border-[#E7ECE8] pt-2.5">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor={roiSliderId}
                  className="text-[11px] font-semibold text-[#1F2612]"
                >
                  Horizon Cutoff (0% – 60%)
                </label>
                <output
                  htmlFor={roiSliderId}
                  className="rounded-full bg-[#F3F6F4] px-2.5 py-0.5 font-mono text-[11px] font-bold text-[#1F2612]"
                >
                  {roiTopPercent}%
                </output>
              </div>
              <input
                id={roiSliderId}
                type="range"
                min={0}
                max={60}
                step={1}
                value={roiTopPercent}
                onChange={(e) =>
                  setRoiTopPercent(parseInt(e.target.value, 10))
                }
                className="bento-slider mt-0.5 w-full"
              />
              <div className="flex items-center justify-between text-[10px] font-medium text-[#5F6854]">
                <span>0% (Full photo)</span>
                <span>Default 35%</span>
                <span>60% (Lower road)</span>
              </div>
            </div>
          )}
        </BentoSwitch>
      </div>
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
  const [roiTopPercent, setRoiTopPercent] = useState<number>(
    DEFAULT_INFERENCE_OPTIONS.roiTopPercent
  );
  const [agnosticNms, setAgnosticNms] = useState<boolean>(
    DEFAULT_INFERENCE_OPTIONS.agnosticNms
  );

  const [isMobileSettingsOpen, setIsMobileSettingsOpen] = useState(false);
  const [isTourOpen, setIsTourOpen] = useState(false);
  const [modelReady, setModelReady] = useState<boolean | null>(null);
  const [modelProgress, setModelProgress] = useState<ModelProgress | null>(null);
  const [currentImage, setCurrentImage] = useState<ValidatedImage | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [rawOutput, setRawOutput] = useState<RawInferenceOutput | null>(null);
  const [liveCameraResult, setLiveCameraResult] =
    useState<InferenceResult | null>(null);
  const [inferenceError, setInferenceError] = useState<string | null>(null);

  const downloadTriggerRef = useRef<(() => void) | null>(null);
  const panelRef = useRef<HTMLElement | null>(null);
  const mobileSheetTriggerRef = useRef<HTMLButtonElement | null>(null);
  const mobileSheetCloseRef = useRef<HTMLButtonElement | null>(null);
  const tourTriggerRef = useRef<HTMLButtonElement | null>(null);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const runIdRef = useRef(0);

  const roiTopRatio = roiTopPercent / 100;

  // Instant (< 0.1 ms) live post-processing from cached raw ONNX anchors — zero WASM re-run!
  const result = useMemo<InferenceResult | null>(() => {
    if (!rawOutput) return null;
    return postProcessYolo(rawOutput, {
      confThreshold,
      iouThreshold,
      roadRoiFilter,
      roiTopRatio,
      agnosticNms,
    });
  }, [
    rawOutput,
    confThreshold,
    iouThreshold,
    roadRoiFilter,
    roiTopRatio,
    agnosticNms,
  ]);

  const selectTab = useCallback((nextTab: ActiveTab, scrollToPanel = true) => {
    setActiveTab(nextTab);
    if (!scrollToPanel || typeof window === "undefined") return;

    requestAnimationFrame(() => {
      const el = panelRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      if (
        window.innerWidth < 1024 ||
        rect.top > window.innerHeight * 0.45 ||
        rect.top < 0
      ) {
        const reduceMotion = window.matchMedia(
          "(prefers-reduced-motion: reduce)"
        ).matches;
        el.scrollIntoView({
          behavior: reduceMotion ? "auto" : "smooth",
          block: "start",
        });
      }
    });
  }, []);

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

  // Escape key & focus management for Mobile Detection Settings Bottom Sheet
  useEffect(() => {
    if (!isMobileSettingsOpen || isTourOpen) return;

    mobileSheetCloseRef.current?.focus();

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setIsMobileSettingsOpen(false);
        mobileSheetTriggerRef.current?.focus();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isMobileSettingsOpen, isTourOpen]);

  const handleEnsureWorkspaceVisible = useCallback(() => {
    setActiveTab((prev) => (prev === "metrics" ? "upload" : prev));
  }, []);

  const handleCloseTour = useCallback(() => {
    setIsTourOpen(false);
    requestAnimationFrame(() => {
      tourTriggerRef.current?.focus();
    });
  }, []);

  const handleImageReady = (validated: ValidatedImage) => {
    const runId = ++runIdRef.current;
    setLiveCameraResult(null);
    setRawOutput(null);
    setCurrentImage(validated);
    setInferenceError(null);
    setIsRunning(true);
    setActiveTab("upload");

    runYoloRawInference(validated.image, (prog) => {
      if (runId === runIdRef.current) {
        setModelProgress(prog);
      }
    })
      .then((raw) => {
        if (runId === runIdRef.current) {
          setRawOutput(raw);
          setModelReady(true);
        }
      })
      .catch((err) => {
        if (runId === runIdRef.current) {
          setRawOutput(null);
          setInferenceError(
            err instanceof Error
              ? err.message
              : "Failed to run YOLOv8n ONNX inference."
          );
        }
      })
      .finally(() => {
        if (runId === runIdRef.current) {
          setIsRunning(false);
          setModelProgress(null);
        }
      });
  };

  const handleReset = () => {
    runIdRef.current += 1;
    setCurrentImage(null);
    setRawOutput(null);
    setLiveCameraResult(null);
    setInferenceError(null);
    setIsRunning(false);
    setModelProgress(null);
  };

  const isCustomSettings =
    confThreshold !== DEFAULT_INFERENCE_OPTIONS.confThreshold ||
    iouThreshold !== DEFAULT_INFERENCE_OPTIONS.iouThreshold ||
    roadRoiFilter !== DEFAULT_INFERENCE_OPTIONS.roadRoiFilter ||
    roiTopPercent !== DEFAULT_INFERENCE_OPTIONS.roiTopPercent ||
    agnosticNms !== DEFAULT_INFERENCE_OPTIONS.agnosticNms;

  const handleResetSettings = () => {
    setConfThreshold(DEFAULT_INFERENCE_OPTIONS.confThreshold);
    setIouThreshold(DEFAULT_INFERENCE_OPTIONS.iouThreshold);
    setRoadRoiFilter(DEFAULT_INFERENCE_OPTIONS.roadRoiFilter);
    setRoiTopPercent(DEFAULT_INFERENCE_OPTIONS.roiTopPercent);
    setAgnosticNms(DEFAULT_INFERENCE_OPTIONS.agnosticNms);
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
    selectTab(TAB_ITEMS[nextIndex].id, false);
    tabRefs.current[nextIndex]?.focus();
  };

  const activeInference = result ?? liveCameraResult;
  const detections = activeInference?.detections ?? [];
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

  const accuracyBarCount = activeInference
    ? Math.max(
        2,
        Math.min(
          CAPSULE_SLOTS,
          Math.round(8 - activeInference.inferenceMs / 120)
        )
      )
    : 5;

  const closeMobileSheet = () => {
    setIsMobileSettingsOpen(false);
    mobileSheetTriggerRef.current?.focus();
  };

  return (
    <div className="min-h-screen bg-[#F3F6F4] text-[#1F2612]">
      <div className="mx-auto flex max-w-[1440px] gap-6 px-4 py-5 sm:px-6 lg:px-8 lg:py-7">
        {/* Floating Left Icon Rail (Desktop) */}
        <aside
          aria-label="Sidebar"
          className="hidden lg:flex w-[68px] shrink-0 flex-col items-center justify-between rounded-[28px] bg-[#5B6E28] py-5 text-[#F3F6F4] sticky top-7 h-[calc(100vh-3.5rem)]"
        >
          {/* Brand Logo */}
          <div
            className="flex h-12 w-12 items-center justify-center rounded-2xl bg-white/15 text-white"
            title="Road Condition Detection"
          >
            <ScanLine className="h-5 w-5" aria-hidden="true" />
          </div>

          {/* Icon Navigation (48x48px accessible tap targets) */}
          <nav aria-label="Primary" className="flex flex-col items-center gap-3">
            {TAB_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => selectTab(item.id)}
                  title={item.label}
                  aria-label={item.label}
                  aria-current={isActive ? "page" : undefined}
                  className={`bento-btn flex h-12 w-12 items-center justify-center rounded-full ${
                    isActive
                      ? "bg-[#FF5A1C] text-[#1F2612]"
                      : "bg-white/12 text-[#F3F6F4] hover:bg-white/20"
                  }`}
                >
                  <Icon className="h-5 w-5" aria-hidden="true" />
                </button>
              );
            })}
          </nav>

          {/* Model File Status Dot */}
          <div
            className="flex flex-col items-center gap-1.5"
            title={modelReady ? "best.onnx: Ready" : "best.onnx: Model Missing"}
          >
            <span
              className={`h-3 w-3 rounded-full ring-4 ${
                modelReady
                  ? "bg-emerald-400 ring-emerald-400/25"
                  : "bg-[#FF5A1C] ring-[#FF5A1C]/25"
              }`}
            />
            <span className="text-[10px] font-semibold tracking-wide text-[#F3F6F4]">
              ONNX
            </span>
          </div>
        </aside>

        {/* Main Workspace */}
        <div className="min-w-0 flex-1 space-y-5">
          {/* Editorial Header */}
          <header className="flex flex-wrap items-start justify-between gap-4">
            <h1 className="text-3xl font-bold leading-[1.15] tracking-tight text-[#1F2612] sm:text-4xl">
              <span className="inline-flex flex-wrap items-center gap-2.5">
                <span>Road Damage</span>
                <span className="inline-flex h-9 w-9 items-center justify-center rounded-full bg-[#E7ECE8] text-[#5B6E28] align-middle">
                  <ScanLine className="h-4 w-4" aria-hidden="true" />
                </span>
                <span>Detection &amp;</span>
              </span>
              <br />
              <span className="mt-1 inline-flex flex-wrap items-center gap-2.5">
                <span className="inline-flex h-9 w-9 items-center justify-center rounded-full bg-[#FF5A1C] text-[#1F2612] align-middle">
                  <Activity className="h-4 w-4" aria-hidden="true" />
                </span>
                <span>Surface Health</span>
              </span>
            </h1>

            {/* Header Right: How to Use Tour Trigger + Non-blocking Model Status Badge */}
            <div className="flex flex-wrap items-center gap-2.5">
              <button
                ref={tourTriggerRef}
                type="button"
                onClick={() => setIsTourOpen(true)}
                className="bento-btn inline-flex min-h-[44px] items-center gap-1.5 rounded-full bg-white px-4 py-2 text-xs font-bold text-[#1F2612] hover:bg-[#E7ECE8]"
              >
                <HelpCircle
                  className="h-4 w-4 text-[#FF5A1C]"
                  aria-hidden="true"
                />
                <span>How to Use</span>
              </button>

              <div className="inline-flex min-h-[44px] items-center gap-2 rounded-full bg-[#E7ECE8] px-4 py-2 text-xs font-semibold text-[#1F2612]">
                <span
                  className={`h-2.5 w-2.5 rounded-full ${
                    modelProgress
                      ? "bg-[#FF5A1C] animate-pulse"
                      : modelReady
                      ? "bg-[#5B6E28]"
                      : "bg-[#FF5A1C]"
                  }`}
                />
                <span>YOLOv8n ONNX</span>
                <span className="text-[#5F6854]">•</span>
                <span className="text-[#1F2612] font-bold">
                  {modelProgress?.phase === "downloading"
                    ? `Loading ${modelProgress.percent}%`
                    : modelProgress?.phase === "compiling"
                    ? "Initializing WASM"
                    : modelReady === null
                    ? "Checking..."
                    : modelReady
                    ? "Ready"
                    : "Model Missing"}
                </span>
              </div>
            </div>
          </header>

          {/* 3 Primary Tab Buttons with Rising Blob Hover (Desktop) & Tactile Press (Mobile) */}
          <div className="space-y-2.5">
            <div
              id="tour-mode-tabs"
              role="tablist"
              aria-label="Dashboard Sections"
              className="grid grid-cols-3 gap-1.5 sm:flex sm:flex-nowrap sm:items-center sm:gap-2.5"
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
                    onClick={() => selectTab(tab.id)}
                    onKeyDown={(e) => handleTabKeyDown(e, index)}
                    className="blob-tab-btn inline-flex min-h-[44px] items-center justify-center gap-1.5 sm:gap-2 rounded-full px-2.5 sm:px-5 py-2.5 text-[11px] sm:text-xs font-semibold whitespace-nowrap bg-white text-[#1F2612] aria-selected:bg-[#5B6E28] aria-selected:text-white"
                  >
                    <span className="blob-tab-blobs" aria-hidden="true">
                      <span className="blob-tab-dot" />
                      <span className="blob-tab-dot" />
                      <span className="blob-tab-dot" />
                      <span className="blob-tab-dot" />
                    </span>
                    <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </div>

            {/* Mobile (< 768px) Compact Detection Settings Trigger Bar */}
            <div className="md:hidden">
              <button
                ref={mobileSheetTriggerRef}
                type="button"
                aria-expanded={isMobileSettingsOpen}
                aria-controls="mobile-settings-sheet"
                onClick={() => setIsMobileSettingsOpen(true)}
                className="bento-btn flex min-h-[44px] w-full items-center justify-between gap-2 rounded-full bg-[#E7ECE8] px-4 py-2 text-xs font-semibold text-[#1F2612]"
              >
                <span className="inline-flex items-center gap-2 truncate">
                  <SlidersHorizontal
                    className="h-3.5 w-3.5 shrink-0 text-[#5B6E28]"
                    aria-hidden="true"
                  />
                  <span>Detection Settings</span>
                  <span className="font-mono text-[11px] text-[#5F6854]">
                    Conf {confThreshold.toFixed(2)} • ROI{" "}
                    {roadRoiFilter ? `${roiTopPercent}%` : "OFF"}
                  </span>
                </span>
                <span className="shrink-0 rounded-full bg-white px-3 py-1 text-[11px] font-bold text-[#1F2612]">
                  Tune
                </span>
              </button>
            </div>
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
                    <span className="rounded-full bg-[#FF5A1C] px-2.5 py-0.5 text-[11px] font-bold text-[#1F2612]">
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
                <div className="flex flex-col justify-between rounded-3xl bg-[#7E8E36] p-5">
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-xs font-bold text-[#141A0B]">
                      Inference &amp; Accuracy
                    </span>
                    <span className="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-bold text-[#1F2612]">
                      {activeInference ? "Live" : "mAP@50"}
                    </span>
                  </div>

                  <div className="mt-3 flex items-baseline gap-1.5">
                    <span className="text-4xl font-bold tracking-tight text-white">
                      {activeInference
                        ? `${activeInference.inferenceMs.toFixed(0)}`
                        : PAPER_EVALUATION.overall.mAP50}
                    </span>
                    {activeInference && (
                      <span className="text-sm font-bold text-[#141A0B]">
                        ms
                      </span>
                    )}
                  </div>

                  <CapsuleBars
                    filledCount={accuracyBarCount}
                    fillColor="#FFFFFF"
                    emptyBorderColor="rgba(20, 26, 11, 0.38)"
                  />
                </div>

                {/* 3. Bold Card: Client-Side AI · Zero Upload */}
                <div className="flex flex-col justify-between rounded-3xl bg-[#5B6E28] p-5 text-[#F3F6F4]">
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-white/15 text-white">
                        <ShieldCheck className="h-4 w-4" aria-hidden="true" />
                      </span>
                      <span className="inline-flex items-center gap-1 rounded-full bg-white px-2.5 py-0.5 text-[11px] font-bold text-[#1F2612]">
                        <Sparkles
                          className="h-3 w-3 text-[#5B6E28]"
                          aria-hidden="true"
                        />
                        WASM Local
                      </span>
                    </div>
                    <h2 className="mt-3 text-base font-bold leading-snug text-white">
                      Client-Side AI · Zero Upload
                    </h2>
                    <p className="mt-1 text-xs leading-relaxed text-[#F3F6F4]">
                      All inference runs privately inside your browser memory.
                    </p>
                  </div>

                  <div className="mt-4">
                    {currentImage && result ? (
                      <button
                        type="button"
                        onClick={() => downloadTriggerRef.current?.()}
                        className="bento-btn inline-flex min-h-[44px] w-full items-center justify-center gap-1.5 rounded-full bg-[#FF5A1C] px-4 py-2.5 text-xs font-bold text-[#1F2612] hover:opacity-95"
                      >
                        <Download className="h-3.5 w-3.5" aria-hidden="true" />
                        Download PNG
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => selectTab("camera")}
                        className="bento-btn inline-flex min-h-[44px] w-full items-center justify-center gap-1.5 rounded-full bg-white px-4 py-2.5 text-xs font-semibold text-[#1F2612] hover:bg-[#F3F6F4]"
                      >
                        <Camera
                          className="h-3.5 w-3.5 text-[#5B6E28]"
                          aria-hidden="true"
                        />
                        Open Camera
                      </button>
                    )}
                  </div>
                </div>
              </div>

              {/* Main Bottom Tab Panel */}
              <section
                ref={panelRef}
                id={`panel-${activeTab}`}
                role="tabpanel"
                aria-labelledby={`tab-${activeTab}`}
                key={activeTab}
                className="bento-fade-in scroll-mt-4"
              >
                {activeTab === "metrics" ? (
                  <MetricsPanel result={activeInference} />
                ) : (
                  <div id="tour-workspace-stage" className="space-y-4">
                    {/* Model missing guidance banner */}
                    {modelReady === false && (
                      <div className="rounded-3xl bg-[#E7ECE8] p-5 space-y-3">
                        <div className="flex items-start gap-3">
                          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-[#FF5A1C]/15 text-[#FF5A1C]">
                            <AlertTriangle
                              className="h-4 w-4"
                              aria-hidden="true"
                            />
                          </div>
                          <div className="min-w-0 flex-1">
                            <h2 className="text-sm font-bold text-[#1F2612]">
                              Fine-Tuned ONNX Model Not Found
                            </h2>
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

                    {/* Workspace State: Camera Tab vs Upload/Scan/Result Tab */}
                    {activeTab === "camera" ? (
                      <CameraCapture
                        onImageReady={handleImageReady}
                        onLiveResult={setLiveCameraResult}
                        confThreshold={confThreshold}
                        iouThreshold={iouThreshold}
                        roadRoiFilter={roadRoiFilter}
                        roiTopRatio={roiTopRatio}
                        agnosticNms={agnosticNms}
                        disabled={isRunning}
                      />
                    ) : currentImage ? (
                      isRunning ? (
                        <ScanningPreview
                          previewUrl={currentImage.previewUrl}
                          progress={modelProgress}
                        />
                      ) : inferenceError ? (
                        <div className="rounded-3xl bg-[#E7ECE8] p-6 space-y-4">
                          <div className="flex items-start gap-3">
                            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-[#FF5A1C]/15 text-[#FF5A1C]">
                              <AlertTriangle
                                className="h-5 w-5"
                                aria-hidden="true"
                              />
                            </div>
                            <div>
                              <h2 className="text-sm font-bold text-[#1F2612]">
                                Inference Unavailable
                              </h2>
                              <p className="mt-1 text-xs leading-relaxed text-[#5F6854]">
                                {inferenceError}
                              </p>
                            </div>
                          </div>
                          <button
                            type="button"
                            onClick={handleReset}
                            className="bento-btn inline-flex min-h-[44px] items-center gap-1.5 rounded-full bg-[#5B6E28] px-5 py-2 text-xs font-semibold text-white hover:opacity-95"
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
                          roiTopPercent={roiTopPercent}
                          onRoiTopPercentChange={setRoiTopPercent}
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
            <aside
              aria-label="Detection Controls & Damage Classes"
              className="space-y-4 min-w-0"
            >
              {/* Desktop (>= 768px) Inline Detection Settings */}
              <div className="hidden md:block space-y-4">
                <div className="flex items-center justify-between gap-2 px-1">
                  <div>
                    <h2 className="text-sm font-bold text-[#1F2612]">
                      Detection Settings
                    </h2>
                    <p className="text-[11px] text-[#5F6854]">
                      Adjust sensitivity &amp; box filtering live
                    </p>
                  </div>
                  <button
                    type="button"
                    disabled={!isCustomSettings}
                    onClick={handleResetSettings}
                    className="bento-btn inline-flex min-h-[44px] items-center gap-1.5 rounded-full bg-white px-4 py-2 text-xs font-semibold text-[#1F2612] hover:bg-[#E7ECE8] disabled:cursor-default disabled:opacity-50"
                  >
                    <RotateCcw
                      className="h-3.5 w-3.5 text-[#FF5A1C]"
                      aria-hidden="true"
                    />
                    Reset Defaults
                  </button>
                </div>

                <DetectionSettingsControls
                  idPrefix="desktop-"
                  confThreshold={confThreshold}
                  setConfThreshold={setConfThreshold}
                  iouThreshold={iouThreshold}
                  setIouThreshold={setIouThreshold}
                  roadRoiFilter={roadRoiFilter}
                  setRoadRoiFilter={setRoadRoiFilter}
                  roiTopPercent={roiTopPercent}
                  setRoiTopPercent={setRoiTopPercent}
                  agnosticNms={agnosticNms}
                  setAgnosticNms={setAgnosticNms}
                />
              </div>

              {/* 4 Vertical Damage Class Summary Cards */}
              <div
                key={activeInference ? `det-${detections.length}` : "idle"}
                className="bento-result-reveal space-y-3"
              >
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
                              ? "bg-[#FF5A1C] text-[#1F2612]"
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

      {/* Mobile (< 768px) Slide-Up Bottom Sheet Drawer for Detection Settings */}
      <div
        id="mobile-settings-sheet"
        role="dialog"
        aria-modal="true"
        aria-labelledby="mobile-settings-title"
        inert={!isMobileSettingsOpen ? true : undefined}
        className={`fixed inset-0 z-50 md:hidden transition-opacity duration-200 ${
          isMobileSettingsOpen
            ? "pointer-events-auto opacity-100"
            : "pointer-events-none opacity-0"
        }`}
      >
        {/* Backdrop */}
        <div
          aria-hidden="true"
          onClick={closeMobileSheet}
          className="absolute inset-0 bg-[#1F2612]/45 backdrop-blur-[2px]"
        />

        {/* Slide-Up Sheet Panel */}
        <div
          className={`absolute inset-x-0 bottom-0 max-h-[85vh] overflow-y-auto rounded-t-[28px] bg-[#F3F6F4] p-5 shadow-2xl transition-transform duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none ${
            isMobileSettingsOpen ? "translate-y-0" : "translate-y-full"
          }`}
        >
          {/* Drag handle indicator */}
          <div
            aria-hidden="true"
            className="mx-auto mb-3 h-1.5 w-12 rounded-full bg-[#C3CCC4]"
          />

          <div className="mb-4 flex items-center justify-between gap-2">
            <div>
              <h2
                id="mobile-settings-title"
                className="text-base font-bold text-[#1F2612]"
              >
                Detection Settings
              </h2>
              <p className="text-xs text-[#5F6854]">
                Changes update road detection live
              </p>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={!isCustomSettings}
                onClick={handleResetSettings}
                className="bento-btn inline-flex min-h-[44px] items-center gap-1 rounded-full bg-[#E7ECE8] px-3.5 py-2 text-xs font-semibold text-[#1F2612] disabled:cursor-default disabled:opacity-50"
              >
                <RotateCcw
                  className="h-3.5 w-3.5 text-[#FF5A1C]"
                  aria-hidden="true"
                />
                Reset
              </button>
              <button
                ref={mobileSheetCloseRef}
                type="button"
                aria-label="Close detection settings"
                onClick={closeMobileSheet}
                className="bento-btn inline-flex h-11 w-11 items-center justify-center rounded-full bg-white text-[#1F2612]"
              >
                <X className="h-5 w-5" aria-hidden="true" />
              </button>
            </div>
          </div>

          <DetectionSettingsControls
            idPrefix="mobile-"
            confThreshold={confThreshold}
            setConfThreshold={setConfThreshold}
            iouThreshold={iouThreshold}
            setIouThreshold={setIouThreshold}
            roadRoiFilter={roadRoiFilter}
            setRoadRoiFilter={setRoadRoiFilter}
            roiTopPercent={roiTopPercent}
            setRoiTopPercent={setRoiTopPercent}
            agnosticNms={agnosticNms}
            setAgnosticNms={setAgnosticNms}
          />

          <button
            type="button"
            onClick={closeMobileSheet}
            className="bento-btn mt-4 inline-flex min-h-[44px] w-full items-center justify-center rounded-full bg-[#5B6E28] px-5 py-3 text-xs font-bold text-white"
          >
            Done
          </button>
        </div>
      </div>

      {/* Interactive Spotlight Guided Tour ("How to Use") */}
      <GuidedTour
        isOpen={isTourOpen}
        onClose={handleCloseTour}
        onSyncMobileSheet={setIsMobileSettingsOpen}
        onEnsureWorkspaceVisible={handleEnsureWorkspaceVisible}
      />
    </div>
  );
}
