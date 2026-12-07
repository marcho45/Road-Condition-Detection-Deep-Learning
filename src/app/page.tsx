"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Box,
  AlertTriangle,
  BarChart3,
  Camera,
  HelpCircle,
  Image as ImageIcon,
  Loader2,
  RotateCcw,
  Laptop,
  ScanLine,
  SlidersHorizontal,
  Timer,
  Upload,
  X,
} from "lucide-react";
import { UploadZone } from "@/components/UploadZone";
import { CameraCapture } from "@/components/CameraCapture";
import { DetectionCanvas } from "@/components/DetectionCanvas";
import { ScanningPreview } from "@/components/ScanningPreview";
import { MetricsPanel } from "@/components/MetricsPanel";
import { GuidedTour } from "@/components/GuidedTour";
import {
  validateImageFile,
  type ValidatedImage,
} from "@/lib/fileValidator";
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

function SettingSwitch({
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
    <div id={containerId} className="setting-switch">
      <div className="flex items-center justify-between gap-2">
        <div className="min-w-0">
          <label
            id={labelId}
            htmlFor={id}
            className="block cursor-pointer text-xs font-semibold text-ink leading-snug"
          >
            {label}
          </label>
          <span
            id={hintId}
            className="block text-xs text-muted leading-snug mt-0.5"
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
              checked ? "bg-navy" : "bg-muted"
            }`}
          >
            <span
              className={`inline-block h-4 w-4 rounded-full bg-white transition-transform duration-200 ${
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
    <div className="settings-controls">
      <div className="settings-thresholds">
        {/* Confidence Slider Card */}
        <div
          id={`${idPrefix}tour-conf`}
          className="setting-threshold"
        >
          <div>
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor={confId}
                className="text-xs font-semibold text-ink"
              >
                Confidence
              </label>
              <div className="setting-value">
                <output
                  htmlFor={confId}
                  className="setting-reading"
                >
                  {confThreshold.toFixed(2)}
                </output>
                <span className="text-xs font-medium text-muted">
                  ({Math.round(confThreshold * 100)}% min)
                </span>
              </div>
            </div>
            <p
              id={confDescId}
              className="mt-1 text-xs leading-snug text-muted"
            >
              Minimum AI certainty needed to draw a box.
            </p>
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
            className="settings-slider w-full"
          />
          <div className="flex items-center justify-between text-xs font-medium text-muted">
            <span>More sensitive</span>
            <span className="setting-recommendation">Rec: 0.25</span>
            <span>Stricter</span>
          </div>
        </div>

        {/* Overlap Filter (NMS IoU) Slider Card */}
        <div
          id={`${idPrefix}tour-iou`}
          className="setting-threshold"
        >
          <div>
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor={iouId}
                className="text-xs font-semibold text-ink"
              >
                Overlap Filter (IoU)
              </label>
              <div className="setting-value">
                <output
                  htmlFor={iouId}
                  className="setting-reading"
                >
                  {iouThreshold.toFixed(2)}
                </output>
                <span className="text-xs font-medium text-muted">
                  {iouThreshold <= 0.55 ? "(Clean boxes)" : "(High overlap)"}
                </span>
              </div>
            </div>
            <p
              id={iouDescId}
              className="mt-1 text-xs leading-snug text-muted"
            >
              Merges duplicate boxes stacked on the same spot.
            </p>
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
            className="settings-slider w-full"
          />
          <div className="flex items-center justify-between text-xs font-medium text-muted">
            <span>Fewer duplicates</span>
            <span className="setting-recommendation">Rec: 0.50</span>
            <span>Allow overlap</span>
          </div>
        </div>
      </div>

      {/* Post-Processing Switches Card (with 0–60% ROI Horizon Slider when ON) */}
      <div className="settings-switches">
        <SettingSwitch
          id={`${idPrefix}agnostic-nms-switch`}
          containerId={`${idPrefix}tour-agnostic`}
          label="One Label per Spot (Agnostic NMS)"
          hint="Prevents one damage area from getting two different class labels."
          checked={agnosticNms}
          onChange={setAgnosticNms}
        />

        <SettingSwitch
          id={`${idPrefix}roi-filter-switch`}
          containerId={`${idPrefix}tour-roi`}
          label={`Ignore Top ${roiTopPercent}% (Sky & Horizon)`}
          hint="Skips upper background area, or drag the horizon line directly on the photo."
          checked={roadRoiFilter}
          onChange={setRoadRoiFilter}
        >
          {roadRoiFilter && (
            <div className="mt-2 border-t border-line pt-2">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor={roiSliderId}
                  className="text-xs font-semibold text-ink"
                >
                  Horizon Cutoff (0% – 60%)
                </label>
                <output
                  htmlFor={roiSliderId}
                  className="rounded-lg bg-background px-2.5 py-0.5 font-mono text-xs font-semibold text-ink"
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
                className="settings-slider mt-0.5 w-full"
              />
              <div className="flex items-center justify-between text-xs font-medium text-muted">
                <span>0% (Full photo)</span>
                <span>Default 35%</span>
                <span>60% (Lower road)</span>
              </div>
            </div>
          )}
        </SettingSwitch>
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
  const [isLoadingSample, setIsLoadingSample] = useState(false);
  const [rawOutput, setRawOutput] = useState<RawInferenceOutput | null>(null);
  const [liveCameraResult, setLiveCameraResult] =
    useState<InferenceResult | null>(null);
  const [inferenceError, setInferenceError] = useState<string | null>(null);

  const panelRef = useRef<HTMLElement | null>(null);
  const mobileSheetTriggerRef = useRef<HTMLButtonElement | null>(null);
  const mobileSheetCloseRef = useRef<HTMLButtonElement | null>(null);
  const tourTriggerRef = useRef<HTMLButtonElement | null>(null);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const runIdRef = useRef(0);

  const openMobileSheet = useCallback(() => {
    setIsMobileSettingsOpen(true);
    // Keep the photo/camera stage framed in the upper half above the ~48% bottom sheet
    if (typeof window !== "undefined" && panelRef.current) {
      const reduceMotion = window.matchMedia(
        "(prefers-reduced-motion: reduce)"
      ).matches;
      panelRef.current.scrollIntoView({
        behavior: reduceMotion ? "auto" : "smooth",
        block: "start",
      });
    }
  }, []);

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

  const handleTrySamplePhoto = async () => {
    if (isLoadingSample || isRunning || modelReady !== true) return;
    setIsLoadingSample(true);
    setInferenceError(null);

    try {
      const response = await fetch("/samples/sample-road.jpg?v=3");
      if (!response.ok) {
        throw new Error(`Failed to load sample photo (HTTP ${response.status}).`);
      }
      const blob = await response.blob();
      const file = new File([blob], "sample-road.jpg", {
        type: blob.type || "image/jpeg",
      });
      const validation = await validateImageFile(file);
      if (!validation.ok) {
        throw new Error(validation.error);
      }

      handleImageReady(validation.data);

      // Smoothly scroll to the Detection Result workspace on mobile or when below the fold
      requestAnimationFrame(() => {
        const el = panelRef.current;
        if (!el || typeof window === "undefined") return;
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
    } catch (err) {
      setInferenceError(
        err instanceof Error
          ? err.message
          : "Unable to load the sample road photo."
      );
      setActiveTab("upload");
    } finally {
      setIsLoadingSample(false);
    }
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

  const closeMobileSheet = () => {
    setIsMobileSettingsOpen(false);
    mobileSheetTriggerRef.current?.focus();
  };

  const modelStatus =
    modelProgress?.phase === "downloading"
      ? `Loading ${modelProgress.percent}%`
      : modelProgress?.phase === "compiling"
        ? "Initializing WASM"
        : modelReady === null
          ? "Checking..."
          : modelReady
            ? "Ready"
            : "Model Missing";
  const statusTone =
    modelReady === false ? "missing" : modelStatus === "Ready" ? "ready" : "pending";

  const sampleAction = (
    <button
      type="button"
      disabled={isLoadingSample || isRunning || modelReady !== true}
      onClick={handleTrySamplePhoto}
      className="control control-secondary"
    >
      {isLoadingSample || isRunning ? (
        <>
          <Loader2
            className="ui-icon animate-spin"
            aria-hidden="true"
          />
          {isLoadingSample ? "Loading Sample…" : "Scanning…"}
        </>
      ) : modelReady === null ? (
        <>
          <Loader2
            className="ui-icon animate-spin"
            aria-hidden="true"
          />
          Preparing AI…
        </>
      ) : (
        <>
          <ImageIcon
            className="ui-icon"
            aria-hidden="true"
          />
          Try Sample Photo
        </>
      )}
    </button>
  );

  return (
    <div className="dashboard">
      <aside aria-label="Sidebar" className="sidebar">
        <div className="sidebar-brand">
          <svg className="road-mark" viewBox="0 0 48 40" fill="none" aria-hidden="true">
            <path d="M4 36 19 4M44 36 29 4" stroke="currentColor" strokeWidth="3" />
            <path d="M24 4v32" stroke="currentColor" strokeWidth="2" strokeDasharray="4 5" />
          </svg>
          <div>
            <p className="brand-initials">RCD</p>
            <p className="brand-name">Road Condition<br className="hidden lg:block" /> Detection</p>
          </div>
        </div>

        <nav id="sidebar-navigation" aria-label="Primary" className="sidebar-nav">
          {TAB_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                id={`sidebar-${item.id}`}
                type="button"
                onClick={() => selectTab(item.id)}
                aria-current={activeTab === item.id ? "page" : undefined}
                aria-controls={activeTab === item.id ? `panel-${item.id}` : undefined}
                className="sidebar-link"
              >
                <Icon className="ui-icon" aria-hidden="true" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-status" title={`best.onnx: ${modelStatus}`}>
          <span className="status-dot" data-tone={statusTone} aria-hidden="true" />
          <span>ONNX</span>
        </div>
      </aside>

      <div className="dashboard-content">
        <header className="hero">
          <div className="hero-art" aria-hidden="true" />
          <div className="hero-copy">
            <h1>Road Condition <span>Detection</span></h1>
            <p className="hero-context">Road Damage Detection &amp; Surface Health</p>
            <p className="hero-description">
              Detect and analyze road surface damage with YOLOv8n and ONNX Runtime Web
            </p>
          </div>
          <div className="hero-actions">
            <div className="model-status" role="status">
              <span className="status-dot" data-tone={statusTone} aria-hidden="true" />
              <span>YOLOv8n ONNX</span>
              <span aria-hidden="true">·</span>
              <span>{modelStatus}</span>
            </div>
            <button
              ref={tourTriggerRef}
              type="button"
              onClick={() => setIsTourOpen(true)}
              className="control hero-guide"
            >
              <HelpCircle className="ui-icon" aria-hidden="true" />
              How to Use
            </button>
          </div>
        </header>

        <main className="workspace">
          <h2 className="workspace-heading">
            {TAB_ITEMS.find((item) => item.id === activeTab)?.label}
          </h2>
          <div id="tour-mode-tabs" role="tablist" aria-label="Dashboard Sections" className="workspace-tabs">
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
                  aria-controls={isActive ? `panel-${tab.id}` : undefined}
                  tabIndex={isActive ? 0 : -1}
                  type="button"
                  onClick={() => selectTab(tab.id)}
                  onKeyDown={(e) => handleTabKeyDown(e, index)}
                  className="control workspace-tab"
                >
                  <Icon className="ui-icon" aria-hidden="true" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </div>

          <div className="inspection-grid" data-mode={activeTab}>
            <div className="inspection-workspace">
              <section
                ref={panelRef}
                id={`panel-${activeTab}`}
                role="tabpanel"
                aria-labelledby={`tab-${activeTab}`}
                key={activeTab}
                className="inspection-stage min-w-0 scroll-mt-4"
              >
                {activeTab === "metrics" ? (
                  <MetricsPanel result={activeInference} />
                ) : (
                  <div id="tour-workspace-stage" className="stage-content">
                    {/* Mobile (< 768px) Detection Settings Bar kept together with workspace (hidden when Detection Result card shows its own inline bar) */}
                    {!(activeTab === "upload" && currentImage && !isRunning && !inferenceError) && (
                      <div className="stage-mobile-settings md:hidden">
                        <button
                          ref={mobileSheetTriggerRef}
                          type="button"
                          aria-expanded={isMobileSettingsOpen}
                          aria-controls="mobile-settings-sheet"
                          onClick={openMobileSheet}
                          className="ui-button flex min-h-[52px] w-full items-center justify-between gap-2 rounded-xl bg-white px-4 py-2 text-left"
                        >
                          <span className="flex min-w-0 items-center gap-2">
                            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-navy text-white">
                              <SlidersHorizontal
                                className="h-4 w-4"
                                aria-hidden="true"
                              />
                            </span>
                            <span className="min-w-0">
                              <span className="block text-xs font-semibold text-ink">
                                Detection Settings
                              </span>
                              <span className="mt-0.5 flex flex-wrap items-center gap-2">
                                <span className="rounded-lg bg-surface px-2 py-0.5 font-mono text-xs font-semibold text-ink">
                                  Conf {confThreshold.toFixed(2)}
                                </span>
                                <span className="rounded-lg bg-surface px-2 py-0.5 font-mono text-xs font-semibold text-ink">
                                  IoU {iouThreshold.toFixed(2)}
                                </span>
                                <span className="rounded-lg bg-blue/20 px-2 py-0.5 font-mono text-xs font-semibold text-ink">
                                  ROI {roadRoiFilter ? `${roiTopPercent}%` : "OFF"}
                                </span>
                              </span>
                            </span>
                          </span>
                          <span className="shrink-0 rounded-lg bg-navy px-3 py-2 text-xs font-semibold text-white">
                            Tune
                          </span>
                        </button>
                      </div>
                    )}
                    {/* Model missing guidance banner */}
                    {modelReady === false && (
                      <div className="rounded-xl border border-warning/25 bg-warning-surface p-4 space-y-3">
                        <div className="flex items-start gap-3">
                          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-warning/10 text-warning">
                            <AlertTriangle
                              className="h-4 w-4"
                              aria-hidden="true"
                            />
                          </div>
                          <div className="min-w-0 flex-1">
                            <h2 className="text-sm font-semibold text-ink">
                              Fine-Tuned ONNX Model Not Found
                            </h2>
                            <p className="mt-1 text-xs leading-relaxed text-muted">
                              Place your exported fine-tuned YOLOv8n model at{" "}
                              <code className="rounded bg-white px-1.5 py-0.5 font-mono font-semibold text-ink">
                                public{MODEL_PATH}
                              </code>{" "}
                              to enable live road damage detection.
                            </p>
                            <div className="mt-3 overflow-x-auto rounded-xl bg-ink p-4 font-mono text-xs leading-relaxed text-background">
                              <p className="text-slate-300">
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
                        <div className="rounded-xl border border-danger/25 bg-danger-surface p-4 space-y-4">
                          <div className="flex items-start gap-3">
                            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-danger/10 text-danger">
                              <AlertTriangle
                                className="h-5 w-5"
                                aria-hidden="true"
                              />
                            </div>
                            <div>
                              <h2 className="text-sm font-semibold text-ink">
                                Inference Unavailable
                              </h2>
                              <p className="mt-1 text-xs leading-relaxed text-muted">
                                {inferenceError}
                              </p>
                            </div>
                          </div>
                          <button
                            type="button"
                            onClick={handleReset}
                            className="ui-button inline-flex min-h-[44px] items-center gap-2 rounded-lg bg-navy px-5 py-2 text-xs font-semibold text-white hover:bg-blue"
                          >
                            Try Another Photo
                          </button>
                        </div>
                      ) : (
                        <DetectionCanvas
                          image={currentImage.image}
                          detections={detections}
                          inferenceMs={result?.inferenceMs}
                          confThreshold={confThreshold}
                          iouThreshold={iouThreshold}
                          roadRoiFilter={roadRoiFilter}
                          roiTopPercent={roiTopPercent}
                          onRoiTopPercentChange={setRoiTopPercent}
                          onOpenMobileSettings={openMobileSheet}
                          isMobileSettingsOpen={isMobileSettingsOpen}
                          filteredByRoi={result?.filteredByRoi}
                          imageMeta={{
                            width: currentImage.width,
                            height: currentImage.height,
                            sizeBytes: currentImage.sizeBytes,
                            detectedFormat: currentImage.detectedFormat,
                          }}
                          onReset={handleReset}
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
              {activeTab === "upload" && <div className="stage-actions">{sampleAction}</div>}
            </div>

            {activeTab !== "metrics" && (
              <section className="panel model-panel" aria-labelledby="model-info-title">
                <h2 id="model-info-title" className="panel-heading">
                  <Box className="ui-icon" aria-hidden="true" />
                  Model Information
                </h2>
                <dl className="model-facts">
                  <div>
                    <dt>Model</dt>
                    <dd>{PAPER_EVALUATION.architecture}</dd>
                  </div>
                  <div>
                    <dt>Input size</dt>
                    <dd>{PAPER_EVALUATION.inputSize}</dd>
                  </div>
                  <div>
                    <dt>Classes</dt>
                    <dd>{RDD_CLASSES.length} ({RDD_CLASSES.map((cls) => cls.code).join(", ")})</dd>
                  </div>
                  <div>
                    <dt>Dataset</dt>
                    <dd>{PAPER_EVALUATION.dataset}</dd>
                  </div>
                </dl>
                <div className="model-health" data-tone={statusTone}>
                  <span className="status-dot" data-tone={statusTone} aria-hidden="true" />
                  {modelStatus === "Ready" ? "Model Ready" : modelStatus}
                </div>
              </section>
            )}

            <aside aria-label="Detection Controls" className="panel settings-panel hidden md:block">
              <div className="settings-heading">
                <h2 className="panel-heading">
                  <SlidersHorizontal className="ui-icon" aria-hidden="true" />
                  Detection Settings
                </h2>
                <p>Adjust sensitivity &amp; box filtering live</p>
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
              <button
                type="button"
                disabled={!isCustomSettings}
                onClick={handleResetSettings}
                className="control control-secondary settings-reset"
              >
                <RotateCcw className="ui-icon" aria-hidden="true" />
                Reset Defaults
              </button>
            </aside>
          </div>

          <section className="metric-grid" aria-label="Detection overview">
            <div className="panel metric-card metric-featured">
              <h2 className="panel-heading"><ScanLine className="ui-icon" aria-hidden="true" />Detected Damages</h2>
              <div className="metric-number">
                {detections.length}
                <span>{detections.length === 1 ? "issue" : "issues"}</span>
              </div>
              <p>{avgConfidence !== null ? `${avgConfidence.toFixed(0)}% avg confidence` : "Idle"}</p>
            </div>
            <div className="panel metric-card">
              <h2 className="panel-heading"><Timer className="ui-icon" aria-hidden="true" />Inference Time</h2>
              <div className="metric-number">
                {activeInference ? activeInference.inferenceMs.toFixed(0) : "—"}
                <span>ms</span>
              </div>
              <p>{activeInference ? "Live result" : "Awaiting detection"}</p>
            </div>
            <div className="panel metric-card">
              <h2 className="panel-heading"><BarChart3 className="ui-icon" aria-hidden="true" />mAP@50 (Model)</h2>
              <div className="metric-number">{PAPER_EVALUATION.overall.mAP50}</div>
              <p>RDD2022 validation</p>
            </div>
            <div className="panel metric-card">
              <h2 className="panel-heading"><Laptop className="ui-icon" aria-hidden="true" />Platform</h2>
              <div className="platform-value">Client-Side AI · Zero Upload</div>
              <p>WASM Local · All inference runs privately inside your browser memory.</p>
              {activeTab !== "upload" && <div className="metric-action">{sampleAction}</div>}
            </div>
          </section>

          <section aria-labelledby="damage-classes-title">
            <h2 id="damage-classes-title" className="damage-heading">Damage Classes</h2>
            <div className="damage-grid">
              {RDD_CLASSES.map((cls) => {
                const count = detections.filter(
                  (d) => d.code === cls.code
                ).length;
                return (
                  <div
                    key={cls.code}
                    className="panel damage-card"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <span
                          className="flex shrink-0 items-center"
                          aria-hidden="true"
                        >
                          <span
                            className="h-3 w-3 rounded-full"
                            style={{ backgroundColor: cls.color }}
                          />
                        </span>
                        <div className="min-w-0">
                          <p className="font-mono text-xs font-semibold text-muted">
                            {cls.code}
                          </p>
                          <h3 className="text-sm font-semibold text-ink">
                            {cls.name}
                          </h3>
                        </div>
                      </div>

                      <span
                        className={`shrink-0 rounded-lg px-3 py-1 font-mono text-xs font-semibold transition-colors duration-200 ${
                          count > 0
                            ? "bg-navy text-white"
                            : "bg-white text-ink"
                        }`}
                      >
                        {count}
                      </span>
                    </div>

                    <p className="mt-2.5 text-xs leading-relaxed text-muted">
                      {cls.description}
                    </p>
                  </div>
                );
              })}
            </div>
          </section>
        </main>
      </div>

      {/* Mobile (< 768px) Half-Height (~48vh) Slide-Up Bottom Sheet so photo stays visible live while tuning */}
      <div
        id="mobile-settings-sheet"
        role="dialog"
        aria-modal="false"
        aria-labelledby="mobile-settings-title"
        inert={!isMobileSettingsOpen ? true : undefined}
        className={`fixed inset-0 z-50 md:hidden transition-opacity duration-200 ${
          isMobileSettingsOpen
            ? "pointer-events-auto opacity-100"
            : "pointer-events-none opacity-0"
        }`}
      >
        {/* Subtle non-blurring backdrop so the photo above remains crystal clear while dragging sliders */}
        <div
          aria-hidden="true"
          onClick={closeMobileSheet}
          className="absolute inset-0 bg-navy/20"
        />

        {/* Half-Height Slide-Up Sheet Panel (~48dvh) */}
        <div
          className={`absolute inset-x-0 bottom-0 max-h-[48dvh] overflow-y-auto rounded-t-xl border border-line bg-white px-4 pt-3 pb-5 shadow-lg transition-transform duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none ${
            isMobileSettingsOpen ? "translate-y-0" : "translate-y-full"
          }`}
        >
          {/* Drag handle indicator */}
          <div
            aria-hidden="true"
            className="mx-auto mb-2.5 h-1.5 w-12 rounded-lg bg-line"
          />

          <div className="mb-3 flex items-center justify-between gap-2">
            <div>
              <h2
                id="mobile-settings-title"
                className="text-sm font-semibold text-ink"
              >
                Detection Settings
              </h2>
              <p className="text-xs text-muted">
                Slide to tune live while viewing the photo above
              </p>
            </div>

            <div className="flex shrink-0 items-center gap-2">
              <button
                type="button"
                disabled={!isCustomSettings}
                onClick={handleResetSettings}
                className="ui-button inline-flex min-h-[44px] items-center gap-1 rounded-lg bg-surface px-4 py-2 text-xs font-semibold text-ink disabled:cursor-default disabled:opacity-50"
              >
                <RotateCcw
                  className="h-3.5 w-3.5 text-navy"
                  aria-hidden="true"
                />
                Reset
              </button>
              <button
                ref={mobileSheetCloseRef}
                type="button"
                aria-label="Close detection settings"
                onClick={closeMobileSheet}
                className="ui-button inline-flex h-11 w-11 items-center justify-center rounded-lg bg-white text-ink"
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
            className="ui-button mt-4 inline-flex min-h-[44px] w-full items-center justify-center rounded-lg bg-navy px-5 py-3 text-xs font-semibold text-white"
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
