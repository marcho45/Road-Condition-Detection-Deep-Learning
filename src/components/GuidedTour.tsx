"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowLeft, ArrowRight, Check, HelpCircle, X } from "lucide-react";

export interface TourStepConfig {
  id: string;
  title: string;
  description: string;
  /** Target selector(s) on desktop (>= 768px) */
  desktopSelectors: string[];
  /** Target selector(s) on mobile (< 768px) */
  mobileSelectors: string[];
  /** Whether the mobile Detection Settings bottom sheet must be open for this step */
  requiresMobileSheet?: boolean;
}

export const ROAD_TOUR_STEPS: readonly TourStepConfig[] = [
  {
    id: "input-modes",
    title: "Upload Photo or Scan Live",
    description:
      'Choose "Upload Photo" to analyze a road picture from your device (up to 5 MB), or switch to "Live Camera" to scan pavement in real time (~2.5 FPS) directly in your browser.',
    desktopSelectors: ["#tour-mode-tabs"],
    mobileSelectors: ["#tour-mode-tabs"],
    requiresMobileSheet: false,
  },
  {
    id: "detection-stage",
    title: "Detection Area & Draggable Horizon",
    description:
      'Detected cracks and potholes appear here with color-coded boxes. Once a photo is loaded, you can drag the dashed "Horizon" line up or down right on the image to adjust the road area live.',
    desktopSelectors: ["#tour-workspace-stage"],
    mobileSelectors: ["#tour-workspace-stage"],
    requiresMobileSheet: false,
  },
  {
    id: "confidence",
    title: "Confidence Threshold (Rec: 0.25)",
    description:
      "Sets the minimum certainty required before the AI draws a box. Slide left (e.g. 0.15) to catch faint cracks, or slide right (e.g. 0.40) for stricter high-certainty detections.",
    desktopSelectors: ["#desktop-tour-conf"],
    mobileSelectors: ["#mobile-tour-conf"],
    requiresMobileSheet: true,
  },
  {
    id: "overlap-nms",
    title: "Overlap Filter & Agnostic NMS",
    description:
      'Overlap Filter (Rec: 0.50) merges duplicate stacked boxes, while "One Label per Spot (Agnostic NMS)" prevents a single pothole or crack from getting two different class labels at once.',
    desktopSelectors: ["#desktop-tour-iou", "#desktop-tour-agnostic"],
    mobileSelectors: ["#mobile-tour-iou", "#mobile-tour-agnostic"],
    requiresMobileSheet: true,
  },
  {
    id: "horizon-roi",
    title: "Ignore Sky & Horizon + Reset",
    description:
      'Ignores the top 35% of the photo (adjustable 0%–60%) to skip sky, trees, and buildings. Turn it OFF for close-up downward asphalt photos — and tap "Reset Defaults" anytime to restore optimal settings.',
    desktopSelectors: ["#desktop-tour-roi"],
    mobileSelectors: ["#mobile-tour-roi"],
    requiresMobileSheet: true,
  },
  {
    id: "evaluation",
    title: "Model Evaluation Metrics",
    description:
      'Open "Evaluation" anytime to inspect the YOLOv8n (RDD2022) benchmark scores, including Test mAP@50, Optimal F1-Score, Precision, Recall, and per-class validation breakdowns.',
    desktopSelectors: ["#tab-metrics"],
    mobileSelectors: ["#tab-metrics"],
    requiresMobileSheet: false,
  },
];

interface SpotlightBox {
  top: number;
  left: number;
  width: number;
  height: number;
}

interface GuidedTourProps {
  isOpen: boolean;
  onClose: () => void;
  onSyncMobileSheet: (open: boolean) => void;
  onEnsureWorkspaceVisible: () => void;
}

function measureUnionBox(selectors: string[]): SpotlightBox | null {
  const rects: DOMRect[] = [];
  for (const sel of selectors) {
    const el = document.querySelector<HTMLElement>(sel);
    if (!el) continue;
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) {
      rects.push(r);
    }
  }
  if (rects.length === 0) return null;

  // Only union multiple rects if they share the same column; otherwise spotlight primary rect
  const primary = rects[0];
  const aligned = rects.filter((r) => Math.abs(r.left - primary.left) < 24);

  let minLeft = aligned[0].left;
  let minTop = aligned[0].top;
  let maxRight = aligned[0].right;
  let maxBottom = aligned[0].bottom;

  for (const r of aligned) {
    minLeft = Math.min(minLeft, r.left);
    minTop = Math.min(minTop, r.top);
    maxRight = Math.max(maxRight, r.right);
    maxBottom = Math.max(maxBottom, r.bottom);
  }

  const pad = 6;
  return {
    top: Math.max(4, minTop - pad),
    left: Math.max(4, minLeft - pad),
    width: Math.min(window.innerWidth - 8, maxRight - minLeft + pad * 2),
    height: Math.min(window.innerHeight - 8, maxBottom - minTop + pad * 2),
  };
}

export function GuidedTour({
  isOpen,
  onClose,
  onSyncMobileSheet,
  onEnsureWorkspaceVisible,
}: GuidedTourProps) {
  const [stepIndex, setStepIndex] = useState(0);
  const [spotlight, setSpotlight] = useState<SpotlightBox | null>(null);
  const [viewport, setViewport] = useState({ w: 1280, h: 800 });
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const nextBtnRef = useRef<HTMLButtonElement | null>(null);

  const currentStep = ROAD_TOUR_STEPS[stepIndex] ?? ROAD_TOUR_STEPS[0];
  const isLastStep = stepIndex === ROAD_TOUR_STEPS.length - 1;

  const updateMeasurement = useCallback((step: TourStepConfig) => {
    if (typeof window === "undefined") return;
    const isMobile = window.innerWidth < 768;
    const selectors = isMobile ? step.mobileSelectors : step.desktopSelectors;
    setViewport({ w: window.innerWidth, h: window.innerHeight });
    setSpotlight(measureUnionBox(selectors));
  }, []);

  // Reset to step 0 each time the tour opens
  const handleClose = useCallback(() => {
    onSyncMobileSheet(false);
    setStepIndex(0);
    onClose();
  }, [onClose, onSyncMobileSheet]);

  // Coordinate workspace tab, mobile bottom sheet, scrolling, and spotlight measurement per step
  useEffect(() => {
    if (!isOpen || typeof window === "undefined") return;

    const isMobile = window.innerWidth < 768;
    const step = ROAD_TOUR_STEPS[stepIndex];

    if (step.id === "detection-stage") {
      onEnsureWorkspaceVisible();
    }

    const needSheet = Boolean(isMobile && step.requiresMobileSheet);
    onSyncMobileSheet(needSheet);

    const delayMs = isMobile ? 240 : 60;
    const timer = window.setTimeout(() => {
      const selectors = isMobile ? step.mobileSelectors : step.desktopSelectors;
      const primaryEl = document.querySelector<HTMLElement>(selectors[0]);
      if (primaryEl) {
        const reduceMotion = window.matchMedia(
          "(prefers-reduced-motion: reduce)"
        ).matches;
        primaryEl.scrollIntoView({
          behavior: reduceMotion ? "auto" : "smooth",
          block: "center",
          inline: "nearest",
        });
      }

      // Measure immediately and once more after smooth scroll settles
      updateMeasurement(step);
      window.setTimeout(() => {
        updateMeasurement(step);
        nextBtnRef.current?.focus({ preventScroll: true });
      }, 220);
    }, delayMs);

    return () => window.clearTimeout(timer);
  }, [
    isOpen,
    stepIndex,
    onSyncMobileSheet,
    onEnsureWorkspaceVisible,
    updateMeasurement,
  ]);

  // Keep spotlight synced on window resize or scroll
  useEffect(() => {
    if (!isOpen) return;

    const handleSync = () => updateMeasurement(currentStep);
    window.addEventListener("resize", handleSync);
    window.addEventListener("scroll", handleSync, true);
    return () => {
      window.removeEventListener("resize", handleSync);
      window.removeEventListener("scroll", handleSync, true);
    };
  }, [isOpen, currentStep, updateMeasurement]);

  // Keyboard navigation: Escape closes, ArrowRight/ArrowLeft steps through
  useEffect(() => {
    if (!isOpen) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        handleClose();
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        if (stepIndex < ROAD_TOUR_STEPS.length - 1) {
          setStepIndex((i) => i + 1);
        } else {
          handleClose();
        }
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        if (stepIndex > 0) {
          setStepIndex((i) => i - 1);
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, stepIndex, handleClose]);

  if (!isOpen) return null;

  // Compute smart popover position that never clips outside viewport or hides compact targets
  const cardWidth = Math.min(360, viewport.w - 24);
  const estimatedCardHeight = 228;
  let cardLeft = Math.max(12, (viewport.w - cardWidth) / 2);
  let cardTop = Math.max(12, viewport.h - estimatedCardHeight - 16);

  if (spotlight) {
    const centerX = spotlight.left + spotlight.width / 2;
    cardLeft = Math.max(
      12,
      Math.min(viewport.w - cardWidth - 12, centerX - cardWidth / 2)
    );

    const spaceBelow = viewport.h - (spotlight.top + spotlight.height);
    const spaceAbove = spotlight.top;

    if (spaceBelow >= estimatedCardHeight + 20) {
      cardTop = spotlight.top + spotlight.height + 14;
    } else if (spaceAbove >= estimatedCardHeight + 20) {
      cardTop = spotlight.top - estimatedCardHeight - 14;
    } else {
      // Large target (e.g. photo workspace on mobile): dock cleanly near bottom with breathing room
      cardTop = Math.max(12, viewport.h - estimatedCardHeight - 14);
    }
  }

  return (
    <div
      className="fixed inset-0 z-[70]"
      role="dialog"
      aria-modal="true"
      aria-labelledby="guided-tour-title"
      aria-describedby="guided-tour-desc"
    >
      {/* Clickable backdrop outside spotlight to dismiss anytime */}
      <div
        aria-hidden="true"
        onClick={handleClose}
        className="absolute inset-0 cursor-pointer"
      />

      {/* Spotlight cutout ring */}
      {spotlight ? (
        <div
          aria-hidden="true"
          style={{
            top: `${spotlight.top}px`,
            left: `${spotlight.left}px`,
            width: `${spotlight.width}px`,
            height: `${spotlight.height}px`,
            boxShadow: "0 0 0 9999px rgba(31, 38, 18, 0.62)",
          }}
          className="pointer-events-none fixed rounded-3xl ring-3 ring-[#FF5A1C] transition-[top,left,width,height] duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none"
        />
      ) : (
        <div
          aria-hidden="true"
          className="pointer-events-none fixed inset-0 bg-[#1F2612]/62"
        />
      )}

      {/* Tour Popover Card */}
      <div
        ref={dialogRef}
        style={{
          top: `${cardTop}px`,
          left: `${cardLeft}px`,
          width: `${cardWidth}px`,
        }}
        className="bento-result-reveal fixed z-10 rounded-3xl bg-[#F3F6F4] p-5 text-[#1F2612] shadow-2xl ring-1 ring-[#5B6E28]/20 transition-[top,left] duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none"
      >
        {/* Top bar: Step badge + Skip/Close */}
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-[#5B6E28] px-3 py-1 text-[11px] font-bold text-white">
            <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />
            Step {stepIndex + 1} of {ROAD_TOUR_STEPS.length}
          </span>

          <button
            type="button"
            onClick={handleClose}
            aria-label="Close guided tour"
            className="bento-btn inline-flex min-h-[44px] min-w-[44px] -mr-2 -my-2 items-center justify-center gap-1 rounded-full px-3 text-xs font-semibold text-[#5F6854] hover:bg-[#E7ECE8] hover:text-[#1F2612]"
          >
            <span>Skip</span>
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        {/* Step Content */}
        <h2
          id="guided-tour-title"
          className="mt-3 text-base font-bold tracking-tight text-[#1F2612]"
        >
          {currentStep.title}
        </h2>
        <p
          id="guided-tour-desc"
          className="mt-1.5 text-xs leading-relaxed text-[#5F6854]"
        >
          {currentStep.description}
        </p>

        {/* Bottom bar: Progress dots + Back / Next buttons */}
        <div className="mt-4 flex items-center justify-between gap-2 pt-1">
          <div className="flex items-center gap-1.5" aria-hidden="true">
            {ROAD_TOUR_STEPS.map((s, idx) => (
              <span
                key={s.id}
                className={`h-2 rounded-full transition-all duration-200 ${
                  idx === stepIndex
                    ? "w-5 bg-[#FF5A1C]"
                    : idx < stepIndex
                    ? "w-2 bg-[#5B6E28]"
                    : "w-2 bg-[#C3CCC4]"
                }`}
              />
            ))}
          </div>

          <div className="flex items-center gap-2">
            {stepIndex > 0 && (
              <button
                type="button"
                onClick={() => setStepIndex((i) => i - 1)}
                className="bento-btn inline-flex min-h-[44px] items-center gap-1 rounded-full bg-[#E7ECE8] px-4 py-2 text-xs font-semibold text-[#1F2612] hover:bg-[#DCE3DE]"
              >
                <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
                Back
              </button>
            )}

            <button
              ref={nextBtnRef}
              type="button"
              onClick={() => {
                if (isLastStep) {
                  handleClose();
                } else {
                  setStepIndex((i) => i + 1);
                }
              }}
              className="bento-btn inline-flex min-h-[44px] items-center gap-1.5 rounded-full bg-[#FF5A1C] px-5 py-2 text-xs font-bold text-[#1F2612] hover:opacity-95"
            >
              {isLastStep ? (
                <>
                  <span>Got It</span>
                  <Check className="h-3.5 w-3.5" aria-hidden="true" />
                </>
              ) : (
                <>
                  <span>Next</span>
                  <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </>
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
