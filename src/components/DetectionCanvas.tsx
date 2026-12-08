"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Download,
  GripHorizontal,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";
import type { Detection } from "@/lib/yoloOnnx";
import { formatBytes } from "@/lib/fileValidator";

const MIN_ROI_PERCENT = 0;
const MAX_ROI_PERCENT = 60;

interface DetectionCanvasProps {
  image: HTMLImageElement;
  detections: Detection[];
  inferenceMs?: number | null;
  confThreshold: number;
  iouThreshold: number;
  roadRoiFilter: boolean;
  roiTopPercent: number;
  onRoiTopPercentChange: (nextPercent: number) => void;
  onOpenMobileSettings: () => void;
  isMobileSettingsOpen: boolean;
  filteredByRoi?: number;
  imageMeta?: {
    width: number;
    height: number;
    sizeBytes: number;
    detectedFormat: string;
  };
  onReset: () => void;
}

export function DetectionCanvas({
  image,
  detections,
  inferenceMs,
  confThreshold,
  iouThreshold,
  roadRoiFilter,
  roiTopPercent,
  onRoiTopPercentChange,
  onOpenMobileSettings,
  isMobileSettingsOpen,
  filteredByRoi = 0,
  imageMeta,
  onReset,
}: DetectionCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [isDraggingHorizon, setIsDraggingHorizon] = useState(false);

  // Draw road image + crisp bounding boxes (only redraws when image or detections change)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = image.naturalWidth;
    const h = image.naturalHeight;
    canvas.width = w;
    canvas.height = h;

    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(image, 0, 0, w, h);

    const lineWidth = Math.max(2, Math.round(Math.min(w, h) / 220));
    const fontSize = Math.max(14, Math.round(Math.min(w, h) / 40));
    ctx.font = `700 ${fontSize}px ui-sans-serif, system-ui, sans-serif`;

    for (const det of detections) {
      const { x1, y1, width, height } = det.box;

      ctx.strokeStyle = det.color;
      ctx.lineWidth = lineWidth;
      ctx.strokeRect(x1, y1, width, height);

      ctx.fillStyle = `${det.color}24`;
      ctx.fillRect(x1, y1, width, height);

      const text = `${det.code} ${(det.confidence * 100).toFixed(1)}%`;
      const textMetrics = ctx.measureText(text);
      const padX = 8;
      const padY = 4;
      const badgeW = textMetrics.width + padX * 2;
      const badgeH = fontSize + padY * 2;
      const badgeY = y1 - badgeH >= 0 ? y1 - badgeH : y1;

      ctx.fillStyle = det.color;
      ctx.fillRect(x1, badgeY, badgeW, badgeH);

      ctx.fillStyle = "#FFFFFF";
      ctx.textBaseline = "top";
      ctx.fillText(text, x1 + padX, badgeY + padY);
    }
  }, [image, detections]);

  const handleDownload = useCallback(() => {
    const srcCanvas = canvasRef.current;
    if (!srcCanvas) return;

    // Compose export PNG including subtle ROI horizon indicator if active
    const exportCanvas = document.createElement("canvas");
    exportCanvas.width = srcCanvas.width;
    exportCanvas.height = srcCanvas.height;
    const ctx = exportCanvas.getContext("2d");
    if (!ctx) return;

    ctx.drawImage(srcCanvas, 0, 0);

    if (roadRoiFilter && roiTopPercent > 0) {
      const w = exportCanvas.width;
      const h = exportCanvas.height;
      const horizonY = Math.round(h * (roiTopPercent / 100));
      const lineWidth = Math.max(2, Math.round(Math.min(w, h) / 260));

      ctx.save();
      ctx.fillStyle = "rgba(31, 38, 18, 0.14)";
      ctx.fillRect(0, 0, w, horizonY);
      ctx.beginPath();
      ctx.setLineDash([Math.max(8, lineWidth * 4), Math.max(6, lineWidth * 3)]);
      ctx.moveTo(0, horizonY);
      ctx.lineTo(w, horizonY);
      ctx.strokeStyle = "rgba(255, 90, 28, 0.9)";
      ctx.lineWidth = lineWidth;
      ctx.stroke();
      ctx.restore();
    }

    const url = exportCanvas.toDataURL("image/png");
    const link = document.createElement("a");
    link.href = url;
    link.download = `road-damage-detection-${Date.now()}.png`;
    link.click();
  }, [roadRoiFilter, roiTopPercent]);

  const updateRoiFromClientY = useCallback(
    (clientY: number) => {
      const stage = stageRef.current;
      if (!stage) return;
      const rect = stage.getBoundingClientRect();
      if (rect.height <= 0) return;

      const rawPercent = ((clientY - rect.top) / rect.height) * 100;
      const clamped = Math.max(
        MIN_ROI_PERCENT,
        Math.min(MAX_ROI_PERCENT, Math.round(rawPercent))
      );
      onRoiTopPercentChange(clamped);
    },
    [onRoiTopPercentChange]
  );

  const handleHorizonPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setIsDraggingHorizon(true);
    updateRoiFromClientY(e.clientY);
  };

  const handleHorizonPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDraggingHorizon) return;
    e.preventDefault();
    updateRoiFromClientY(e.clientY);
  };

  const handleHorizonPointerEnd = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDraggingHorizon) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setIsDraggingHorizon(false);
  };

  const handleHorizonKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 5 : 1;
    let next = roiTopPercent;
    if (e.key === "ArrowUp") {
      next = Math.max(MIN_ROI_PERCENT, roiTopPercent - step);
    } else if (e.key === "ArrowDown") {
      next = Math.min(MAX_ROI_PERCENT, roiTopPercent + step);
    } else if (e.key === "Home") {
      next = MIN_ROI_PERCENT;
    } else if (e.key === "End") {
      next = MAX_ROI_PERCENT;
    } else {
      return;
    }
    e.preventDefault();
    onRoiTopPercentChange(next);
  };

  return (
    <div className="panel overflow-hidden p-4 sm:p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-base font-semibold text-ink">
              Detection Result
            </h2>
            <span className="rounded-lg bg-navy px-2.5 py-0.5 text-xs font-semibold text-white">
              {detections.length}{" "}
              {detections.length === 1 ? "object" : "objects"}
            </span>
            {typeof inferenceMs === "number" && (
              <span className="rounded-lg bg-white px-2.5 py-0.5 font-mono text-xs font-semibold text-ink">
                {inferenceMs.toFixed(0)} ms
              </span>
            )}
            {roadRoiFilter && filteredByRoi > 0 && (
              <span className="rounded-lg bg-white px-2.5 py-0.5 text-xs font-medium text-muted">
                {filteredByRoi} ignored above {roiTopPercent}%
              </span>
            )}
          </div>
          {imageMeta && (
            <p className="mt-1 inline-flex items-center gap-2 text-xs text-muted">
              <ShieldCheck
                className="h-3.5 w-3.5 text-navy"
                aria-hidden="true"
              />
              Verified {imageMeta.detectedFormat} • {imageMeta.width}×
              {imageMeta.height} px • {formatBytes(imageMeta.sizeBytes)}
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onReset}
            className="ui-button inline-flex min-h-[44px] items-center gap-2 rounded-lg bg-white px-4 py-2 text-xs font-semibold text-ink hover:bg-background"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Reset
          </button>
          <button
            type="button"
            onClick={handleDownload}
            className="ui-button inline-flex min-h-[44px] items-center gap-2 rounded-lg bg-navy px-4 py-2 text-xs font-semibold text-white hover:bg-blue"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            Download PNG
          </button>
        </div>
      </div>

      {/* Prominent Mobile (< 768px) Detection Settings Trigger right above the photo */}
      <div className="md:hidden">
        <button
          type="button"
          aria-expanded={isMobileSettingsOpen}
          aria-controls="mobile-settings-sheet"
          onClick={onOpenMobileSettings}
          className="ui-button flex min-h-[52px] w-full items-center justify-between gap-2 rounded-xl bg-white px-4 py-2 text-left "
        >
          <span className="flex min-w-0 items-center gap-2">
            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-navy text-white">
              <SlidersHorizontal className="h-4 w-4" aria-hidden="true" />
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
          <span className="shrink-0 rounded-lg bg-navy px-4 py-1.5 text-xs font-semibold text-white">
            Tune
          </span>
        </button>
      </div>

      {/* Image stage with interactive draggable Road ROI Horizon overlay */}
      <div className="flex items-center justify-center overflow-hidden rounded-xl bg-navy p-2 select-none">
        <div ref={stageRef} className="relative inline-flex max-w-full">
          <canvas
            ref={canvasRef}
            role="img"
            aria-label={`Annotated road surface image with ${detections.length} detected damages`}
            className="block max-h-[520px] w-auto max-w-full rounded-xl"
          />

          {roadRoiFilter && (
            <>
              {/* Ignored upper sky/horizon mask */}
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-x-0 top-0 rounded-t-xl bg-ink/32 transition-colors"
                style={{ height: `${roiTopPercent}%` }}
              />

              {/* Interactive 44px-tall drag rail & handle */}
              <div
                role="slider"
                tabIndex={0}
                aria-label="Road horizon cutoff percentage"
                aria-valuemin={MIN_ROI_PERCENT}
                aria-valuemax={MAX_ROI_PERCENT}
                aria-valuenow={roiTopPercent}
                aria-valuetext={`Ignore top ${roiTopPercent}% of photo`}
                onPointerDown={handleHorizonPointerDown}
                onPointerMove={handleHorizonPointerMove}
                onPointerUp={handleHorizonPointerEnd}
                onPointerCancel={handleHorizonPointerEnd}
                onKeyDown={handleHorizonKeyDown}
                style={{ top: `${roiTopPercent}%` }}
                className="group absolute inset-x-0 z-10 flex h-11 -translate-y-1/2 touch-none cursor-ns-resize items-center"
              >
                {/* Dashed horizon line */}
                <div
                  aria-hidden="true"
                  className={`w-full border-t-2 border-dashed transition-colors ${
                    isDraggingHorizon
                      ? "border-accent"
                      : "border-background/90 group-hover:border-accent"
                  }`}
                />

                {/* Comfortable grab handle pill */}
                <div
                  aria-hidden="true"
                  className={`absolute left-3 inline-flex min-h-[30px] items-center gap-2 rounded-lg px-3 py-1 text-xs font-semibold transition-colors ${
                    isDraggingHorizon
                      ? "bg-accent text-navy"
                      : "bg-ink/90 text-background group-hover:bg-accent group-hover:text-navy"
                  }`}
                >
                  <GripHorizontal className="h-3.5 w-3.5" />
                  <span>Horizon {roiTopPercent}% • Drag</span>
                </div>
              </div>
            </>
          )}
        </div>
      </div>

      {detections.length > 0 && (
        <div className="rounded-lg border border-line bg-white p-4">
          <h3 className="mb-3 text-xs font-semibold text-muted">
            Detected Instances ({detections.length})
          </h3>
          <div className="max-h-44 space-y-2 overflow-y-auto pr-1">
            {detections.map((det, idx) => (
              <div
                key={det.id}
                className="flex items-center justify-between gap-3 rounded-xl bg-background px-4 py-2 text-xs"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    aria-hidden="true"
                    className="h-2.5 w-2.5 shrink-0 rounded-full"
                    style={{ backgroundColor: det.color }}
                  />
                  <span className="font-semibold text-ink">
                    #{idx + 1} {det.label}
                  </span>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <div className="h-1.5 w-12 sm:w-20 overflow-hidden rounded-lg bg-surface">
                    <div
                      className="h-full rounded-lg"
                      style={{
                        width: `${Math.round(det.confidence * 100)}%`,
                        backgroundColor: det.color,
                      }}
                    />
                  </div>
                  <span className="w-11 text-right font-mono font-semibold text-ink">
                    {(det.confidence * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
