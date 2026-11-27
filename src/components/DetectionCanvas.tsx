"use client";

import { useEffect, useRef } from "react";
import { Download, RotateCcw, ShieldCheck } from "lucide-react";
import { ROAD_ROI_TOP_RATIO, type Detection } from "@/lib/yoloOnnx";
import { formatBytes } from "@/lib/fileValidator";

interface DetectionCanvasProps {
  image: HTMLImageElement;
  detections: Detection[];
  inferenceMs?: number | null;
  roadRoiFilter: boolean;
  filteredByRoi?: number;
  imageMeta?: {
    width: number;
    height: number;
    sizeBytes: number;
    detectedFormat: string;
  };
  onReset: () => void;
  downloadTriggerRef?: React.MutableRefObject<(() => void) | null>;
}

export function DetectionCanvas({
  image,
  detections,
  inferenceMs,
  roadRoiFilter,
  filteredByRoi = 0,
  imageMeta,
  onReset,
  downloadTriggerRef,
}: DetectionCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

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

    // Subtle Road ROI horizon guide at 35% image height when enabled
    if (roadRoiFilter) {
      const horizonY = Math.round(h * ROAD_ROI_TOP_RATIO);
      ctx.save();
      ctx.fillStyle = "rgba(31, 38, 18, 0.14)";
      ctx.fillRect(0, 0, w, horizonY);

      ctx.beginPath();
      ctx.setLineDash([Math.max(8, lineWidth * 4), Math.max(6, lineWidth * 3)]);
      ctx.moveTo(0, horizonY);
      ctx.lineTo(w, horizonY);
      ctx.strokeStyle = "rgba(243, 246, 244, 0.85)";
      ctx.lineWidth = Math.max(1.5, lineWidth * 0.75);
      ctx.stroke();

      const roiFontSize = Math.max(11, Math.round(fontSize * 0.78));
      ctx.font = `600 ${roiFontSize}px ui-sans-serif, system-ui, sans-serif`;
      const roiLabel = "Road ROI Horizon (35%)";
      const labelMetrics = ctx.measureText(roiLabel);
      const pillPadX = 10;
      const pillPadY = 4;
      const pillW = labelMetrics.width + pillPadX * 2;
      const pillH = roiFontSize + pillPadY * 2;
      const pillX = 12;
      const pillY = Math.max(8, horizonY - pillH - 8);

      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(31, 38, 18, 0.72)";
      ctx.beginPath();
      ctx.roundRect(pillX, pillY, pillW, pillH, 999);
      ctx.fill();

      ctx.fillStyle = "#F3F6F4";
      ctx.textBaseline = "top";
      ctx.fillText(roiLabel, pillX + pillPadX, pillY + pillPadY);
      ctx.restore();
    }

    ctx.font = `700 ${fontSize}px ui-sans-serif, system-ui, sans-serif`;

    for (const det of detections) {
      const { x1, y1, width, height } = det.box;

      // High-contrast bounding box
      ctx.strokeStyle = det.color;
      ctx.lineWidth = lineWidth;
      ctx.strokeRect(x1, y1, width, height);

      // Subtle translucent highlight fill
      ctx.fillStyle = `${det.color}24`;
      ctx.fillRect(x1, y1, width, height);

      // Crisp label tag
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
  }, [image, detections, roadRoiFilter]);

  const handleDownload = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const url = canvas.toDataURL("image/png");
    const link = document.createElement("a");
    link.href = url;
    link.download = `road-damage-detection-${Date.now()}.png`;
    link.click();
  };

  useEffect(() => {
    if (downloadTriggerRef) {
      downloadTriggerRef.current = handleDownload;
    }
    return () => {
      if (downloadTriggerRef) {
        downloadTriggerRef.current = null;
      }
    };
  });

  return (
    <div className="bento-fade-in overflow-hidden rounded-3xl bg-[#E7ECE8] p-4 sm:p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-base font-bold text-[#1F2612]">
              Detection Result
            </h3>
            <span className="rounded-full bg-[#5B6E28] px-2.5 py-0.5 text-[11px] font-semibold text-white">
              {detections.length}{" "}
              {detections.length === 1 ? "object" : "objects"}
            </span>
            {typeof inferenceMs === "number" && (
              <span className="rounded-full bg-white px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[#1F2612]">
                {inferenceMs.toFixed(0)} ms
              </span>
            )}
            {roadRoiFilter && filteredByRoi > 0 && (
              <span className="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-medium text-[#5F6854]">
                {filteredByRoi} filtered above horizon
              </span>
            )}
          </div>
          {imageMeta && (
            <p className="mt-1 inline-flex items-center gap-1.5 text-xs text-[#5F6854]">
              <ShieldCheck className="h-3.5 w-3.5 text-[#5B6E28]" />
              Verified {imageMeta.detectedFormat} • {imageMeta.width}×
              {imageMeta.height} px • {formatBytes(imageMeta.sizeBytes)}
            </p>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onReset}
            className="bento-btn inline-flex items-center gap-1.5 rounded-full bg-white px-4 py-2 text-xs font-semibold text-[#1F2612] hover:bg-[#F3F6F4]"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </button>
          <button
            type="button"
            onClick={handleDownload}
            className="bento-btn inline-flex items-center gap-1.5 rounded-full bg-[#FF5A1C] px-4 py-2 text-xs font-semibold text-white hover:opacity-95"
          >
            <Download className="h-3.5 w-3.5" />
            Download PNG
          </button>
        </div>
      </div>

      <div className="relative flex items-center justify-center overflow-hidden rounded-2xl bg-[#1F2612] p-2">
        <canvas
          ref={canvasRef}
          aria-label="Annotated road damage detection canvas"
          className="max-h-[520px] w-auto max-w-full rounded-xl object-contain"
        />
      </div>

      {detections.length > 0 && (
        <div className="rounded-2xl bg-white p-4">
          <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-[#5F6854]">
            Detected Instances ({detections.length})
          </p>
          <div className="max-h-44 space-y-2 overflow-y-auto pr-1">
            {detections.map((det, idx) => (
              <div
                key={det.id}
                className="flex items-center justify-between gap-3 rounded-xl bg-[#F3F6F4] px-3.5 py-2 text-xs"
              >
                <div className="flex items-center gap-2.5 min-w-0">
                  <span
                    className="h-2.5 w-2.5 shrink-0 rounded-full"
                    style={{ backgroundColor: det.color }}
                  />
                  <span className="font-semibold text-[#1F2612] truncate">
                    #{idx + 1} {det.label}
                  </span>
                </div>
                <div className="flex items-center gap-2.5 shrink-0">
                  <div className="h-1.5 w-20 overflow-hidden rounded-full bg-[#E7ECE8]">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${Math.round(det.confidence * 100)}%`,
                        backgroundColor: det.color,
                      }}
                    />
                  </div>
                  <span className="w-11 text-right font-mono font-bold text-[#1F2612]">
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
