"use client";

import { useEffect, useRef } from "react";
import { Download } from "lucide-react";
import type { Detection } from "@/lib/yoloOnnx";

interface DetectionCanvasProps {
  image: HTMLImageElement;
  detections: Detection[];
  title: string;
  subtitle?: string;
  inferenceMs?: number | null;
  filenamePrefix?: string;
}

export function DetectionCanvas({
  image,
  detections,
  title,
  subtitle,
  inferenceMs,
  filenamePrefix = "road-damage-result",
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

    const lineWidth = Math.max(2, Math.round(Math.min(w, h) / 240));
    const fontSize = Math.max(13, Math.round(Math.min(w, h) / 42));
    ctx.font = `700 ${fontSize}px ui-sans-serif, system-ui, sans-serif`;

    for (const det of detections) {
      const { x1, y1, width, height } = det.box;

      // Bounding box
      ctx.strokeStyle = det.color;
      ctx.lineWidth = lineWidth;
      ctx.strokeRect(x1, y1, width, height);

      // Subtle translucent fill
      ctx.fillStyle = `${det.color}22`;
      ctx.fillRect(x1, y1, width, height);

      // Label badge
      const text = `${det.code} ${(det.confidence * 100).toFixed(1)}%`;
      const textMetrics = ctx.measureText(text);
      const padX = 8;
      const padY = 4;
      const badgeW = textMetrics.width + padX * 2;
      const badgeH = fontSize + padY * 2;
      const badgeY = y1 - badgeH >= 0 ? y1 - badgeH : y1;

      ctx.fillStyle = det.color;
      ctx.fillRect(x1, badgeY, badgeW, badgeH);

      ctx.fillStyle = "#ffffff";
      ctx.textBaseline = "top";
      ctx.fillText(text, x1 + padX, badgeY + padY);
    }
  }, [image, detections]);

  const handleDownload = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const url = canvas.toDataURL("image/png");
    const link = document.createElement("a");
    link.href = url;
    link.download = `${filenamePrefix}-${Date.now()}.png`;
    link.click();
  };

  return (
    <div className="flex flex-col overflow-hidden rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 dark:border-slate-800 px-4 py-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            {title}
          </h3>
          {subtitle && (
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {subtitle}
            </p>
          )}
        </div>

        <div className="flex items-center gap-2">
          <span className="rounded-full bg-slate-100 dark:bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-700 dark:text-slate-300">
            {detections.length} deteksi
          </span>
          {typeof inferenceMs === "number" && (
            <span className="rounded-full bg-blue-500/10 px-2.5 py-1 text-xs font-medium text-blue-600 dark:text-blue-400">
              {inferenceMs.toFixed(0)} ms
            </span>
          )}
          <button
            type="button"
            onClick={handleDownload}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-700 px-2.5 py-1 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
            title="Download gambar hasil anotasi"
          >
            <Download className="h-3.5 w-3.5" />
            Unduh
          </button>
        </div>
      </div>

      <div className="relative flex items-center justify-center bg-slate-950/95 p-2">
        <canvas
          ref={canvasRef}
          className="max-h-[520px] w-auto max-w-full rounded-lg object-contain"
        />
      </div>
    </div>
  );
}
