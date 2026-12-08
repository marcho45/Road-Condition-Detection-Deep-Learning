"use client";

import { ScanLine } from "lucide-react";
import type { ModelProgress } from "@/lib/yoloOnnx";

interface ScanningPreviewProps {
  previewUrl: string;
  progress: ModelProgress | null;
}

export function ScanningPreview({ previewUrl, progress }: ScanningPreviewProps) {
  const phase = progress?.phase ?? "inferring";
  const pct = progress?.percent ?? 100;

  let statusLabel = "Scanning asphalt surface with YOLOv8n...";
  if (phase === "downloading") {
    const loaded = progress?.loadedMb?.toFixed(1) ?? "0.0";
    const total = progress?.totalMb?.toFixed(1) ?? "12.2";
    statusLabel = `Loading best.onnx model (${loaded} / ${total} MB)...`;
  } else if (phase === "compiling") {
    statusLabel = "Initializing WebAssembly neural graph...";
  }

  return (
    <div className="panel overflow-hidden p-4 sm:p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-navy text-white">
            <ScanLine className="h-4 w-4" aria-hidden="true" />
          </span>
          <div>
            <h2 className="text-sm font-semibold text-ink">{statusLabel}</h2>
            <p className="text-xs text-muted">
              100% client-side execution • Subsequent scans run instantaneously
            </p>
          </div>
        </div>

        <span className="rounded-lg bg-white px-3 py-1 font-mono text-xs font-semibold text-ink">
          {phase === "downloading" ? `${pct}%` : "Active"}
        </span>
      </div>

      {/* Smooth non-blocking progress bar */}
      <div
        role="progressbar"
        aria-label="Model loading and inference progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
        className="h-2 w-full overflow-hidden rounded-lg bg-surface"
      >
        <div
          className="h-full rounded-lg bg-blue origin-left transition-transform duration-200"
          style={{ transform: `scaleX(${Math.max(12, pct) / 100})` }}
        />
      </div>

      {/* Photo preview with thin moving scanline overlay */}
      <div className="relative flex items-center justify-center overflow-hidden rounded-xl bg-ink p-2">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={previewUrl}
          alt="Road surface currently being analyzed"
          className="max-h-[500px] w-auto max-w-full rounded-xl object-contain opacity-85"
        />

        <div className="scanline-track" aria-hidden="true">
          <div className="scanline-bar">
            <div className="scanline-beam" />
          </div>
        </div>
      </div>
    </div>
  );
}
