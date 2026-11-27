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
    <div className="bento-fade-in overflow-hidden rounded-3xl bg-[#E7ECE8] p-4 sm:p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <span className="flex h-8 w-8 items-center justify-center rounded-full bg-[#5B6E28] text-white">
            <ScanLine className="h-4 w-4" aria-hidden="true" />
          </span>
          <div>
            <h2 className="text-sm font-bold text-[#1F2612]">{statusLabel}</h2>
            <p className="text-[11px] text-[#5F6854]">
              100% client-side execution • Subsequent scans run instantaneously
            </p>
          </div>
        </div>

        <span className="rounded-full bg-white px-3 py-1 font-mono text-xs font-bold text-[#1F2612]">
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
        className="h-2 w-full overflow-hidden rounded-full bg-white"
      >
        <div
          className="h-full rounded-full bg-[#FF5A1C] transition-[width] duration-200 ease-out"
          style={{ width: `${Math.max(12, pct)}%` }}
        />
      </div>

      {/* Photo preview with thin moving scanline overlay */}
      <div className="relative flex items-center justify-center overflow-hidden rounded-2xl bg-[#1F2612] p-2">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={previewUrl}
          alt="Road surface currently being analyzed"
          className="max-h-[500px] w-auto max-w-full rounded-xl object-contain opacity-85"
        />

        <div className="bento-scanline-track" aria-hidden="true">
          <div className="bento-scanline-bar">
            <div className="bento-scanline-beam" />
            <div className="h-14 w-full bg-gradient-to-b from-[#FF5A1C]/18 to-transparent" />
          </div>
        </div>
      </div>
    </div>
  );
}
