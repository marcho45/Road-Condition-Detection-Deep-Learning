"use client";

import { Activity, BarChart3, CheckCircle2, Layers } from "lucide-react";
import { PAPER_EVALUATION, RDD_CLASSES } from "@/lib/labels";
import type { InferenceResult } from "@/lib/yoloOnnx";

interface MetricsPanelProps {
  finetunedResult: InferenceResult | null;
  baselineResult: InferenceResult | null;
}

export function MetricsPanel({
  finetunedResult,
  baselineResult,
}: MetricsPanelProps) {
  const activeDetections = finetunedResult?.detections ?? [];

  const countsByCode = RDD_CLASSES.map((cls) => ({
    ...cls,
    count: activeDetections.filter((d) => d.code === cls.code).length,
  }));

  return (
    <div className="space-y-4">
      {/* Per-class live summary */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 shadow-sm">
        <div className="mb-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-blue-600 dark:text-blue-400" />
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Ringkasan Deteksi Kerusakan (Fine-Tuned)
            </h2>
          </div>
          <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Total: {activeDetections.length} objek
          </span>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          {countsByCode.map((cls) => (
            <div
              key={cls.code}
              className={`rounded-xl border p-3 ${cls.bgClass} ${cls.borderClass}`}
            >
              <div className="flex items-center justify-between">
                <span className={`text-xs font-bold ${cls.textClass}`}>
                  {cls.code}
                </span>
                <span className="text-lg font-bold text-slate-900 dark:text-slate-100">
                  {cls.count}
                </span>
              </div>
              <p className="mt-1 text-xs font-medium text-slate-700 dark:text-slate-300">
                {cls.nameId}
              </p>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                {cls.name}
              </p>
            </div>
          ))}
        </div>

        {/* Detection list */}
        {activeDetections.length > 0 && (
          <div className="mt-4 border-t border-slate-200 dark:border-slate-800 pt-4">
            <h3 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Detail Confidence Score
            </h3>
            <div className="max-h-52 space-y-2 overflow-y-auto pr-1">
              {activeDetections.map((det, idx) => (
                <div
                  key={det.id}
                  className="flex items-center justify-between gap-3 rounded-lg bg-slate-50 dark:bg-slate-800/60 px-3 py-2 text-xs"
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className="h-2.5 w-2.5 shrink-0 rounded-full"
                      style={{ backgroundColor: det.color }}
                    />
                    <span className="font-semibold text-slate-800 dark:text-slate-100 truncate">
                      #{idx + 1} {det.label}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <div className="h-1.5 w-20 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700">
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${Math.round(det.confidence * 100)}%`,
                          backgroundColor: det.color,
                        }}
                      />
                    </div>
                    <span className="w-11 text-right font-mono font-semibold text-slate-700 dark:text-slate-200">
                      {(det.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {baselineResult && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/40 px-3.5 py-2.5 text-xs text-slate-600 dark:text-slate-300">
            <span className="inline-flex items-center gap-1.5 font-medium">
              <Layers className="h-3.5 w-3.5 text-slate-500" />
              Perbandingan Jumlah Deteksi:
            </span>
            <span>
              Baseline: <strong>{baselineResult.detections.length}</strong> (
              {baselineResult.inferenceMs.toFixed(0)} ms) • Fine-Tuned:{" "}
              <strong>{activeDetections.length}</strong> (
              {finetunedResult?.inferenceMs.toFixed(0) ?? "-"} ms)
            </span>
          </div>
        )}
      </div>

      {/* Paper evaluation metrics */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 shadow-sm">
        <div className="mb-3 flex items-center gap-2">
          <BarChart3 className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Spesifikasi &amp; Evaluasi Model (Test Set RDD2022)
          </h2>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          <div className="rounded-xl bg-slate-50 dark:bg-slate-800/60 p-3">
            <p className="text-[11px] text-slate-500 dark:text-slate-400">Model</p>
            <p className="mt-0.5 text-xs font-bold text-slate-900 dark:text-slate-100">
              {PAPER_EVALUATION.architecture}
            </p>
          </div>
          <div className="rounded-xl bg-slate-50 dark:bg-slate-800/60 p-3">
            <p className="text-[11px] text-slate-500 dark:text-slate-400">Dataset</p>
            <p className="mt-0.5 text-xs font-bold text-slate-900 dark:text-slate-100">
              {PAPER_EVALUATION.dataset}
            </p>
          </div>
          <div className="rounded-xl bg-slate-50 dark:bg-slate-800/60 p-3">
            <p className="text-[11px] text-slate-500 dark:text-slate-400">Input</p>
            <p className="mt-0.5 text-xs font-bold text-slate-900 dark:text-slate-100">
              {PAPER_EVALUATION.inputSize}
            </p>
          </div>
          <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/20 p-3">
            <p className="text-[11px] text-emerald-700 dark:text-emerald-400">mAP@50</p>
            <p className="mt-0.5 text-sm font-bold text-emerald-700 dark:text-emerald-300">
              {PAPER_EVALUATION.mAP50}
            </p>
          </div>
          <div className="rounded-xl bg-blue-500/10 border border-blue-500/20 p-3">
            <p className="text-[11px] text-blue-700 dark:text-blue-400">mAP@50–95</p>
            <p className="mt-0.5 text-sm font-bold text-blue-700 dark:text-blue-300">
              {PAPER_EVALUATION.mAP5095}
            </p>
          </div>
          <div className="rounded-xl bg-slate-50 dark:bg-slate-800/60 p-3">
            <p className="text-[11px] text-slate-500 dark:text-slate-400">Runtime</p>
            <p className="mt-0.5 inline-flex items-center gap-1 text-xs font-bold text-slate-900 dark:text-slate-100">
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500 shrink-0" />
              ONNX Web
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
