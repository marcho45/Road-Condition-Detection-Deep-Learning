"use client";

import {
  BarChart3,
  CheckCircle2,
  Cpu,
  Database,
  Layers,
  FileBox,
} from "lucide-react";
import { MODEL_PATH, PAPER_EVALUATION, RDD_CLASSES } from "@/lib/labels";
import type { InferenceResult } from "@/lib/yoloOnnx";

interface MetricsPanelProps {
  result: InferenceResult | null;
}

export function MetricsPanel({ result }: MetricsPanelProps) {
  const detections = result?.detections ?? [];

  return (
    <div className="space-y-4">
      {/* Overall Validation Performance Card */}
      <div className="panel p-4 sm:p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-white text-navy">
              <BarChart3 className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-ink">
                Model Evaluation Summary (RDD2022)
              </h2>
              <p className="text-xs text-muted">
                {PAPER_EVALUATION.architecture} • Test mAP@50{" "}
                {PAPER_EVALUATION.testSummary.mAP50} • Optimal F1{" "}
                {PAPER_EVALUATION.testSummary.optimalF1} (conf={" "}
                {PAPER_EVALUATION.testSummary.optimalConf})
              </p>
            </div>
          </div>

          <span className="inline-flex items-center gap-2 rounded-lg bg-navy px-4 py-1.5 text-xs font-semibold text-background">
            <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
            {PAPER_EVALUATION.valInstances} Val Instances
          </span>
        </div>

        {/* 5 Overall Metrics */}
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-5">
          <div className="rounded-xl bg-navy p-4">
            <p className="text-xs font-semibold text-white">mAP@50</p>
            <p className="mt-1 text-2xl font-semibold tabular-nums text-white">
              {PAPER_EVALUATION.overall.mAP50}
            </p>
          </div>
          <div className="rounded-xl bg-navy p-4 text-background">
            <p className="text-xs font-semibold">mAP@50–95</p>
            <p className="mt-1 text-2xl font-semibold tabular-nums text-white">
              {PAPER_EVALUATION.overall.mAP5095}
            </p>
          </div>
          <div className="rounded-lg border border-line bg-background p-4">
            <p className="text-xs font-medium text-muted">Precision</p>
            <p className="mt-1 text-2xl font-semibold tabular-nums text-ink">
              {PAPER_EVALUATION.overall.precision}
            </p>
          </div>
          <div className="rounded-lg border border-line bg-background p-4">
            <p className="text-xs font-medium text-muted">Recall</p>
            <p className="mt-1 text-2xl font-semibold tabular-nums text-ink">
              {PAPER_EVALUATION.overall.recall}
            </p>
          </div>
          <div className="col-span-2 sm:col-span-1 rounded-lg border border-line bg-background p-4">
            <p className="text-xs font-medium text-muted">F1-Score</p>
            <p className="mt-1 text-2xl font-semibold tabular-nums text-ink">
              {PAPER_EVALUATION.overall.f1Score}
            </p>
          </div>
        </div>

        {/* Training & Model Specification Strip */}
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-lg border border-line bg-background p-4">
            <div className="flex items-center gap-2 text-muted">
              <Cpu className="h-3.5 w-3.5 text-navy" aria-hidden="true" />
              <span className="text-xs font-medium">Model Size</span>
            </div>
            <p className="mt-1 text-xs font-semibold text-ink">
              {PAPER_EVALUATION.parameters} • {PAPER_EVALUATION.flops}
            </p>
          </div>

          <div className="rounded-lg border border-line bg-background p-4">
            <div className="flex items-center gap-2 text-muted">
              <Database className="h-3.5 w-3.5 text-navy" aria-hidden="true" />
              <span className="text-xs font-medium">Dataset Split</span>
            </div>
            <p className="mt-1 text-xs font-semibold text-ink">
              {PAPER_EVALUATION.trainImages} train / {PAPER_EVALUATION.valImages}{" "}
              val
            </p>
          </div>

          <div className="rounded-lg border border-line bg-background p-4">
            <div className="flex items-center gap-2 text-muted">
              <Layers className="h-3.5 w-3.5 text-navy" aria-hidden="true" />
              <span className="text-xs font-medium">Training Setup</span>
            </div>
            <p className="mt-1 text-xs font-semibold text-ink">
              {PAPER_EVALUATION.epochs} • imgsz=640 • {PAPER_EVALUATION.optimizer}
            </p>
          </div>

          <div className="rounded-lg border border-line bg-background p-4">
            <div className="flex items-center gap-2 text-muted">
              <FileBox className="h-3.5 w-3.5 text-navy" aria-hidden="true" />
              <span className="text-xs font-medium">ONNX Artifact</span>
            </div>
            <p className="mt-1 break-all font-mono text-xs font-semibold text-ink">
              public{MODEL_PATH}
            </p>
          </div>
        </div>
      </div>

      {/* Per-Class Validation Breakdown Table */}
      <div className="panel p-4 sm:p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-ink">
              Per-Class Validation Metrics
            </h3>
            <p className="text-xs text-muted">
              Breakdown across all 4 RDD2022 target road damage categories
            </p>
          </div>
          {result && (
            <span className="rounded-lg border border-line bg-background px-3 py-1 text-xs font-semibold text-navy">
              Active Photo: {detections.length} detected •{" "}
              {result.inferenceMs.toFixed(0)} ms
            </span>
          )}
        </div>

        <div className="overflow-x-auto rounded-lg border border-line bg-white" tabIndex={0} role="region" aria-label="Per-class validation table">
          <table className="w-full min-w-[520px] text-left text-xs">
            <caption className="sr-only">
              Per-Class Validation Metrics across RDD2022 road damage categories
            </caption>
            <thead>
              <tr className="border-b border-line bg-background text-muted">
                <th scope="col" className="px-4 py-3 font-semibold">
                  Class
                </th>
                <th scope="col" className="px-4 py-3 font-semibold text-right">
                  Instances
                </th>
                <th scope="col" className="px-4 py-3 font-semibold text-right">
                  Precision
                </th>
                <th scope="col" className="px-4 py-3 font-semibold text-right">
                  Recall
                </th>
                <th scope="col" className="px-4 py-3 font-semibold text-right">
                  mAP@50
                </th>
                <th scope="col" className="px-4 py-3 font-semibold text-right">
                  mAP@50–95
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {RDD_CLASSES.map((cls) => (
                <tr
                  key={cls.code}
                  className="transition-colors hover:bg-background/70"
                >
                  <th scope="row" className="px-4 py-3 font-normal">
                    <div className="flex items-center gap-2">
                      <span
                        aria-hidden="true"
                        className="h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{ backgroundColor: cls.color }}
                      />
                      <span className="font-mono font-semibold text-ink">
                        {cls.code}
                      </span>
                      <span className="font-medium text-ink">
                        {cls.name}
                      </span>
                    </div>
                  </th>
                  <td className="px-4 py-3 text-right font-mono text-muted">
                    {cls.metrics.instances.toLocaleString("en-US")}
                  </td>
                  <td className="px-4 py-3 text-right font-mono font-semibold text-ink">
                    {cls.metrics.precision}
                  </td>
                  <td className="px-4 py-3 text-right font-mono font-semibold text-ink">
                    {cls.metrics.recall}
                  </td>
                  <td className="px-4 py-3 text-right font-mono font-semibold text-navy">
                    {cls.metrics.map50}
                  </td>
                  <td className="px-4 py-3 text-right font-mono font-semibold text-ink">
                    {cls.metrics.map5095}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
