"use client";

import {
  BarChart3,
  CheckCircle2,
  Cpu,
  Database,
  Layers,
  Sparkles,
} from "lucide-react";
import { MODEL_PATH, PAPER_EVALUATION, RDD_CLASSES } from "@/lib/labels";
import type { InferenceResult } from "@/lib/yoloOnnx";

interface MetricsPanelProps {
  result: InferenceResult | null;
}

export function MetricsPanel({ result }: MetricsPanelProps) {
  const detections = result?.detections ?? [];

  return (
    <div className="bento-fade-in space-y-4">
      {/* Overall Validation Performance Card */}
      <div className="rounded-3xl bg-[#E7ECE8] p-5 sm:p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-10 w-10 items-center justify-center rounded-full bg-white text-[#5B6E28]">
              <BarChart3 className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <h2 className="text-base font-bold text-[#1F2612]">
                Model Evaluation Summary (RDD2022)
              </h2>
              <p className="text-xs text-[#5F6854]">
                {PAPER_EVALUATION.architecture} • Test mAP@50{" "}
                {PAPER_EVALUATION.testSummary.mAP50} • Optimal F1{" "}
                {PAPER_EVALUATION.testSummary.optimalF1} (conf={" "}
                {PAPER_EVALUATION.testSummary.optimalConf})
              </p>
            </div>
          </div>

          <span className="inline-flex items-center gap-1.5 rounded-full bg-[#5B6E28] px-3.5 py-1.5 text-xs font-semibold text-[#F3F6F4]">
            <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
            {PAPER_EVALUATION.valInstances} Val Instances
          </span>
        </div>

        {/* 5 Overall Metrics */}
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
          <div className="rounded-2xl bg-[#7E8E36] p-4">
            <p className="text-[11px] font-bold text-[#141A0B]">mAP@50</p>
            <p className="mt-1 text-2xl font-bold tracking-tight text-white">
              {PAPER_EVALUATION.overall.mAP50}
            </p>
          </div>
          <div className="rounded-2xl bg-[#5B6E28] p-4 text-[#F3F6F4]">
            <p className="text-[11px] font-semibold">mAP@50–95</p>
            <p className="mt-1 text-2xl font-bold tracking-tight text-white">
              {PAPER_EVALUATION.overall.mAP5095}
            </p>
          </div>
          <div className="rounded-2xl bg-white p-4">
            <p className="text-[11px] font-medium text-[#5F6854]">Precision</p>
            <p className="mt-1 text-2xl font-bold tracking-tight text-[#1F2612]">
              {PAPER_EVALUATION.overall.precision}
            </p>
          </div>
          <div className="rounded-2xl bg-white p-4">
            <p className="text-[11px] font-medium text-[#5F6854]">Recall</p>
            <p className="mt-1 text-2xl font-bold tracking-tight text-[#1F2612]">
              {PAPER_EVALUATION.overall.recall}
            </p>
          </div>
          <div className="col-span-2 sm:col-span-1 rounded-2xl bg-white p-4">
            <p className="text-[11px] font-medium text-[#5F6854]">F1-Score</p>
            <p className="mt-1 text-2xl font-bold tracking-tight text-[#1F2612]">
              {PAPER_EVALUATION.overall.f1Score}
            </p>
          </div>
        </div>

        {/* Training & Model Specification Strip */}
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-2xl bg-white p-3.5">
            <div className="flex items-center gap-1.5 text-[#5F6854]">
              <Cpu className="h-3.5 w-3.5 text-[#5B6E28]" aria-hidden="true" />
              <span className="text-[11px] font-medium">Model Size</span>
            </div>
            <p className="mt-1 text-xs font-bold text-[#1F2612]">
              {PAPER_EVALUATION.parameters} • {PAPER_EVALUATION.flops}
            </p>
          </div>

          <div className="rounded-2xl bg-white p-3.5">
            <div className="flex items-center gap-1.5 text-[#5F6854]">
              <Database className="h-3.5 w-3.5 text-[#5B6E28]" aria-hidden="true" />
              <span className="text-[11px] font-medium">Dataset Split</span>
            </div>
            <p className="mt-1 text-xs font-bold text-[#1F2612]">
              {PAPER_EVALUATION.trainImages} train / {PAPER_EVALUATION.valImages}{" "}
              val
            </p>
          </div>

          <div className="rounded-2xl bg-white p-3.5">
            <div className="flex items-center gap-1.5 text-[#5F6854]">
              <Layers className="h-3.5 w-3.5 text-[#5B6E28]" aria-hidden="true" />
              <span className="text-[11px] font-medium">Training Setup</span>
            </div>
            <p className="mt-1 text-xs font-bold text-[#1F2612]">
              {PAPER_EVALUATION.epochs} • imgsz=640 • {PAPER_EVALUATION.optimizer}
            </p>
          </div>

          <div className="rounded-2xl bg-white p-3.5">
            <div className="flex items-center gap-1.5 text-[#5F6854]">
              <Sparkles className="h-3.5 w-3.5 text-[#5B6E28]" aria-hidden="true" />
              <span className="text-[11px] font-medium">ONNX Artifact</span>
            </div>
            <p className="mt-1 truncate font-mono text-[11px] font-bold text-[#1F2612]">
              public{MODEL_PATH}
            </p>
          </div>
        </div>
      </div>

      {/* Per-Class Validation Breakdown Table */}
      <div className="rounded-3xl bg-[#E7ECE8] p-5 sm:p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-[#1F2612]">
              Per-Class Validation Metrics
            </h3>
            <p className="text-xs text-[#5F6854]">
              Breakdown across all 4 RDD2022 target road damage categories
            </p>
          </div>
          {result && (
            <span className="rounded-full bg-[#FF5A1C] px-3 py-1 text-[11px] font-bold text-[#1F2612]">
              Active Photo: {detections.length} detected •{" "}
              {result.inferenceMs.toFixed(0)} ms
            </span>
          )}
        </div>

        <div className="overflow-x-auto rounded-2xl bg-white">
          <table className="w-full min-w-[520px] text-left text-xs">
            <caption className="sr-only">
              Per-Class Validation Metrics across RDD2022 road damage categories
            </caption>
            <thead>
              <tr className="border-b border-[#E7ECE8] text-[#5F6854]">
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
            <tbody className="divide-y divide-[#F3F6F4]">
              {RDD_CLASSES.map((cls) => (
                <tr
                  key={cls.code}
                  className="transition-colors hover:bg-[#F3F6F4]/70"
                >
                  <th scope="row" className="px-4 py-3 font-normal">
                    <div className="flex items-center gap-2.5">
                      <span
                        aria-hidden="true"
                        className="h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{ backgroundColor: cls.color }}
                      />
                      <span className="font-mono font-bold text-[#1F2612]">
                        {cls.code}
                      </span>
                      <span className="font-medium text-[#1F2612]">
                        {cls.name}
                      </span>
                    </div>
                  </th>
                  <td className="px-4 py-3 text-right font-mono text-[#5F6854]">
                    {cls.metrics.instances.toLocaleString("en-US")}
                  </td>
                  <td className="px-4 py-3 text-right font-mono font-semibold text-[#1F2612]">
                    {cls.metrics.precision}
                  </td>
                  <td className="px-4 py-3 text-right font-mono font-semibold text-[#1F2612]">
                    {cls.metrics.recall}
                  </td>
                  <td className="px-4 py-3 text-right font-mono font-bold text-[#5B6E28]">
                    {cls.metrics.map50}
                  </td>
                  <td className="px-4 py-3 text-right font-mono font-semibold text-[#1F2612]">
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
