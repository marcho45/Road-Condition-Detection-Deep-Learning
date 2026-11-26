"use client";

import { useRef, useState } from "react";
import { Upload, ShieldCheck, AlertCircle, Image as ImageIcon } from "lucide-react";
import {
  MAX_FILE_SIZE_BYTES,
  MAX_IMAGE_DIMENSION,
  validateImageFile,
  type ValidatedImage,
} from "@/lib/fileValidator";

interface UploadZoneProps {
  onImageReady: (validated: ValidatedImage) => void;
  disabled?: boolean;
}

export function UploadZone({ onImageReady, disabled }: UploadZoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isValidating, setIsValidating] = useState(false);

  const handleFile = async (file: File | undefined) => {
    if (!file) return;
    setError(null);
    setIsValidating(true);

    const result = await validateImageFile(file);
    setIsValidating(false);

    if (!result.ok) {
      setError(result.error);
      return;
    }

    onImageReady(result.data);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled) return;
    handleFile(e.dataTransfer.files?.[0]);
  };

  const maxMb = (MAX_FILE_SIZE_BYTES / (1024 * 1024)).toFixed(0);

  return (
    <div className="space-y-3">
      <div
        role="button"
        tabIndex={0}
        onClick={() => !disabled && inputRef.current?.click()}
        onKeyDown={(e) => {
          if (!disabled && (e.key === "Enter" || e.key === " ")) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={`group relative flex flex-col items-center justify-center rounded-2xl border-2 border-dashed p-8 text-center transition-all cursor-pointer ${
          isDragging
            ? "border-blue-500 bg-blue-500/10"
            : "border-slate-300 dark:border-slate-700 hover:border-blue-400 dark:hover:border-blue-500 bg-slate-50/70 dark:bg-slate-900/50"
        } ${disabled ? "opacity-60 pointer-events-none" : ""}`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          className="hidden"
          onChange={(e) => {
            handleFile(e.target.files?.[0]);
            e.target.value = "";
          }}
        />

        <div className="mb-3 flex h-14 w-14 items-center justify-center rounded-2xl bg-blue-500/10 text-blue-600 dark:text-blue-400 transition-transform group-hover:scale-105">
          {isValidating ? (
            <ImageIcon className="h-7 w-7 animate-pulse" />
          ) : (
            <Upload className="h-7 w-7" />
          )}
        </div>

        <p className="text-base font-semibold text-slate-900 dark:text-slate-100">
          {isValidating
            ? "Memvalidasi keamanan file..."
            : "Tarik & lepas foto jalan di sini, atau klik untuk memilih"}
        </p>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Format JPG, PNG, atau WebP • Maksimal {maxMb} MB • Resolusi maks.{" "}
          {MAX_IMAGE_DIMENSION}×{MAX_IMAGE_DIMENSION} px
        </p>

        <div className="mt-4 flex flex-wrap items-center justify-center gap-2 text-xs text-emerald-700 dark:text-emerald-400">
          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-3 py-1 font-medium border border-emerald-500/20">
            <ShieldCheck className="h-3.5 w-3.5" />
            100% Client-Side (Zero Server Upload)
          </span>
          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-3 py-1 font-medium border border-emerald-500/20">
            Magic Bytes &amp; Size Check Aktif
          </span>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-red-500/30 bg-red-500/10 p-3.5 text-sm text-red-700 dark:text-red-300"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}
