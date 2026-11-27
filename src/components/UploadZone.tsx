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
        aria-label="Drop a road surface photo here, or click to browse"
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
        className={`group relative flex min-h-[340px] flex-col items-center justify-center rounded-3xl border-2 border-dashed p-6 sm:p-8 text-center transition-all cursor-pointer ${
          isDragging
            ? "border-[#FF5A1C] bg-[#FF5A1C]/5"
            : "border-[#C3CCC4] bg-[#E7ECE8] hover:border-[#5B6E28]"
        } ${disabled ? "opacity-60 pointer-events-none" : ""}`}
      >
        <input
          id="road-photo-upload"
          ref={inputRef}
          type="file"
          aria-label="Upload road surface photo"
          accept="image/jpeg,image/png,image/webp"
          className="hidden"
          onChange={(e) => {
            handleFile(e.target.files?.[0]);
            e.target.value = "";
          }}
        />

        <div className="relative mb-7 flex h-16 w-16 items-center justify-center">
          <span
            aria-hidden="true"
            className="bento-ripple-ring border border-[#5B6E28]/35 bg-white/50"
          />
          <span
            aria-hidden="true"
            className="bento-ripple-ring bento-ripple-delay-1 border border-[#FF5A1C]/28 bg-[#FF5A1C]/8"
          />
          <div className="relative z-10 flex h-16 w-16 items-center justify-center rounded-full bg-white text-[#5B6E28] shadow-xs transition-transform duration-200 group-hover:scale-105">
            {isValidating ? (
              <ImageIcon className="h-7 w-7 animate-pulse text-[#FF5A1C]" aria-hidden="true" />
            ) : (
              <Upload className="h-7 w-7" aria-hidden="true" />
            )}
          </div>
        </div>

        <h2 className="text-lg font-semibold tracking-tight text-[#1F2612]">
          {isValidating
            ? "Validating file security..."
            : "Drop a road surface photo here, or click to browse"}
        </h2>
        <p className="mt-1.5 text-sm text-[#5F6854]">
          JPG, PNG, or WebP • Max {maxMb} MB • Up to {MAX_IMAGE_DIMENSION}×
          {MAX_IMAGE_DIMENSION} px
        </p>

        <span className="mt-5 inline-flex min-h-[44px] items-center gap-2 rounded-full bg-[#FF5A1C] px-6 py-2.5 text-xs font-bold text-[#1F2612] transition-opacity group-hover:opacity-95">
          <Upload className="h-4 w-4" aria-hidden="true" />
          Choose Photo
        </span>

        <div className="mt-6 flex flex-wrap items-center justify-center gap-2 text-xs text-[#1F2612]">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-white px-3.5 py-1.5 font-medium">
            <ShieldCheck className="h-3.5 w-3.5 text-[#5B6E28]" aria-hidden="true" />
            100% Client-Side (Zero Server Upload)
          </span>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-white px-3.5 py-1.5 font-medium">
            Magic Bytes &amp; Dimension Check Active
          </span>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-2xl bg-[#FF5A1C]/12 p-4 text-sm font-medium text-[#1F2612]"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#FF5A1C]" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}
