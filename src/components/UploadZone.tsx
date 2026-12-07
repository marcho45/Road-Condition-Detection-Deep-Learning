"use client";

import { useRef, useState } from "react";
import { CloudUpload, Upload, ShieldCheck, AlertCircle, Image as ImageIcon } from "lucide-react";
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
    <div className="upload-zone">
      <div
        role="button"
        tabIndex={0}
        aria-disabled={disabled}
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
        className={`upload-drop group ${isDragging ? "upload-dragging" : ""} ${disabled ? "pointer-events-none opacity-60" : ""}`}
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

        <div className="upload-icon">
          {isValidating ? (
            <ImageIcon className="h-8 w-8" aria-hidden="true" />
          ) : (
            <CloudUpload className="h-8 w-8" aria-hidden="true" />
          )}
        </div>

        <h2 className="upload-heading">
          {isValidating
            ? "Validating file security..."
            : "Upload a road surface photo"}
        </h2>
        <p className="upload-instruction">Drag and drop a photo or browse files</p>
        <p className="upload-formats">
          JPG, PNG, or WebP • Max {maxMb} MB • Up to {MAX_IMAGE_DIMENSION}×
          {MAX_IMAGE_DIMENSION} px
        </p>

        <span className="control control-primary upload-choose">
          <Upload className="h-4 w-4" aria-hidden="true" />
          Choose Photo
        </span>

        <div className="upload-notes">
          <span className="upload-note">
            <ShieldCheck className="h-3.5 w-3.5 text-navy" aria-hidden="true" />
            100% Client-Side (Zero Server Upload)
          </span>
          <span className="upload-note">
            Magic Bytes &amp; Dimension Check Active
          </span>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-xl border border-danger/25 bg-danger-surface p-4 text-sm font-medium text-danger"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-danger" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}
