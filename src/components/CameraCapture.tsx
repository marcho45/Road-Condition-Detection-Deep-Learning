"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Camera, RefreshCw, StopCircle, AlertCircle } from "lucide-react";
import { validateImageFile, type ValidatedImage } from "@/lib/fileValidator";

interface CameraCaptureProps {
  onImageReady: (validated: ValidatedImage) => void;
  disabled?: boolean;
}

export function CameraCapture({ onImageReady, disabled }: CameraCaptureProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [isActive, setIsActive] = useState(false);
  const [facingMode, setFacingMode] = useState<"environment" | "user">("environment");
  const [error, setError] = useState<string | null>(null);
  const [isCapturing, setIsCapturing] = useState(false);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsActive(false);
  }, []);

  const startCamera = useCallback(
    async (mode: "environment" | "user") => {
      setError(null);
      stopCamera();

      if (!navigator.mediaDevices?.getUserMedia) {
        setError(
          "Browser tidak mendukung akses kamera. Pastikan web dibuka melalui HTTPS atau localhost."
        );
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: mode },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
          audio: false,
        });

        streamRef.current = stream;
        setIsActive(true);
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
      } catch {
        setError(
          "Gagal mengakses kamera. Pastikan izin kamera telah diberikan pada browser."
        );
      }
    },
    [stopCamera]
  );

  useEffect(() => {
    return () => stopCamera();
  }, [stopCamera]);

  const handleToggleFacing = () => {
    const nextMode = facingMode === "environment" ? "user" : "environment";
    setFacingMode(nextMode);
    if (isActive) {
      startCamera(nextMode);
    }
  };

  const handleCapture = async () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) return;

    setIsCapturing(true);
    setError(null);

    try {
      const canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("Canvas context unavailable");

      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const blob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob(resolve, "image/jpeg", 0.92)
      );
      if (!blob) throw new Error("Gagal mengambil gambar dari kamera.");

      const file = new File([blob], `camera-capture-${Date.now()}.jpg`, {
        type: "image/jpeg",
      });

      const result = await validateImageFile(file);
      if (!result.ok) {
        setError(result.error);
        return;
      }

      stopCamera();
      onImageReady(result.data);
    } catch {
      setError("Terjadi kesalahan saat menangkap foto dari kamera.");
    } finally {
      setIsCapturing(false);
    }
  };

  return (
    <div className="space-y-3">
      <div className="overflow-hidden rounded-2xl border border-slate-200 dark:border-slate-800 bg-slate-950">
        <div className="relative aspect-video w-full flex items-center justify-center">
          <video
            ref={videoRef}
            playsInline
            muted
            className={`h-full w-full object-cover ${isActive ? "block" : "hidden"}`}
          />

          {!isActive && (
            <div className="flex flex-col items-center justify-center p-8 text-center">
              <div className="mb-3 flex h-14 w-14 items-center justify-center rounded-2xl bg-blue-500/15 text-blue-400">
                <Camera className="h-7 w-7" />
              </div>
              <p className="text-base font-semibold text-white">
                Kamera Langsung (HP / Webcam)
              </p>
              <p className="mt-1 max-w-md text-sm text-slate-400">
                Foto dijepret langsung ke memori browser tanpa dikirim ke server.
                Mendukung kamera belakang untuk survei jalan.
              </p>
              <button
                type="button"
                disabled={disabled}
                onClick={() => startCamera(facingMode)}
                className="mt-5 inline-flex items-center gap-2 rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-blue-500 transition-colors disabled:opacity-50"
              >
                <Camera className="h-4 w-4" />
                Aktifkan Kamera
              </button>
            </div>
          )}
        </div>

        {isActive && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 bg-slate-900 px-4 py-3">
            <button
              type="button"
              onClick={handleToggleFacing}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              {facingMode === "environment" ? "Kamera Belakang" : "Kamera Depan"}
            </button>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={stopCamera}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800 transition-colors"
              >
                <StopCircle className="h-3.5 w-3.5" />
                Tutup
              </button>
              <button
                type="button"
                disabled={isCapturing || disabled}
                onClick={handleCapture}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500 transition-colors disabled:opacity-50"
              >
                <Camera className="h-3.5 w-3.5" />
                {isCapturing ? "Memproses..." : "Jepret & Deteksi"}
              </button>
            </div>
          </div>
        )}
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
