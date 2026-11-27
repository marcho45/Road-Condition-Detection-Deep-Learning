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
          "Camera access is not supported in this browser. Make sure the app is opened over HTTPS or localhost."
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
          "Unable to access camera. Please allow camera permissions in your browser settings."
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
      if (!blob) throw new Error("Failed to capture frame from camera.");

      const file = new File([blob], `road-capture-${Date.now()}.jpg`, {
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
      setError("An unexpected error occurred while capturing the camera frame.");
    } finally {
      setIsCapturing(false);
    }
  };

  return (
    <div className="space-y-3">
      <div className="overflow-hidden rounded-3xl bg-[#E7ECE8]">
        <div className="relative flex min-h-[340px] aspect-video w-full items-center justify-center bg-[#1F2612]">
          <video
            ref={videoRef}
            playsInline
            muted
            className={`h-full w-full object-cover ${isActive ? "block" : "hidden"}`}
          />

          {!isActive && (
            <div className="flex flex-col items-center justify-center p-8 text-center">
              <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-full bg-[#5B6E28] text-[#F3F6F4]">
                <Camera className="h-7 w-7" />
              </div>
              <p className="text-lg font-semibold text-[#F3F6F4]">
                Live Road Surface Camera
              </p>
              <p className="mt-1.5 max-w-md text-sm text-[#C3CCC4]">
                Capture pavement photos directly into browser memory with zero
                server upload. Supports rear mobile cameras and webcams.
              </p>
              <button
                type="button"
                disabled={disabled}
                onClick={() => startCamera(facingMode)}
                className="mt-5 inline-flex items-center gap-2 rounded-full bg-[#FF5A1C] px-6 py-2.5 text-sm font-semibold text-white transition-opacity hover:opacity-95 disabled:opacity-50"
              >
                <Camera className="h-4 w-4" />
                Enable Camera
              </button>
            </div>
          )}
        </div>

        {isActive && (
          <div className="flex flex-wrap items-center justify-between gap-2 bg-[#E7ECE8] px-5 py-3.5">
            <button
              type="button"
              onClick={handleToggleFacing}
              className="inline-flex items-center gap-1.5 rounded-full bg-white px-4 py-2 text-xs font-semibold text-[#1F2612] transition-colors hover:bg-[#F3F6F4]"
            >
              <RefreshCw className="h-3.5 w-3.5 text-[#5B6E28]" />
              {facingMode === "environment" ? "Rear Camera" : "Front Camera"}
            </button>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={stopCamera}
                className="inline-flex items-center gap-1.5 rounded-full bg-white px-4 py-2 text-xs font-semibold text-[#5F6854] transition-colors hover:text-[#1F2612]"
              >
                <StopCircle className="h-3.5 w-3.5" />
                Stop
              </button>
              <button
                type="button"
                disabled={isCapturing || disabled}
                onClick={handleCapture}
                className="inline-flex items-center gap-1.5 rounded-full bg-[#FF5A1C] px-5 py-2 text-xs font-semibold text-white transition-opacity hover:opacity-95 disabled:opacity-50"
              >
                <Camera className="h-3.5 w-3.5" />
                {isCapturing ? "Capturing..." : "Capture & Detect"}
              </button>
            </div>
          </div>
        )}
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-2xl bg-[#FF5A1C]/12 p-4 text-sm font-medium text-[#1F2612]"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#FF5A1C]" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}
