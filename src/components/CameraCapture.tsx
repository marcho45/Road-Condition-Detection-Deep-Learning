"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera,
  RefreshCw,
  StopCircle,
  AlertCircle,
  Radio,
} from "lucide-react";
import { validateImageFile, type ValidatedImage } from "@/lib/fileValidator";
import {
  runYoloInference,
  type Detection,
  type InferenceResult,
} from "@/lib/yoloOnnx";

const LIVE_SCAN_INTERVAL_MS = 400; // Throttled ~2.5 FPS for smooth mobile thermal/memory safety

interface CameraCaptureProps {
  onImageReady: (validated: ValidatedImage) => void;
  onLiveResult?: (result: InferenceResult | null) => void;
  confThreshold: number;
  iouThreshold: number;
  roadRoiFilter: boolean;
  roiTopRatio: number;
  agnosticNms: boolean;
  disabled?: boolean;
}

export function CameraCapture({
  onImageReady,
  onLiveResult,
  confThreshold,
  iouThreshold,
  roadRoiFilter,
  roiTopRatio,
  agnosticNms,
  disabled,
}: CameraCaptureProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const isInferringRef = useRef(false);

  const [isActive, setIsActive] = useState(false);
  const [isLiveScan, setIsLiveScan] = useState(true);
  const [facingMode, setFacingMode] = useState<"environment" | "user">(
    "environment"
  );
  const [liveStats, setLiveStats] = useState<{
    count: number;
    ms: number;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isCapturing, setIsCapturing] = useState(false);

  const clearOverlay = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx?.clearRect(0, 0, canvas.width, canvas.height);
  }, []);

  const drawLiveOverlay = useCallback(
    (detections: Detection[], videoW: number, videoH: number) => {
      const canvas = overlayCanvasRef.current;
      if (!canvas) return;
      if (canvas.width !== videoW || canvas.height !== videoH) {
        canvas.width = videoW;
        canvas.height = videoH;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.clearRect(0, 0, videoW, videoH);

      const lineWidth = Math.max(2, Math.round(Math.min(videoW, videoH) / 220));
      const fontSize = Math.max(13, Math.round(Math.min(videoW, videoH) / 42));

      if (roadRoiFilter && roiTopRatio > 0) {
        const horizonY = Math.round(videoH * roiTopRatio);
        ctx.save();
        ctx.fillStyle = "rgba(31, 38, 18, 0.14)";
        ctx.fillRect(0, 0, videoW, horizonY);
        ctx.beginPath();
        ctx.setLineDash([10, 8]);
        ctx.moveTo(0, horizonY);
        ctx.lineTo(videoW, horizonY);
        ctx.strokeStyle = "rgba(243, 246, 244, 0.8)";
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();
      }

      ctx.font = `700 ${fontSize}px ui-sans-serif, system-ui, sans-serif`;

      for (const det of detections) {
        const { x1, y1, width, height } = det.box;
        ctx.strokeStyle = det.color;
        ctx.lineWidth = lineWidth;
        ctx.strokeRect(x1, y1, width, height);

        ctx.fillStyle = `${det.color}24`;
        ctx.fillRect(x1, y1, width, height);

        const text = `${det.code} ${(det.confidence * 100).toFixed(0)}%`;
        const textW = ctx.measureText(text).width;
        const padX = 8;
        const padY = 4;
        const badgeW = textW + padX * 2;
        const badgeH = fontSize + padY * 2;
        const badgeY = y1 - badgeH >= 0 ? y1 - badgeH : y1;

        ctx.fillStyle = det.color;
        ctx.fillRect(x1, badgeY, badgeW, badgeH);

        ctx.fillStyle = "#FFFFFF";
        ctx.textBaseline = "top";
        ctx.fillText(text, x1 + padX, badgeY + padY);
      }
    },
    [roadRoiFilter, roiTopRatio]
  );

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
    isInferringRef.current = false;
    clearOverlay();
    setLiveStats(null);
    setIsActive(false);
    onLiveResult?.(null);
  }, [clearOverlay, onLiveResult]);

  const startCamera = useCallback(
    async (mode: "environment" | "user") => {
      setError(null);
      stopCamera();

      if (typeof window !== "undefined" && !window.isSecureContext) {
        setError(
          "Camera access requires a secure HTTPS connection (or localhost during development)."
        );
        return;
      }

      if (!navigator.mediaDevices?.getUserMedia) {
        setError(
          "Camera API is unavailable in this browser. Open the site over HTTPS on a modern mobile or desktop browser."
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

  // Throttled (~2.5 FPS) non-overlapping Live Camera inference loop
  useEffect(() => {
    if (!isActive || !isLiveScan) {
      clearOverlay();
      return;
    }

    let cancelled = false;

    const tick = async () => {
      if (
        cancelled ||
        document.hidden ||
        isInferringRef.current ||
        !videoRef.current
      ) {
        return;
      }

      const video = videoRef.current;
      if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
        return;
      }

      isInferringRef.current = true;
      try {
        const res = await runYoloInference(video, {
          confThreshold,
          iouThreshold,
          roadRoiFilter,
          roiTopRatio,
          agnosticNms,
        });

        if (!cancelled) {
          drawLiveOverlay(res.detections, video.videoWidth, video.videoHeight);
          setLiveStats({
            count: res.detections.length,
            ms: res.inferenceMs,
          });
          onLiveResult?.(res);
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Live ONNX inference stopped unexpectedly."
          );
          setIsLiveScan(false);
        }
      } finally {
        isInferringRef.current = false;
      }
    };

    const intervalId = window.setInterval(tick, LIVE_SCAN_INTERVAL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, [
    isActive,
    isLiveScan,
    confThreshold,
    iouThreshold,
    roadRoiFilter,
    roiTopRatio,
    agnosticNms,
    drawLiveOverlay,
    clearOverlay,
    onLiveResult,
  ]);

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
      if (!captureCanvasRef.current) {
        captureCanvasRef.current = document.createElement("canvas");
      }
      const canvas = captureCanvasRef.current;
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
            autoPlay
            playsInline
            muted
            className={`h-full w-full object-cover ${isActive ? "block" : "hidden"}`}
          />

          <canvas
            ref={overlayCanvasRef}
            aria-hidden="true"
            className={`pointer-events-none absolute inset-0 h-full w-full object-cover ${
              isActive && isLiveScan ? "block" : "hidden"
            }`}
          />

          {isActive && isLiveScan && liveStats && (
            <div className="pointer-events-none absolute top-3 left-3 flex items-center gap-2 rounded-full bg-[#1F2612]/80 px-3 py-1.5 text-[11px] font-semibold text-[#F3F6F4] backdrop-blur-xs">
              <span className="h-2 w-2 rounded-full bg-[#FF5A1C]" />
              <span>Live ~2.5 FPS</span>
              <span>•</span>
              <span>{liveStats.count} detected</span>
              <span>•</span>
              <span className="font-mono">{liveStats.ms.toFixed(0)} ms</span>
            </div>
          )}

          {!isActive && (
            <div className="flex flex-col items-center justify-center p-6 sm:p-8 text-center">
              <button
                type="button"
                disabled={disabled}
                onClick={() => startCamera(facingMode)}
                aria-label="Enable live road surface camera"
                className="group relative mb-7 flex h-16 w-16 cursor-pointer items-center justify-center rounded-full disabled:opacity-50"
              >
                <span
                  aria-hidden="true"
                  className="bento-ripple-ring border border-[#7E8E36]/70 bg-[#5B6E28]/30"
                />
                <span
                  aria-hidden="true"
                  className="bento-ripple-ring bento-ripple-delay-1 border border-[#FF5A1C]/45 bg-[#FF5A1C]/12"
                />
                <span className="relative z-10 flex h-16 w-16 items-center justify-center rounded-full bg-[#5B6E28] text-[#F3F6F4] shadow-md transition-transform duration-200 group-hover:scale-105 group-active:scale-95">
                  <Camera className="h-7 w-7" aria-hidden="true" />
                </span>
              </button>
              <h2 className="text-lg font-semibold text-[#F3F6F4]">
                Live Road Surface Camera
              </h2>
              <p className="mt-1.5 max-w-md text-sm text-[#E7ECE8]">
                Scan pavement live (~2.5 FPS throttled) or capture a photo
                directly into browser memory over HTTPS with zero server upload.
              </p>
              <button
                type="button"
                disabled={disabled}
                onClick={() => startCamera(facingMode)}
                className="bento-btn mt-5 inline-flex min-h-[44px] items-center gap-2 rounded-full bg-[#FF5A1C] px-6 py-2.5 text-sm font-bold text-[#1F2612] hover:opacity-95 disabled:opacity-50"
              >
                <Camera className="h-4 w-4" aria-hidden="true" />
                Enable Camera
              </button>
            </div>
          )}
        </div>

        {isActive && (
          <div className="flex flex-wrap items-center justify-between gap-2 bg-[#E7ECE8] px-4 py-3 sm:px-5">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={handleToggleFacing}
                className="bento-btn inline-flex min-h-[44px] items-center gap-1.5 rounded-full bg-white px-4 py-2 text-xs font-semibold text-[#1F2612] hover:bg-[#F3F6F4]"
              >
                <RefreshCw className="h-3.5 w-3.5 text-[#5B6E28]" aria-hidden="true" />
                {facingMode === "environment" ? "Rear Camera" : "Front Camera"}
              </button>

              <button
                type="button"
                aria-pressed={isLiveScan}
                onClick={() => setIsLiveScan((prev) => !prev)}
                className={`bento-btn inline-flex min-h-[44px] items-center gap-1.5 rounded-full px-4 py-2 text-xs font-semibold ${
                  isLiveScan
                    ? "bg-[#5B6E28] text-white"
                    : "bg-white text-[#1F2612] hover:bg-[#F3F6F4]"
                }`}
              >
                <Radio className="h-3.5 w-3.5" aria-hidden="true" />
                {isLiveScan ? "Live Scan: ON" : "Live Scan: OFF"}
              </button>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={stopCamera}
                className="bento-btn inline-flex min-h-[44px] items-center gap-1.5 rounded-full bg-white px-4 py-2 text-xs font-semibold text-[#1F2612] hover:bg-[#F3F6F4]"
              >
                <StopCircle className="h-3.5 w-3.5" aria-hidden="true" />
                Stop
              </button>
              <button
                type="button"
                disabled={isCapturing || disabled}
                onClick={handleCapture}
                className="bento-btn inline-flex min-h-[44px] items-center gap-1.5 rounded-full bg-[#FF5A1C] px-5 py-2 text-xs font-bold text-[#1F2612] hover:opacity-95 disabled:opacity-50"
              >
                <Camera className="h-3.5 w-3.5" aria-hidden="true" />
                {isCapturing ? "Capturing..." : "Freeze & Save"}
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
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#FF5A1C]" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}
