export const MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024; // 5 MB
export const MAX_IMAGE_DIMENSION = 4096; // 4096 x 4096 px (anti-image-bomb)

export const ALLOWED_MIME_TYPES = new Set([
  "image/jpeg",
  "image/png",
  "image/webp",
]);

export interface ValidatedImage {
  file: File;
  image: HTMLImageElement;
  previewUrl: string;
  width: number;
  height: number;
  sizeBytes: number;
  detectedFormat: "JPEG" | "PNG" | "WEBP";
}

export interface ValidationFailure {
  ok: false;
  error: string;
}

export interface ValidationSuccess {
  ok: true;
  data: ValidatedImage;
}

export type ValidationResult = ValidationSuccess | ValidationFailure;

function detectMagicFormat(bytes: Uint8Array): "JPEG" | "PNG" | "WEBP" | null {
  if (bytes.length < 12) return null;

  // JPEG: FF D8 FF
  if (bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    return "JPEG";
  }

  // PNG: 89 50 4E 47 0D 0A 1A 0A
  if (
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47 &&
    bytes[4] === 0x0d &&
    bytes[5] === 0x0a &&
    bytes[6] === 0x1a &&
    bytes[7] === 0x0a
  ) {
    return "PNG";
  }

  // WebP: RIFF....WEBP
  if (
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45 &&
    bytes[10] === 0x42 &&
    bytes[11] === 0x50
  ) {
    return "WEBP";
  }

  return null;
}

export async function validateImageFile(file: File): Promise<ValidationResult> {
  // 1. Check empty / max size
  if (file.size === 0) {
    return { ok: false, error: "File kosong tidak dapat diproses." };
  }
  if (file.size > MAX_FILE_SIZE_BYTES) {
    const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
    return {
      ok: false,
      error: `Ukuran file ${sizeMb} MB melebihi batas keamanan maksimal 5 MB.`,
    };
  }

  // 2. Check MIME type
  if (!ALLOWED_MIME_TYPES.has(file.type)) {
    return {
      ok: false,
      error: "Format file tidak didukung. Gunakan foto JPG, PNG, atau WebP.",
    };
  }

  // 3. Verify binary magic bytes (prevents renamed scripts/executables)
  const headerBuffer = await file.slice(0, 16).arrayBuffer();
  const detectedFormat = detectMagicFormat(new Uint8Array(headerBuffer));
  if (!detectedFormat) {
    return {
      ok: false,
      error:
        "Header binary (magic bytes) tidak valid. File bukan gambar JPG/PNG/WebP asli.",
    };
  }

  // 4. Decode image & enforce max dimensions (anti-decompression bomb)
  const previewUrl = URL.createObjectURL(file);

  try {
    const image = await new Promise<HTMLImageElement>((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Gagal membaca data gambar."));
      img.src = previewUrl;
    });

    if (
      image.naturalWidth > MAX_IMAGE_DIMENSION ||
      image.naturalHeight > MAX_IMAGE_DIMENSION
    ) {
      URL.revokeObjectURL(previewUrl);
      return {
        ok: false,
        error: `Resolusi gambar (${image.naturalWidth}×${image.naturalHeight} px) melebihi batas aman maksimal ${MAX_IMAGE_DIMENSION}×${MAX_IMAGE_DIMENSION} px.`,
      };
    }

    return {
      ok: true,
      data: {
        file,
        image,
        previewUrl,
        width: image.naturalWidth,
        height: image.naturalHeight,
        sizeBytes: file.size,
        detectedFormat,
      },
    };
  } catch {
    URL.revokeObjectURL(previewUrl);
    return {
      ok: false,
      error: "File gambar rusak atau tidak dapat didekode oleh browser.",
    };
  }
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
