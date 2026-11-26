import fs from "node:fs";
import path from "node:path";

const root = process.cwd();
const srcDir = path.join(root, "node_modules", "onnxruntime-web", "dist");
const ortDest = path.join(root, "public", "ort");
const modelsDir = path.join(root, "public", "models");

fs.mkdirSync(ortDest, { recursive: true });
fs.mkdirSync(modelsDir, { recursive: true });

if (fs.existsSync(srcDir)) {
  const files = fs.readdirSync(srcDir).filter((file) => {
    return (
      file.startsWith("ort-wasm") &&
      (file.endsWith(".wasm") || file.endsWith(".mjs"))
    );
  });

  for (const file of files) {
    fs.copyFileSync(path.join(srcDir, file), path.join(ortDest, file));
  }
  console.log(`[copy-ort-wasm] Copied ${files.length} ONNX Runtime WASM files to public/ort/`);
} else {
  console.warn("[copy-ort-wasm] node_modules/onnxruntime-web/dist not found.");
}
