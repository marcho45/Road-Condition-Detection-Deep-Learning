import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Road Condition Detection — YOLOv8n ONNX",
  description:
    "Client-side road damage detection dashboard powered by fine-tuned YOLOv8n (RDD2022) and ONNX Runtime Web for D00, D10, D20, and D40 classification.",
};

export const viewport: Viewport = {
  themeColor: "#0B1F3B",
  colorScheme: "light",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full bg-background text-ink font-sans selection:bg-accent/25 selection:text-navy">
        {children}
      </body>
    </html>
  );
}
