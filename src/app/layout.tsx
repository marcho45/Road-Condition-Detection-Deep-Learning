import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Road Condition Detection — YOLOv8n ONNX",
  description:
    "Client-side road damage detection dashboard powered by fine-tuned YOLOv8n (RDD2022) and ONNX Runtime Web for D00, D10, D20, and D40 classification.",
};

export const viewport: Viewport = {
  themeColor: "#F3F6F4",
  colorScheme: "light",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full bg-[#F3F6F4] text-[#1F2612] font-sans selection:bg-[#FF5A1C]/20 selection:text-[#1F2612]">
        {children}
      </body>
    </html>
  );
}
