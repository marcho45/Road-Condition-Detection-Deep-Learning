import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Road Condition Detection — YOLOv8n (RDD2022)",
  description:
    "Deteksi kerusakan jalan (D00, D10, D20, D40) berbasis YOLOv8n dan ONNX Runtime Web langsung di browser.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="id" className="h-full antialiased">
      <body className="min-h-full flex flex-col font-sans">{children}</body>
    </html>
  );
}
