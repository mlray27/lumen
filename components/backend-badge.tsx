"use client";

import { useEffect, useState } from "react";
import { type Backend, detectBackend } from "@/lib/inference/backend";

const labels: Record<Backend, string> = {
  webgpu: "WebGPU",
  wasm: "CPU (WASM)",
};

export function BackendBadge() {
  const [backend, setBackend] = useState<Backend | null>(null);

  useEffect(() => {
    let cancelled = false;
    detectBackend().then((result) => {
      if (!cancelled) setBackend(result);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const label = backend ? labels[backend] : "Detecting...";
  const color =
    backend === "webgpu"
      ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
      : backend === "wasm"
        ? "bg-amber-500/15 text-amber-700 dark:text-amber-300"
        : "bg-muted text-muted-foreground";

  return (
    <span
      role="status"
      aria-label={`Inference backend: ${label}`}
      className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${color}`}
    >
      {label}
    </span>
  );
}
