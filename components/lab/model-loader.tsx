import type { Backend } from "@/lib/inference/backend";
import type { ModelInfo } from "@/lib/inference/models";

export type LoaderState =
  | { kind: "checking" }
  | { kind: "not-loaded"; cached: boolean }
  | { kind: "downloading"; loadedBytes: number; totalBytes: number }
  | { kind: "warming-up" }
  | { kind: "ready"; backend: Backend }
  | { kind: "error"; message: string };

interface ModelLoaderProps {
  model: ModelInfo;
  state: LoaderState;
}

/** Shows a model's load status. Pure display: it takes state as props and fetches nothing. */
export function ModelLoader({ model, state }: ModelLoaderProps) {
  return (
    <div className="rounded-lg border p-4">
      <div className="flex items-baseline justify-between gap-4">
        <p className="font-medium">
          {model.label}{" "}
          <span className="text-sm text-muted-foreground">
            ({model.params} params, {model.dtype})
          </span>
        </p>
        <p className="text-sm text-muted-foreground">{statusText(model, state)}</p>
      </div>
      {state.kind === "downloading" && (
        <ProgressBar
          value={state.loadedBytes}
          max={state.totalBytes}
          label={`Downloading ${model.label}`}
        />
      )}
    </div>
  );
}

function statusText(model: ModelInfo, state: LoaderState): string {
  switch (state.kind) {
    case "checking":
      return "Checking cache...";
    case "not-loaded":
      return state.cached
        ? "Cached in your browser, loads without downloading"
        : `Not downloaded yet (about ${model.approxSizeMB} MB)`;
    case "downloading":
      return `${toMB(state.loadedBytes)} / ${toMB(state.totalBytes)} MB`;
    case "warming-up":
      return "Warming up the GPU...";
    case "ready":
      return `Ready on ${state.backend === "webgpu" ? "WebGPU" : "CPU (WASM)"}`;
    case "error":
      return `Error: ${state.message}`;
  }
}

function ProgressBar({ value, max, label }: { value: number; max: number; label: string }) {
  const percent = max > 0 ? Math.round((value / max) * 100) : 0;
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={percent}
      className="mt-3 h-2 w-full overflow-hidden rounded-full bg-muted"
    >
      <div className="h-full bg-primary transition-[width]" style={{ width: `${percent}%` }} />
    </div>
  );
}

function toMB(bytes: number): string {
  return (bytes / 1_000_000).toFixed(1);
}
