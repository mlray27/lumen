"use client";

import { useState } from "react";
import { Button } from "@/components/ui/button";
import type { Backend } from "@/lib/inference/backend";
import { Comlink, getInferenceWorker } from "@/lib/inference/client";
import type { Prediction } from "@/lib/inference/worker";

const PROMPT = "The capital of France is";
const BENCH_RUNS = 10;

type Status =
  | { kind: "idle" }
  | { kind: "busy"; message: string }
  | { kind: "ready"; backend: Backend }
  | { kind: "error"; message: string };

export function NextTokenDemo() {
  const [status, setStatus] = useState<Status>({ kind: "idle" });
  const [backend, setBackend] = useState<Backend | null>(null);
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [timings, setTimings] = useState<number[]>([]);

  async function ensureLoaded(): Promise<Backend> {
    if (backend) return backend;
    const worker = getInferenceWorker();
    setStatus({ kind: "busy", message: "Starting worker..." });
    // Comlink.proxy lets the worker call this function back across threads.
    const result = await worker.load(
      Comlink.proxy((message: string) => setStatus({ kind: "busy", message })),
    );
    setBackend(result.backend);
    return result.backend;
  }

  async function predict() {
    try {
      const b = await ensureLoaded();
      setStatus({ kind: "busy", message: "Predicting..." });
      setPredictions(await getInferenceWorker().nextTokens(PROMPT, 5));
      setStatus({ kind: "ready", backend: b });
    } catch (err) {
      setStatus({ kind: "error", message: err instanceof Error ? err.message : String(err) });
    }
  }

  async function runBenchmark() {
    try {
      const b = await ensureLoaded();
      setStatus({ kind: "busy", message: `Timing ${BENCH_RUNS} runs...` });
      setTimings(await getInferenceWorker().benchmark(PROMPT, BENCH_RUNS));
      setStatus({ kind: "ready", backend: b });
    } catch (err) {
      setStatus({ kind: "error", message: err instanceof Error ? err.message : String(err) });
    }
  }

  const busy = status.kind === "busy";

  return (
    <section className="mt-8 space-y-4">
      <p>
        Prompt: <code className="rounded bg-muted px-1.5 py-0.5">{PROMPT}</code>
      </p>
      <div className="flex gap-2">
        <Button onClick={predict} disabled={busy}>
          Predict next token
        </Button>
        <Button variant="outline" onClick={runBenchmark} disabled={busy}>
          Benchmark {BENCH_RUNS} runs
        </Button>
      </div>

      <FreezeCheck />

      {busy && <p role="status">{status.message}</p>}
      {status.kind === "error" && <p className="text-red-600">Error: {status.message}</p>}
      {backend && <p className="text-sm text-muted-foreground">Backend: {backend}</p>}

      {predictions.length > 0 && (
        <ol className="space-y-1 font-mono">
          {predictions.map((p) => (
            <li key={p.token}>
              {JSON.stringify(p.token)} {(p.prob * 100).toFixed(1)}%
            </li>
          ))}
        </ol>
      )}

      {timings.length > 0 && <TimingSummary timings={timings} />}
    </section>
  );
}

function TimingSummary({ timings }: { timings: number[] }) {
  const sorted = [...timings].sort((a, b) => a - b);
  const median = sorted[Math.floor(sorted.length / 2)] ?? 0;
  return (
    <p className="font-mono text-sm">
      {timings.length} warm runs · median {median.toFixed(1)} ms · min {sorted[0]?.toFixed(1)} ms ·
      max {sorted.at(-1)?.toFixed(1)} ms
    </p>
  );
}

/** A counter that ticks every frame. If it keeps moving while the model runs, the page isn't frozen. */
function FreezeCheck() {
  const [count, setCount] = useState(0);
  return (
    <button
      type="button"
      className="text-sm text-muted-foreground underline"
      onClick={() => setCount((c) => c + 1)}
    >
      Freeze check: clicked {count} times (click me while the model runs)
    </button>
  );
}
