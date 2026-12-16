"use client";

import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { type LoaderState, ModelLoader } from "@/components/lab/model-loader";
import { Comlink, getInferenceWorker } from "@/lib/inference/client";
import { DEFAULT_TEXT_MODEL, getModel } from "@/lib/inference/models";
import type { LoadProgress, Prediction } from "@/lib/inference/worker";

const MODEL_ID = DEFAULT_TEXT_MODEL;
const MODEL = getModel(MODEL_ID);
const PROMPT = "The capital of France is";
const BENCH_RUNS = 10;

export function NextTokenDemo() {
  const [loader, setLoader] = useState<LoaderState>({ kind: "checking" });
  const [busy, setBusy] = useState(false);
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [timings, setTimings] = useState<number[]>([]);

  // On first render, ask the worker whether the model is already cached.
  useEffect(() => {
    let cancelled = false;
    getInferenceWorker()
      .isCached(MODEL_ID)
      .then((cached) => {
        if (!cancelled) setLoader({ kind: "not-loaded", cached });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  async function ensureLoaded() {
    if (loader.kind === "ready") return;
    const onProgress = (p: LoadProgress) =>
      setLoader(
        p.phase === "download"
          ? { kind: "downloading", loadedBytes: p.loadedBytes, totalBytes: p.totalBytes }
          : { kind: "warming-up" },
      );
    const { backend } = await getInferenceWorker().load(MODEL_ID, Comlink.proxy(onProgress));
    setLoader({ kind: "ready", backend });
  }

  // Wraps an action: disables buttons while it runs and shows errors in the loader.
  async function run(action: () => Promise<void>) {
    setBusy(true);
    try {
      await action();
    } catch (err) {
      setLoader({ kind: "error", message: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  }

  const predict = () =>
    run(async () => {
      await ensureLoaded();
      setPredictions(await getInferenceWorker().nextTokens(PROMPT, 5));
    });

  const benchmark = () =>
    run(async () => {
      await ensureLoaded();
      setTimings(await getInferenceWorker().benchmark(PROMPT, BENCH_RUNS));
    });

  const clearCache = () =>
    run(async () => {
      await getInferenceWorker().clearCache(MODEL_ID);
      setLoader({ kind: "not-loaded", cached: false });
    });

  return (
    <section className="mt-8 space-y-4">
      <ModelLoader model={MODEL} state={loader} />
      <p>
        Prompt: <code className="rounded bg-muted px-1.5 py-0.5">{PROMPT}</code>
      </p>
      <div className="flex flex-wrap gap-2">
        <Button onClick={predict} disabled={busy}>
          Predict next token
        </Button>
        <Button variant="outline" onClick={benchmark} disabled={busy}>
          Benchmark {BENCH_RUNS} runs
        </Button>
        <Button
          variant="ghost"
          onClick={clearCache}
          disabled={busy || loader.kind === "ready"}
          title="Delete the downloaded model files (only before the model is loaded)"
        >
          Clear model cache
        </Button>
      </div>

      <FreezeCheck />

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

/** If this counter keeps responding while the model runs, the page isn't frozen. */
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
