"use client";

import { useState } from "react";
import { Button } from "@/components/ui/button";
import { detectBackend, type Backend } from "@/lib/inference/backend";
import { softmax, topK } from "@/lib/inference/tensors";

const MODEL_ID = "Xenova/distilgpt2";
const PROMPT = "The capital of France is";

interface Prediction {
  token: string;
  prob: number;
}

type Status =
  | { kind: "idle" }
  | { kind: "loading"; message: string }
  | { kind: "done"; backend: Backend; predictions: Prediction[]; ms: number }
  | { kind: "error"; message: string };

export function NextTokenDemo() {
  const [status, setStatus] = useState<Status>({ kind: "idle" });

  async function run() {
    try {
      setStatus({ kind: "loading", message: "Loading Transformers.js..." });
      // Dynamic import: the library is only downloaded when you click, and never runs on the server.
      const { AutoTokenizer, AutoModelForCausalLM } = await import("@huggingface/transformers");

      const backend = await detectBackend();
      const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
      const model = await AutoModelForCausalLM.from_pretrained(MODEL_ID, {
        device: backend,
        dtype: "q8",
        progress_callback: (info) => {
          if (info.status === "progress") {
            setStatus({
              kind: "loading",
              message: `Downloading ${info.file}: ${info.progress.toFixed(0)}%`,
            });
          }
        },
      });

      setStatus({ kind: "loading", message: `Running on ${backend}...` });
      const start = performance.now();
      const inputs = tokenizer(PROMPT);
      const output: unknown = await model(inputs);
      const ms = performance.now() - start;

      const logits = readLogits(output);
      const [, seqLen, vocabSize] = logits.dims;
      if (seqLen === undefined || vocabSize === undefined)
        throw new Error("Unexpected logits shape");

      // Logits are [1, seqLen, vocab]. We want the row for the LAST token.
      const lastRow = logits.data.subarray((seqLen - 1) * vocabSize, seqLen * vocabSize);
      const predictions = topK(softmax(lastRow), 5).map(({ index, value }) => ({
        token: tokenizer.decode([index]),
        prob: value,
      }));

      setStatus({ kind: "done", backend, predictions, ms });
    } catch (err) {
      setStatus({ kind: "error", message: err instanceof Error ? err.message : String(err) });
    }
  }

  return (
    <section className="mt-8 space-y-4">
      <p>
        Prompt: <code className="rounded bg-muted px-1.5 py-0.5">{PROMPT}</code>
      </p>
      <Button onClick={run} disabled={status.kind === "loading"}>
        Predict next token
      </Button>

      {status.kind === "loading" && <p role="status">{status.message}</p>}
      {status.kind === "error" && <p className="text-red-600">Error: {status.message}</p>}
      {status.kind === "done" && (
        <div>
          <p className="text-sm text-muted-foreground">
            Backend: {status.backend} · forward pass: {status.ms.toFixed(0)} ms
          </p>
          <ol className="mt-2 space-y-1 font-mono">
            {status.predictions.map((p) => (
              <li key={p.token}>
                {JSON.stringify(p.token)} {(p.prob * 100).toFixed(1)}%
              </li>
            ))}
          </ol>
        </div>
      )}
    </section>
  );
}

/** The model returns `any`. Narrow it to what we expect, and fail loudly if it isn't. */
function readLogits(output: unknown): { data: Float32Array; dims: number[] } {
  if (typeof output === "object" && output !== null && "logits" in output) {
    const logits = output.logits;
    if (
      typeof logits === "object" &&
      logits !== null &&
      "data" in logits &&
      "dims" in logits &&
      logits.data instanceof Float32Array &&
      Array.isArray(logits.dims)
    ) {
      return { data: logits.data, dims: logits.dims as number[] };
    }
  }
  throw new Error("Model output has no float32 logits");
}
