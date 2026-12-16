// Runs inside a Web Worker: a separate thread with no DOM. Heavy model work happens here
// so the page (main thread) never freezes.
import * as Comlink from "comlink";
import type { PreTrainedModel, PreTrainedTokenizer } from "@huggingface/transformers";
import { type Backend, detectBackend } from "./backend";
import { type ModelId, getModel } from "./models";
import { softmax, topK } from "./tensors";

export type LoadProgress =
  { phase: "download"; loadedBytes: number; totalBytes: number } | { phase: "warmup" };

export interface Prediction {
  token: string;
  prob: number;
}

// Module-level state: lives as long as the worker, so the model is loaded ONCE.
let tokenizer: PreTrainedTokenizer | null = null;
let model: PreTrainedModel | null = null;
let loadedId: ModelId | null = null;
let backend: Backend = "wasm";

async function load(
  modelId: ModelId,
  onProgress: (progress: LoadProgress) => void,
): Promise<{ backend: Backend }> {
  if (loadedId === modelId && model && tokenizer) return { backend };

  // Switching models: free the old one's GPU memory first.
  await model?.dispose();
  model = null;
  tokenizer = null;
  loadedId = null;

  const info = getModel(modelId);
  const { AutoTokenizer, AutoModelForCausalLM } = await import("@huggingface/transformers");
  backend = await detectBackend();

  // Download events fire many times per second. Only forward one per whole percent,
  // so we don't flood the main thread with messages.
  let lastPercent = -1;
  tokenizer = await AutoTokenizer.from_pretrained(info.hubId);
  model = await AutoModelForCausalLM.from_pretrained(info.hubId, {
    device: backend,
    dtype: info.dtype,
    progress_callback: (p) => {
      if (p.status !== "progress_total" || p.total === 0) return;
      const percent = Math.floor((p.loaded / p.total) * 100);
      if (percent === lastPercent) return;
      lastPercent = percent;
      onProgress({ phase: "download", loadedBytes: p.loaded, totalBytes: p.total });
    },
  });

  // Warm-up run: the first GPU run compiles shaders. Do it now so later timings are honest.
  onProgress({ phase: "warmup" });
  await forward("Hello");
  loadedId = modelId;
  return { backend };
}

/** True if every file this model needs is already in the browser cache. */
async function isCached(modelId: ModelId): Promise<boolean> {
  const info = getModel(modelId);
  try {
    const { ModelRegistry } = await import("@huggingface/transformers");
    return await ModelRegistry.is_cached(info.hubId, { dtype: info.dtype });
  } catch {
    return false; // offline or Hub unreachable: treat as not cached
  }
}

/** Deletes this model's files from the browser cache (handy for testing the progress bar). */
async function clearCache(modelId: ModelId): Promise<void> {
  const info = getModel(modelId);
  const { ModelRegistry } = await import("@huggingface/transformers");
  await ModelRegistry.clear_cache(info.hubId, { dtype: info.dtype, include_tokenizer: true });
}

async function forward(prompt: string): Promise<Float32Array> {
  if (!model || !tokenizer) throw new Error("Model not loaded. Call load() first.");
  const inputs = tokenizer(prompt);
  const output: unknown = await model(inputs);
  const { data, dims } = readLogits(output);
  const [, seqLen, vocabSize] = dims;
  if (seqLen === undefined || vocabSize === undefined) throw new Error("Unexpected logits shape");
  // Logits are [1, seqLen, vocab]. Return the row for the LAST token.
  return data.subarray((seqLen - 1) * vocabSize, seqLen * vocabSize);
}

async function nextTokens(prompt: string, k: number): Promise<Prediction[]> {
  const lastRow = await forward(prompt);
  const tok = tokenizer!;
  return topK(softmax(lastRow), k).map(({ index, value }) => ({
    token: tok.decode([index]),
    prob: value,
  }));
}

/** Times `runs` forward passes on a warm model. Returns every timing in ms. */
async function benchmark(prompt: string, runs: number): Promise<number[]> {
  const times: number[] = [];
  for (let i = 0; i < runs; i++) {
    const start = performance.now();
    await forward(prompt);
    times.push(performance.now() - start);
  }
  return times;
}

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

const api = { load, isCached, clearCache, nextTokens, benchmark };
export type InferenceApi = typeof api;

Comlink.expose(api);
