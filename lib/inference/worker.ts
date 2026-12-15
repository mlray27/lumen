// Runs inside a Web Worker: a separate thread with no DOM. Heavy model work happens here
// so the page (main thread) never freezes.
import * as Comlink from "comlink";
import type { PreTrainedModel, PreTrainedTokenizer } from "@huggingface/transformers";
import { type Backend, detectBackend } from "./backend";
import { softmax, topK } from "./tensors";

const MODEL_ID = "Xenova/distilgpt2";

export interface Prediction {
  token: string;
  prob: number;
}

// Module-level state: lives as long as the worker, so the model is loaded ONCE.
let tokenizer: PreTrainedTokenizer | null = null;
let model: PreTrainedModel | null = null;
let backend: Backend = "wasm";

async function load(onProgress: (message: string) => void): Promise<{ backend: Backend }> {
  if (model && tokenizer) return { backend };

  const { AutoTokenizer, AutoModelForCausalLM } = await import("@huggingface/transformers");
  backend = await detectBackend();
  tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
  model = await AutoModelForCausalLM.from_pretrained(MODEL_ID, {
    device: backend,
    dtype: "q8",
    progress_callback: (info) => {
      if (info.status === "progress") {
        onProgress(`Downloading ${info.file}: ${info.progress.toFixed(0)}%`);
      }
    },
  });
  // Warm-up run: the first GPU run compiles shaders. Do it now so later timings are honest.
  onProgress("Warming up...");
  await forward("Hello");
  return { backend };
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

const api = { load, nextTokens, benchmark };
export type InferenceApi = typeof api;

Comlink.expose(api);
