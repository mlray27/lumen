// The model registry: one place that lists every model the app can load.
// Components and the worker look models up here by id instead of hard-coding Hub names.

export type ModelDtype = "fp32" | "fp16" | "q8";

export interface ModelInfo {
  /** Hugging Face Hub repo that hosts the ONNX files. */
  hubId: string;
  /** Human-readable name for the UI. */
  label: string;
  lab: "text" | "vision";
  dtype: ModelDtype;
  /** Approximate download size of the ONNX weights for this dtype, in MB. */
  approxSizeMB: number;
  params: string;
}

export const MODELS = {
  distilgpt2: {
    hubId: "Xenova/distilgpt2",
    label: "DistilGPT-2",
    lab: "text",
    dtype: "q8",
    approxSizeMB: 85,
    params: "82M",
  },
} as const satisfies Record<string, ModelInfo>;

export type ModelId = keyof typeof MODELS;

export const DEFAULT_TEXT_MODEL: ModelId = "distilgpt2";

export function getModel(id: ModelId): ModelInfo {
  return MODELS[id];
}
