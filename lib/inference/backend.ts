export type Backend = "webgpu" | "wasm";

/**
 * Returns "webgpu" if this browser can actually give us a GPU adapter,
 * otherwise "wasm" (CPU). navigator.gpu existing is not enough:
 * requestAdapter() can still return null (blocklisted GPU, no drivers).
 */
export async function detectBackend(): Promise<Backend> {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) return "wasm";
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return adapter ? "webgpu" : "wasm";
  } catch {
    return "wasm";
  }
}
