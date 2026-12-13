/** Numerically stable softmax: subtract the max before exp so large logits don't overflow. */
export function softmax(logits: ArrayLike<number>): Float32Array {
  const out = new Float32Array(logits.length);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i]!);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i]! - max);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < out.length; i++) out[i]! /= sum;
  return out;
}

export interface TopKItem {
  index: number;
  value: number;
}

/** Indices and values of the k largest entries, sorted from largest to smallest. */
export function topK(values: ArrayLike<number>, k: number): TopKItem[] {
  const items: TopKItem[] = [];
  for (let i = 0; i < values.length; i++) items.push({ index: i, value: values[i]! });
  items.sort((a, b) => b.value - a.value);
  //items.sort((a, b) => a.value - b.value);
  return items.slice(0, Math.max(0, k));
}
