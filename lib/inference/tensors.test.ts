import { describe, expect, it } from "vitest";
import { softmax, topK } from "@/lib/inference/tensors";

describe("softmax", () => {
  it("returns probabilities that sum to 1", () => {
    const probs = softmax([1, 2, 3, 4]);
    const sum = probs.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1, 6);
  });

  it("matches hand-computed values", () => {
    // softmax([0, ln 3]) = [1/4, 3/4]
    const probs = softmax([0, Math.log(3)]);
    expect(probs[0]).toBeCloseTo(0.25, 6);
    expect(probs[1]).toBeCloseTo(0.75, 6);
  });

  it("is stable for very large logits (no NaN or Infinity)", () => {
    const probs = softmax([1000, 1001, 1002]);
    for (const p of probs) expect(Number.isFinite(p)).toBe(true);
    expect(probs.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);
  });

  it("keeps the order of the inputs", () => {
    const probs = softmax([3, 1, 2]);
    expect(probs[0]).toBeGreaterThan(probs[2]!);
    expect(probs[2]).toBeGreaterThan(probs[1]!);
  });
});

describe("topK", () => {
  it("returns the k largest entries, largest first", () => {
    const result = topK([0.1, 0.5, 0.2, 0.9, 0.3], 3);
    expect(result).toEqual([
      { index: 3, value: 0.9 },
      { index: 1, value: 0.5 },
      { index: 4, value: 0.3 },
    ]);
  });

  it("returns everything when k is larger than the input", () => {
    expect(topK([2, 1], 10)).toHaveLength(2);
  });

  it("returns an empty list for k = 0", () => {
    expect(topK([1, 2, 3], 0)).toEqual([]);
  });

  it("works on a Float32Array, like real logits", () => {
    const result = topK(new Float32Array([0.25, 0.75]), 1);
    expect(result[0]?.index).toBe(1);
  });
});
