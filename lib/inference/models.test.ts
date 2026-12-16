import { describe, expect, it } from "vitest";
import { DEFAULT_TEXT_MODEL, MODELS, getModel } from "@/lib/inference/models";

describe("model registry", () => {
  it("has a default text model that exists and is a text model", () => {
    expect(getModel(DEFAULT_TEXT_MODEL).lab).toBe("text");
  });

  it("every model has a Hub id in owner/name form and a positive size", () => {
    for (const model of Object.values(MODELS)) {
      expect(model.hubId).toMatch(/^[\w.-]+\/[\w.-]+$/);
      expect(model.approxSizeMB).toBeGreaterThan(0);
    }
  });
});
