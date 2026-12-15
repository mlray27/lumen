// Main-thread side. Components import from here, never from worker.ts directly.
import * as Comlink from "comlink";
import type { InferenceApi } from "./worker";

let remote: Comlink.Remote<InferenceApi> | null = null;

/** Returns a typed proxy to the worker, creating the worker on first use (browser only). */
export function getInferenceWorker(): Comlink.Remote<InferenceApi> {
  if (typeof window === "undefined") {
    throw new Error("The inference worker can only run in the browser.");
  }
  if (!remote) {
    const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    remote = Comlink.wrap<InferenceApi>(worker);
  }
  return remote;
}

export { Comlink };
