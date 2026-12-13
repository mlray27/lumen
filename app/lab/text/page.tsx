import { NextTokenDemo } from "@/components/lab/next-token-demo";
import { PagePlaceholder } from "@/components/layout/page-placeholder";

export default function TextLabPage() {
  return (
    <>
      <PagePlaceholder
        title="Text lab"
        description="Week 1 demo: distilgpt2 running in your browser. The full explorer comes in week 2."
      />
      <NextTokenDemo />
    </>
  );
}
