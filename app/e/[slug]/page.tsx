import { Suspense } from "react";
import { PagePlaceholder } from "@/components/layout/page-placeholder";

export default function SharedExperimentPage({ params }: PageProps<"/e/[slug]">) {
  return (
    <Suspense fallback={<p>Loading experiment...</p>}>
      <ExperimentTitle params={params} />
    </Suspense>
  );
}

async function ExperimentTitle({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  return (
    <PagePlaceholder
      title={`Experiment ${slug}`}
      description="A shared experiment will load here. Coming in week 5."
    />
  );
}
