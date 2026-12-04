// Module 5: observability. Every AI call is traced in Langfuse: each chat is
// one trace, with a span for each agent, its tool calls, and a generation for
// each model call (tokens, cost and time).
// Tracing is optional, like every other service: without the three Langfuse
// keys nothing is sent and the app works the same.
import { LangfuseSpanProcessor } from "@langfuse/otel";
import { setLangfuseTracerProvider } from "@langfuse/tracing";
import { context } from "@opentelemetry/api";
import { AsyncLocalStorageContextManager } from "@opentelemetry/context-async-hooks";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";

export function isLangfuseConfigured(): boolean {
  return Boolean(
    process.env.LANGFUSE_PUBLIC_KEY?.trim() &&
    process.env.LANGFUSE_SECRET_KEY?.trim(),
  );
}

let provider: NodeTracerProvider | null | undefined;
let contextReady = false;

/**
 * Starts sending traces to Langfuse, once. Safe to call before every AI call.
 * Returns whether traces are being sent.
 */
export function startTracing(): boolean {
  // Keeps the current trace across awaits, so tool calls and embeddings land
  // inside the chat that made them.
  if (!contextReady) {
    contextReady = true;
    context.setGlobalContextManager(
      new AsyncLocalStorageContextManager().enable(),
    );
  }
  if (provider !== undefined) return provider !== null;
  if (!isLangfuseConfigured()) {
    provider = null;
    return false;
  }
  provider = new NodeTracerProvider({
    spanProcessors: [
      new LangfuseSpanProcessor({
        publicKey: process.env.LANGFUSE_PUBLIC_KEY?.trim(),
        secretKey: process.env.LANGFUSE_SECRET_KEY?.trim(),
        baseUrl:
          process.env.LANGFUSE_BASE_URL?.trim() || "https://cloud.langfuse.com",
        environment: process.env.CI
          ? "ci"
          : (process.env.VERCEL_ENV ?? "development"),
      }),
    ],
  });
  setLangfuseTracerProvider(provider);
  return true;
}

/** Sends any traces still waiting. Gives up after `ms` so a chat never hangs on it. */
export async function flushTracing(ms = 3000): Promise<void> {
  if (!provider) return;
  await Promise.race([
    provider.forceFlush().catch(() => {}),
    new Promise((resolve) => setTimeout(resolve, ms)),
  ]);
}
