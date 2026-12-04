import { createGoogleGenerativeAI } from "@ai-sdk/google";
import { embedMany, generateText, Output, streamText } from "ai";
import type { z } from "zod";
import {
  defaultModel,
  EMBEDDING_DIMENSIONS,
  EMBEDDING_MODEL,
  MODELS,
  type ModelId,
} from "@/lib/ai/models";
import { startTracing } from "@/lib/ai/langfuse";
import { costUsd, PRICING } from "@/lib/ai/pricing";
import {
  type LangfuseAgent,
  type LangfuseGeneration,
  type LangfuseSpan,
  startObservation,
} from "@langfuse/tracing";

// Every model call in the app goes through this file, so each one is logged
// with its tokens, cost and how long it took. The log goes to the terminal
// running the app, as a line starting "[ai_calls]".
// Module 5: each call is also a "generation" in Langfuse (lib/ai/langfuse.ts),
// with its input, output, tokens, cost and time, inside the chat's trace.

export class AiNotConfiguredError extends Error {
  constructor() {
    super(
      "Set up AI to use this feature: add GOOGLE_GENERATIVE_AI_API_KEY to .env.local.",
    );
    this.name = "AiNotConfiguredError";
  }
}

export function isAiConfigured(): boolean {
  return Boolean(process.env.GOOGLE_GENERATIVE_AI_API_KEY);
}

/** Which module and feature made the call, for the ai_calls log. */
export type CallInfo = {
  module: number;
  feature: string;
  model?: ModelId;
  /** Module 5: the Langfuse span this call belongs to (an agent, say). */
  parent?: LangfuseAgent | LangfuseSpan;
};

// Omit that keeps generateText's "prompt or messages" union intact.
type DistributiveOmit<T, K extends PropertyKey> = T extends unknown
  ? Omit<T, K>
  : never;
type TextOptions = DistributiveOmit<
  Parameters<typeof generateText>[0],
  "model" | "output"
>;

export type AiCallRow = {
  module: number;
  feature: string;
  model: ModelId | typeof EMBEDDING_MODEL;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd: number | null;
  latency_ms: number;
  ok: boolean;
  created_at: string;
};

function google() {
  const googleKey = process.env.GOOGLE_GENERATIVE_AI_API_KEY?.trim();
  if (!googleKey) throw new AiNotConfiguredError();
  return createGoogleGenerativeAI({ apiKey: googleKey });
}

/** Google's own name for a model, like "gemini-3.5-flash-lite". */
function googleId(model: ModelId): string {
  const entry = MODELS.find((m) => m.id === model);
  return entry && "googleId" in entry
    ? entry.googleId
    : model.slice("google/".length);
}

function languageModel(model: ModelId) {
  return google()(googleId(model));
}

/** Module 5: starts the Langfuse generation for one model call. */
function startGeneration(
  info: CallInfo,
  model: ModelId,
  input: unknown,
): LangfuseGeneration {
  startTracing();
  const attributes = {
    model: googleId(model),
    input,
    metadata: { module: info.module, feature: info.feature },
  };
  return info.parent
    ? info.parent.startObservation(info.feature, attributes, {
        asType: "generation",
      })
    : startObservation(info.feature, attributes, { asType: "generation" });
}

/** Module 5: ends it with the output, tokens and cost (or the error). */
function endGeneration(
  generation: LangfuseGeneration,
  model: ModelId,
  result:
    | { ok: true; usage?: Usage; output?: unknown }
    | { ok: false; error: unknown },
): void {
  if (!result.ok) {
    generation
      .update({
        level: "ERROR",
        statusMessage:
          result.error instanceof Error
            ? result.error.message
            : String(result.error),
      })
      .end();
    return;
  }
  const input = result.usage?.inputTokens ?? 0;
  const output = result.usage?.outputTokens ?? 0;
  const price = PRICING[model];
  generation
    .update({
      output: result.output,
      usageDetails: { input, output, total: input + output },
      costDetails: {
        input: (input * price.input) / 1_000_000,
        output: (output * price.output) / 1_000_000,
        total: costUsd(model, input, output),
      },
    })
    .end();
}

/** What the model was given, for the trace. */
function inputOf(options: {
  instructions?: unknown;
  system?: unknown;
  messages?: unknown;
  prompt?: unknown;
}) {
  return {
    instructions: options.instructions ?? options.system,
    messages: options.messages ?? options.prompt,
  };
}

/** Prints one line per model call, so the cost and time are visible. */
async function logCall(row: AiCallRow): Promise<void> {
  console.info("[ai_calls]", JSON.stringify(row));
}

type Usage = { inputTokens?: number; outputTokens?: number };

/** Builds the ai_calls row for a call that started at `started`. */
function rowFor(info: CallInfo, model: ModelId, started: number) {
  return (ok: boolean, usage?: Usage): AiCallRow => {
    const input = usage?.inputTokens ?? null;
    const output = usage?.outputTokens ?? null;
    return {
      module: info.module,
      feature: info.feature,
      model,
      input_tokens: input,
      output_tokens: output,
      cost_usd:
        input !== null && output !== null
          ? costUsd(model, input, output)
          : null,
      latency_ms: Math.round(performance.now() - started),
      ok,
      created_at: new Date().toISOString(),
    };
  };
}

async function tracked<
  T extends { usage: Usage; text?: string; output?: unknown },
>(
  info: CallInfo,
  input: unknown,
  run: (model: ModelId) => Promise<T>,
): Promise<T> {
  const model = info.model ?? defaultModel();
  const row = rowFor(info, model, performance.now());
  const generation = startGeneration(info, model, input);
  try {
    const result = await run(model);
    await logCall(row(true, result.usage));
    endGeneration(generation, model, {
      ok: true,
      usage: result.usage,
      output: result.output ?? result.text,
    });
    return result;
  } catch (error) {
    if (!(error instanceof AiNotConfiguredError)) await logCall(row(false));
    endGeneration(generation, model, { ok: false, error });
    throw error;
  }
}

/** Generates text. Example: callText({ module: 3, feature: "support-answer" }, { prompt }) */
export async function callText(info: CallInfo, options: TextOptions) {
  return tracked(info, inputOf(options), (model) =>
    generateText({ ...options, model: languageModel(model) }),
  );
}

/** Generates an object that matches a zod schema; read it from `result.output`. */
export async function callObject<Schema extends z.ZodType>(
  info: CallInfo,
  options: TextOptions & { schema: Schema },
) {
  const { schema, ...rest } = options;
  const result = await tracked(info, inputOf(rest), (model) =>
    generateText({
      ...rest,
      model: languageModel(model),
      output: Output.object({ schema }),
    }),
  );
  // Spreading `rest` loses generateText's output type; Output.object has
  // already validated it against `schema`, so restore the type here.
  return result as typeof result & { output: z.infer<Schema> };
}

/**
 * Embeds many texts in one go; read `result.embeddings` (same order as `values`).
 * Example: callEmbedMany({ module: 3, feature: "embed-docs" }, passages)
 */
export async function callEmbedMany(
  info: Omit<CallInfo, "model">,
  values: string[],
) {
  const started = performance.now();
  // Module 5: traced as an embedding, inside whatever chat asked for it.
  startTracing();
  const embedding = info.parent
    ? info.parent.startObservation(
        info.feature,
        { model: EMBEDDING_MODEL, input: values },
        { asType: "embedding" },
      )
    : startObservation(
        info.feature,
        { model: EMBEDDING_MODEL, input: values },
        { asType: "embedding" },
      );
  // Google doesn't report tokens for embeddings, so tokens and cost are null.
  const log = (ok: boolean) =>
    logCall({
      module: info.module,
      feature: info.feature,
      model: EMBEDDING_MODEL,
      input_tokens: null,
      output_tokens: null,
      cost_usd: null,
      latency_ms: Math.round(performance.now() - started),
      ok,
      created_at: new Date().toISOString(),
    });
  try {
    const result = await embedMany({
      model: google().embedding(EMBEDDING_MODEL.slice("google/".length)),
      values,
      providerOptions: {
        google: { outputDimensionality: EMBEDDING_DIMENSIONS },
      },
    });
    await log(true);
    embedding
      .update({ output: `${result.embeddings.length} embedding(s)` })
      .end();
    return result;
  } catch (error) {
    if (!(error instanceof AiNotConfiguredError)) await log(false);
    embedding.update({ level: "ERROR", statusMessage: String(error) }).end();
    throw error;
  }
}

type StreamOptions = DistributiveOmit<
  Parameters<typeof streamText>[0],
  "model" | "output" | "onFinish" | "onError"
>;

/**
 * Streams a reply: read `result.fullStream` to see each step as it happens
 * (thinking, tool calls, tool results, text). Logged to ai_calls when it ends.
 * Example: callStream({ module: 2, feature: "ask-copper" }, { messages })
 */
export function callStream(info: CallInfo, options: StreamOptions) {
  const model = info.model ?? defaultModel();
  const row = rowFor(info, model, performance.now());
  const generation = startGeneration(info, model, inputOf(options));
  return streamText({
    ...options,
    model: languageModel(model),
    onFinish: ({ totalUsage, text }) => {
      endGeneration(generation, model, {
        ok: true,
        usage: totalUsage,
        output: text,
      });
      return logCall(row(true, totalUsage));
    },
    onError: ({ error }) => {
      endGeneration(generation, model, { ok: false, error });
      return logCall(row(false));
    },
  });
}

// Asking for some thinking (rather than letting the model decide) is what
// makes Gemini write a summary even for an easy question.
const THINKING = { includeThoughts: true, thinkingBudget: 1024 };

/**
 * Asks Gemini to include a summary of its thinking in the stream (as
 * reasoning parts). Other models ignore it. Pass as `providerOptions`.
 */
export const THOUGHT_SUMMARIES = {
  google: { thinkingConfig: THINKING },
};
