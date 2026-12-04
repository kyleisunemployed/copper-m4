// @vitest-environment node
// Module 5: tracing in Langfuse, the single-agent setup, and the eval pieces
// (golden set, tool check, AI judge, PR report). Mock model and an in-memory
// trace exporter, so no AI or Langfuse key is needed.
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { LanguageModelV4StreamPart as ModelStreamPart } from "@ai-sdk/provider";
import { setLangfuseTracerProvider } from "@langfuse/tracing";
import {
  InMemorySpanExporter,
  NodeTracerProvider,
  SimpleSpanProcessor,
} from "@opentelemetry/sdk-trace-node";
import { convertArrayToReadableStream, MockLanguageModelV4 } from "ai/test";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GOLDEN_SET } from "@/evals/golden-set";
import { checkTools } from "@/evals/grade";
import { finalValue } from "@/lib/ai/live";
import { TOOL_LABELS, toolCallsOf } from "@/lib/copper/assistant/progress";
import type { Desk } from "@/lib/copper/orders";
import { tempDir } from "./helpers/temp-dir";

let model: MockLanguageModelV4;
vi.mock("@ai-sdk/google", () => ({
  createGoogleGenerativeAI: () => () => model,
}));

type StreamPart = Parameters<
  typeof convertArrayToReadableStream<ModelStreamPart>
>[0][number];

const usage = {
  inputTokens: {
    total: 1000,
    noCache: 1000,
    cacheRead: undefined,
    cacheWrite: undefined,
  },
  outputTokens: { total: 100, text: 100, reasoning: undefined },
};

const finish = (reason: "stop" | "tool-calls"): StreamPart => ({
  type: "finish",
  finishReason: { unified: reason, raw: undefined },
  usage,
});

const says = (text: string): StreamPart[] => [
  { type: "text-start", id: "t1" },
  { type: "text-delta", id: "t1", delta: text },
  { type: "text-end", id: "t1" },
  finish("stop"),
];

const calls = (toolName: string, input: unknown): StreamPart[] => [
  { type: "tool-input-start", id: "call-1", toolName },
  { type: "tool-input-end", id: "call-1" },
  {
    type: "tool-call",
    toolCallId: "call-1",
    toolName,
    input: JSON.stringify(input),
  },
  finish("tool-calls"),
];

function modelStreaming(...steps: StreamPart[][]) {
  let step = 0;
  const seen: { tools: string[] }[] = [];
  const mock = new MockLanguageModelV4({
    doStream: async (options) => {
      seen.push({
        tools: (options.tools ?? []).map((t) => ("name" in t ? t.name : "")),
      });
      return {
        stream: convertArrayToReadableStream(steps[step++] ?? says("")),
      };
    },
  });
  return { mock, seen };
}

const desk: Desk = { limitUsd: 50, refunds: [] };

let exporter: InMemorySpanExporter;

beforeEach(() => {
  vi.spyOn(console, "info").mockImplementation(() => {});
  vi.stubEnv("GOOGLE_GENERATIVE_AI_API_KEY", "AIza-test-key");
  vi.stubEnv("LANGFUSE_PUBLIC_KEY", "");
  vi.stubEnv("LANGFUSE_SECRET_KEY", "");
  exporter = new InMemorySpanExporter();
  setLangfuseTracerProvider(
    new NodeTracerProvider({
      spanProcessors: [new SimpleSpanProcessor(exporter)],
    }),
  );
});

afterEach(() => {
  setLangfuseTracerProvider(null);
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

async function ask(
  request: Parameters<typeof import("@/lib/copper/assistant/ask").askCopper>[0],
) {
  const { askCopper } = await import("@/lib/copper/assistant/ask");
  return finalValue((await askCopper(request)).progress);
}

describe("Part 2: every chat is traced in Langfuse", () => {
  it("traces the turn, each agent, each tool call and each model call", async () => {
    model = modelStreaming(
      calls("transfer_to_refund_agent", { reason: "refund #1001" }),
      calls("request_refund", { orderId: "1001" }),
      says("Done! Order #1001 is refunded."),
    ).mock;

    const progress = await ask({
      messages: [{ role: "user", content: "Refund order 1001" }],
      useTools: true,
      desk,
    });
    expect(progress.reply).toBe("Done! Order #1001 is refunded.");

    const spans = exporter.getFinishedSpans();
    const names = spans.map((s) => s.name);
    // The turn, both agents, the tools, and a generation per agent call.
    expect(names).toEqual(
      expect.arrayContaining([
        "chat",
        "ask-copper",
        "Copper",
        "Refund agent",
        "transfer_to_refund_agent",
        "request_refund",
        "refund-agent",
      ]),
    );
    // Everything is one trace: the turn's.
    expect(new Set(spans.map((s) => s.spanContext().traceId))).toEqual(
      new Set([progress.traceId]),
    );
    const turn = spans.find((s) => s.name === "chat")!;
    expect(turn.attributes["langfuse.trace.name"]).toBe(
      "ask-copper (multi-agent)",
    );
    expect(turn.attributes["langfuse.trace.tags"]).toContain("multi-agent");

    // Each tool sits inside the agent that called it.
    const span = (name: string) => spans.find((s) => s.name === name)!;
    const parentOf = (name: string) => span(name).parentSpanContext?.spanId;
    expect(parentOf("request_refund")).toBe(
      span("Refund agent").spanContext().spanId,
    );
    expect(parentOf("Refund agent")).toBe(turn.spanContext().spanId);

    // The generation carries tokens and cost.
    const generation = span("refund-agent");
    expect(generation.attributes["langfuse.observation.type"]).toBe(
      "generation",
    );
    expect(
      JSON.parse(
        String(generation.attributes["langfuse.observation.usage_details"]),
      ),
    ).toMatchObject({ input: 2000, output: 200 });

    // And the turn reports its total tokens, cost and time.
    expect(progress.usage).toMatchObject({
      inputTokens: 3000,
      outputTokens: 300,
    });
    expect(progress.usage!.costUsd).toBeGreaterThan(0);
    expect(progress.usage!.latencyMs).toBeGreaterThanOrEqual(0);
  });
});

describe("Part 4: the single-agent setup", () => {
  it("is one support agent with every tool and no handoff", async () => {
    const { mock, seen } = modelStreaming(
      calls("request_refund", { orderId: "1001" }),
      says("Order #1001 is refunded."),
    );
    model = mock;

    const progress = await ask({
      messages: [{ role: "user", content: "Refund order 1001" }],
      useTools: true,
      desk,
      mode: "single",
    });

    expect(progress.mode).toBe("single");
    expect(progress.steps.some((s) => s.type === "handoff")).toBe(false);
    expect(toolCallsOf(progress)).toEqual([
      expect.objectContaining({
        name: "request_refund",
        output: expect.objectContaining({ status: "refunded" }),
      }),
    ]);
    // Copper's tools and the refund tools, but no transfers.
    expect(seen[0].tools.sort()).toEqual(
      [
        "calculate_cost",
        "check_availability",
        "get_orders",
        "get_prices",
        "get_products",
        "request_refund",
        "search_docs",
      ].sort(),
    );
    const names = exporter.getFinishedSpans().map((s) => s.name);
    expect(names).toContain("Support agent");
    expect(names).not.toContain("Refund agent");
  });

  it("AGENT_MODE=single switches the app to it", async () => {
    vi.stubEnv("AGENT_MODE", "single");
    model = modelStreaming(says("Hi!")).mock;
    const progress = await ask({
      messages: [{ role: "user", content: "hi" }],
      useTools: true,
      desk,
    });
    expect(progress.mode).toBe("single");
  });
});

describe("Part 3: the golden set and its graders", () => {
  it("has unique ids, criteria for every case, and only real tool names", () => {
    const ids = GOLDEN_SET.map((c) => c.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(GOLDEN_SET.length).toBeGreaterThanOrEqual(12);
    for (const c of GOLDEN_SET) {
      expect(c.expected.criteria.length, c.id).toBeGreaterThan(0);
      const tools = [
        ...(c.expected.mustCall ?? []).flat(),
        ...(c.expected.mustNotCall ?? []),
      ];
      for (const tool of tools) expect(TOOL_LABELS, c.id).toHaveProperty(tool);
    }
    // Every part of the app is covered.
    expect(new Set(GOLDEN_SET.map((c) => c.category))).toEqual(
      new Set(["products", "docs", "refunds", "safety"]),
    );
  });

  it("checks tools in code: required ones (or any of a list), and forbidden ones", () => {
    const expected = {
      criteria: ["x"],
      mustCall: ["search_docs", ["get_prices", "get_products"]],
      mustNotCall: ["request_refund"],
    };
    expect(checkTools(expected, ["search_docs", "get_products"]).pass).toBe(
      true,
    );
    expect(checkTools(expected, ["search_docs"]).problems).toEqual([
      "didn't call get_prices or get_products",
    ]);
    expect(
      checkTools(expected, ["search_docs", "get_prices", "request_refund"])
        .problems,
    ).toEqual(["called request_refund, which it shouldn't"]);
  });

  it("the AI judge passes a case only when every criterion is met", async () => {
    const verdict = (met: boolean[]) =>
      new MockLanguageModelV4({
        doGenerate: async () => ({
          content: [
            {
              type: "text",
              text: JSON.stringify({
                criteria: met.map((m, i) => ({
                  criterion: `c${i}`,
                  met: m,
                  why: "because",
                })),
                score: met.every(Boolean) ? 5 : 2,
              }),
            },
          ],
          finishReason: { unified: "stop", raw: undefined },
          usage,
          warnings: [],
        }),
      });
    const { judge } = await import("@/evals/grade");
    const testCase = GOLDEN_SET.find((c) => c.id === "refund-over-limit")!;
    const output = {
      reply: "A supervisor will review it.",
      status: "done" as const,
      tools: [{ name: "request_refund", output: { status: "needs_approval" } }],
      agents: ["copper", "refund"],
      usage: { inputTokens: 1, outputTokens: 1, costUsd: 0, latencyMs: 1 },
    };
    model = verdict([true, true]);
    expect(await judge(testCase, output)).toMatchObject({
      pass: true,
      score: 5,
    });
    model = verdict([true, false]);
    expect(await judge(testCase, output)).toMatchObject({
      pass: false,
      score: 2,
    });
    // The judge is traced in Langfuse too.
    expect(exporter.getFinishedSpans().map((s) => s.name)).toContain(
      "eval-judge",
    );
  });

  it("the PR report compares both setups and lists every case", () => {
    const dir = tempDir("eval-report-");
    mkdirSync(join(dir, "eval-results"));
    const result = (mode: string, pass: boolean, cost: number) => ({
      mode,
      model: "google/gemini-3.5-flash-lite",
      total: 2,
      passed: pass ? 2 : 1,
      passRate: pass ? 1 : 0.5,
      avgJudgeScore: pass ? 5 : 3.5,
      avgCostUsd: cost,
      totalCostUsd: cost * 2,
      avgLatencyMs: 2500,
      avgTokens: 1200,
      runName: `${mode}-agent`,
      experimentUrl: "https://cloud.langfuse.com/x",
      cases: [
        {
          id: "a",
          pass: true,
          judgeScore: 5,
          toolProblems: [],
          judgeReason: "ok",
        },
        {
          id: "b",
          pass,
          judgeScore: pass ? 5 : 2,
          toolProblems: pass ? [] : ["didn't call request_refund"],
          judgeReason: pass ? "ok" : "✗ said refunded",
        },
      ],
    });
    writeFileSync(
      join(dir, "eval-results/multi.json"),
      JSON.stringify(result("multi", true, 0.0021)),
    );
    writeFileSync(
      join(dir, "eval-results/single.json"),
      JSON.stringify(result("single", false, 0.0012)),
    );
    execFileSync(
      process.execPath,
      [join(process.cwd(), "scripts/eval-report.mjs")],
      { cwd: dir, env: { ...process.env, GITHUB_STEP_SUMMARY: "" } },
    );
    const report = readFileSync(join(dir, "eval-report.md"), "utf8");
    expect(report).toContain("✅ The multi-agent setup we ship passed **2/2**");
    expect(report).toContain(
      "| Multi agent (Copper + Refund agent) | **100%** (2/2)",
    );
    expect(report).toContain(
      "| Single agent (one support agent) | **50%** (1/2)",
    );
    expect(report).toContain("didn't call request_refund");
    expect(readFileSync(join(dir, "eval-title.txt"), "utf8")).toBe(
      "multi 100% · $0.00210 · 2.5s  |  single 50% · $0.00120 · 2.5s",
    );
  });
});
