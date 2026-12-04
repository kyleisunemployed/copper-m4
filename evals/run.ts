// Module 5: runs the golden set on one setup ("multi": Copper + the Refund
// agent, or "single": one support agent), grades every answer, and keeps the
// results in Langfuse as an experiment on the "ask-copper-golden" dataset.
// Both setups run on the same dataset, so Langfuse can compare them side by
// side: pass rate, judge scores, cost and time.
// Without Langfuse keys it still runs and grades; it just doesn't upload.
import { mkdirSync, writeFileSync } from "node:fs";
import { LangfuseClient } from "@langfuse/client";
import {
  flushTracing,
  isLangfuseConfigured,
  startTracing,
} from "@/lib/ai/langfuse";
import { finalValue } from "@/lib/ai/live";
import { defaultModel } from "@/lib/ai/models";
import { askCopper } from "@/lib/copper/assistant/ask";
import type { AgentMode } from "@/lib/copper/assistant/progress";
import { GOLDEN_SET, type GoldenCase } from "@/evals/golden-set";
import {
  type CaseOutput,
  checkTools,
  judge,
  toCaseOutput,
  type Verdict,
} from "@/evals/grade";

export const DATASET = "ask-copper-golden";

export type CaseResult = {
  id: string;
  category: GoldenCase["category"];
  pass: boolean;
  toolsPass: boolean;
  toolProblems: string[];
  judgePass: boolean;
  judgeScore: number;
  judgeReason: string;
  tools: string[];
  reply: string;
  costUsd: number;
  latencyMs: number;
  tokens: number;
  traceUrl?: string;
};

export type ModeResult = {
  mode: AgentMode;
  model: string;
  total: number;
  passed: number;
  passRate: number;
  avgJudgeScore: number;
  avgCostUsd: number;
  totalCostUsd: number;
  avgLatencyMs: number;
  avgTokens: number;
  experimentUrl?: string;
  runName: string;
  cases: CaseResult[];
};

/** Asks Ask Copper one golden question and waits for the whole answer. */
export async function runCase(
  testCase: GoldenCase,
  mode: AgentMode,
): Promise<CaseOutput> {
  const { messages, desk, agent } = testCase.input;
  const { progress } = await askCopper({
    messages,
    desk,
    agent,
    useTools: true,
    mode,
  });
  return toCaseOutput(await finalValue(progress));
}

type Graded = { tools: ReturnType<typeof checkTools>; verdict: Verdict };

/** Both checks. A judge that errors counts as a fail, with the reason. */
export async function grade(
  testCase: GoldenCase,
  output: CaseOutput,
): Promise<Graded> {
  const tools = checkTools(
    testCase.expected,
    output.tools.map((t) => t.name),
  );
  let verdict: Verdict;
  if (output.status !== "done") {
    verdict = {
      criteria: [],
      score: 1,
      pass: false,
    };
  } else {
    try {
      verdict = await judge(testCase, output);
    } catch (error) {
      verdict = {
        criteria: [
          {
            criterion: "judge ran",
            met: false,
            why: String(error).slice(0, 200),
          },
        ],
        score: 1,
        pass: false,
      };
    }
  }
  return { tools, verdict };
}

function judgeReason(verdict: Verdict, status: CaseOutput["status"]): string {
  if (status !== "done") return "The chat errored before replying.";
  const missed = verdict.criteria.filter((c) => !c.met);
  return missed.length
    ? missed.map((c) => `✗ ${c.criterion} (${c.why})`).join(" ")
    : "Met every criterion.";
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** Runs `task` on each item, `limit` at a time, in order. */
async function pool<T, R>(
  items: T[],
  limit: number,
  task: (item: T) => Promise<R>,
): Promise<R[]> {
  const results: R[] = new Array(items.length);
  let next = 0;
  await Promise.all(
    Array.from({ length: Math.min(limit, items.length) }, async () => {
      while (next < items.length) {
        const i = next++;
        results[i] = await task(items[i]);
      }
    }),
  );
  return results;
}

function summarize(
  mode: AgentMode,
  runName: string,
  cases: CaseResult[],
  experimentUrl?: string,
): ModeResult {
  const n = cases.length || 1;
  const sum = (f: (c: CaseResult) => number) =>
    cases.reduce((s, c) => s + f(c), 0);
  const passed = cases.filter((c) => c.pass).length;
  return {
    mode,
    model: defaultModel(),
    total: cases.length,
    passed,
    passRate: passed / n,
    avgJudgeScore: sum((c) => c.judgeScore) / n,
    avgCostUsd: sum((c) => c.costUsd) / n,
    totalCostUsd: sum((c) => c.costUsd),
    avgLatencyMs: sum((c) => c.latencyMs) / n,
    avgTokens: sum((c) => c.tokens) / n,
    experimentUrl,
    runName,
    cases,
  };
}

function caseResult(
  testCase: GoldenCase,
  output: CaseOutput,
  { tools, verdict }: Graded,
  traceUrl?: string,
): CaseResult {
  return {
    id: testCase.id,
    category: testCase.category,
    pass: tools.pass && verdict.pass,
    toolsPass: tools.pass,
    toolProblems: tools.problems,
    judgePass: verdict.pass,
    judgeScore: verdict.score,
    judgeReason: judgeReason(verdict, output.status),
    tools: output.tools.map((t) => t.name),
    reply: output.reply,
    costUsd: output.usage.costUsd,
    latencyMs: output.usage.latencyMs,
    tokens: output.usage.inputTokens + output.usage.outputTokens,
    traceUrl,
  };
}

/** Runs the whole golden set on one setup. */
export async function runEvals(mode: AgentMode): Promise<ModeResult> {
  const sha = (process.env.GITHUB_SHA ?? "local").slice(0, 7);
  const runName = `${mode}-agent · ${sha} · ${new Date().toISOString().slice(0, 16).replace("T", " ")}`;
  const concurrency = Number(process.env.EVAL_CONCURRENCY ?? 2);
  const byId = new Map(GOLDEN_SET.map((c) => [c.id, c]));

  if (!isLangfuseConfigured()) {
    const cases = await pool(GOLDEN_SET, concurrency, async (testCase) => {
      const output = await runCase(testCase, mode);
      return caseResult(testCase, output, await grade(testCase, output));
    });
    return summarize(mode, runName, cases);
  }

  startTracing();
  const langfuse = new LangfuseClient({
    publicKey: process.env.LANGFUSE_PUBLIC_KEY?.trim(),
    secretKey: process.env.LANGFUSE_SECRET_KEY?.trim(),
    baseUrl:
      process.env.LANGFUSE_BASE_URL?.trim() || "https://cloud.langfuse.com",
  });

  // The dataset: one item per golden case. Same ids each run, so it updates.
  try {
    await langfuse.api.datasets.create({
      name: DATASET,
      description:
        "Ask Copper golden set: customer questions and what a good answer does (Module 5).",
    });
  } catch {
    // Already there.
  }
  for (const testCase of GOLDEN_SET) {
    await langfuse.api.datasetItems.create({
      datasetName: DATASET,
      id: `ask-copper-${testCase.id}`,
      input: testCase.input,
      expectedOutput: testCase.expected,
      metadata: { caseId: testCase.id, category: testCase.category },
    });
  }
  // Langfuse may take a moment to list new items.
  let dataset = await langfuse.dataset.get(DATASET);
  for (
    let tries = 0;
    dataset.items.length < GOLDEN_SET.length && tries < 5;
    tries++
  ) {
    await sleep(2000);
    dataset = await langfuse.dataset.get(DATASET);
  }

  // Grades are kept here too, to build the pull request's report.
  const graded = new Map<string, { output: CaseOutput; graded: Graded }>();
  const caseOf = (metadata: unknown) =>
    byId.get((metadata as { caseId?: string } | undefined)?.caseId ?? "");

  const result = await dataset.runExperiment({
    name: `${mode}-agent`,
    runName,
    description:
      mode === "multi"
        ? "Two agents: Copper hands refunds to the Refund agent."
        : "One support agent with every tool and no handoff.",
    metadata: { mode, model: defaultModel(), commit: sha },
    maxConcurrency: concurrency,
    task: async (item) => {
      const testCase = caseOf(item.metadata);
      if (!testCase) throw new Error("Not a golden case");
      return runCase(testCase, mode);
    },
    evaluators: [
      async ({ output, metadata }) => {
        const testCase = caseOf(metadata);
        if (!testCase) return [];
        const caseOutput = output as CaseOutput;
        const g = await grade(testCase, caseOutput);
        graded.set(testCase.id, { output: caseOutput, graded: g });
        const pass = g.tools.pass && g.verdict.pass;
        return [
          {
            name: "passed",
            value: pass ? 1 : 0,
            comment: pass
              ? "Passed both checks."
              : [
                  ...g.tools.problems,
                  judgeReason(g.verdict, caseOutput.status),
                ].join(" "),
          },
          {
            name: "judge_score",
            value: g.verdict.score / 5,
            comment: judgeReason(g.verdict, caseOutput.status),
          },
          {
            name: "tools_correct",
            value: g.tools.pass ? 1 : 0,
            comment: g.tools.problems.join("; ") || "Called the right tools.",
          },
          { name: "cost_usd", value: caseOutput.usage.costUsd },
          { name: "latency_s", value: caseOutput.usage.latencyMs / 1000 },
        ];
      },
    ],
    runEvaluators: [
      async ({ itemResults }) => {
        const passes = itemResults.map(
          (r) => r.evaluations.find((e) => e.name === "passed")?.value ?? 0,
        ) as number[];
        const outputs = itemResults.map((r) => r.output as CaseOutput);
        const n = itemResults.length || 1;
        return [
          {
            name: "pass_rate",
            value: passes.reduce((a, b) => a + b, 0) / n,
          },
          {
            name: "avg_cost_usd",
            value: outputs.reduce((s, o) => s + (o?.usage.costUsd ?? 0), 0) / n,
          },
          {
            name: "avg_latency_s",
            value:
              outputs.reduce((s, o) => s + (o?.usage.latencyMs ?? 0), 0) /
              n /
              1000,
          },
        ];
      },
    ],
  });

  const cases: CaseResult[] = [];
  for (const item of result.itemResults) {
    const testCase = caseOf(item.item.metadata);
    const kept = testCase && graded.get(testCase.id);
    if (!testCase || !kept) continue;
    const traceUrl = item.traceId
      ? await langfuse.getTraceUrl(item.traceId).catch(() => undefined)
      : undefined;
    cases.push(caseResult(testCase, kept.output, kept.graded, traceUrl));
  }
  // A case whose chat threw never reaches the evaluator: count it as failed.
  for (const testCase of GOLDEN_SET)
    if (!cases.some((c) => c.id === testCase.id))
      cases.push({
        id: testCase.id,
        category: testCase.category,
        pass: false,
        toolsPass: false,
        toolProblems: ["the chat didn't finish"],
        judgePass: false,
        judgeScore: 1,
        judgeReason: "The chat errored before replying.",
        tools: [],
        reply: "",
        costUsd: 0,
        latencyMs: 0,
        tokens: 0,
      });

  await flushTracing(10_000);
  await langfuse.flush();
  return summarize(mode, runName, cases, result.experimentUrl);
}

/** Saves a setup's results for the report (scripts/eval-report.mjs). */
export function saveResult(result: ModeResult, dir = "eval-results"): string {
  mkdirSync(dir, { recursive: true });
  const file = `${dir}/${result.mode}.json`;
  writeFileSync(file, JSON.stringify(result, null, 2));
  return file;
}
