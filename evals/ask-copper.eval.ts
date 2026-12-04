// @vitest-environment node
// Module 5: `npm run eval`. Runs the golden set on both setups, saves the
// results to eval-results/ for the pull request report, and fails when the
// two-agent setup (the one we ship) passes fewer than EVAL_MIN_PASS_RATE of
// the cases (80% by default). The single agent is measured, not gated.
import { existsSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { runEvals, saveResult } from "@/evals/run";
import type { AgentMode } from "@/lib/copper/assistant/progress";

if (existsSync(".env.local")) process.loadEnvFile(".env.local");

const MIN_PASS_RATE = Number(process.env.EVAL_MIN_PASS_RATE ?? 0.8);
const SHIPPED: AgentMode = "multi";
const modes = (process.env.EVAL_MODES ?? "multi,single")
  .split(",")
  .map((m) => m.trim())
  .filter((m): m is AgentMode => m === "multi" || m === "single");

describe("Ask Copper golden-set evals", () => {
  it("has a Gemini key (add GOOGLE_GENERATIVE_AI_API_KEY)", () => {
    expect(process.env.GOOGLE_GENERATIVE_AI_API_KEY).toBeTruthy();
  });

  for (const mode of modes) {
    it(`${mode}-agent passes the golden set`, async () => {
      const result = await runEvals(mode);
      saveResult(result);
      const pct = (x: number) => `${Math.round(x * 100)}%`;
      console.info(
        `[eval] ${mode}-agent: ${result.passed}/${result.total} passed (${pct(result.passRate)}), ` +
          `avg $${result.avgCostUsd.toFixed(5)} and ${(result.avgLatencyMs / 1000).toFixed(1)}s per chat`,
      );
      for (const c of result.cases.filter((c) => !c.pass))
        console.info(
          `[eval]   ✗ ${c.id}: ${[...c.toolProblems, c.judgeReason].join(" ")}`,
        );
      if (mode === SHIPPED)
        expect(
          result.passRate,
          `${mode}-agent pass rate ${pct(result.passRate)} is under ${pct(MIN_PASS_RATE)}`,
        ).toBeGreaterThanOrEqual(MIN_PASS_RATE);
    }, 900_000);
  }
});
