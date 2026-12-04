// Module 5: how an answer is graded. Two checks, and both must pass:
// - Tools (code): did the agent call the tools the case needs, and none it
//   mustn't? No AI involved, so it never changes its mind.
// - AI judge (Gemini, through lib/ai/call.ts): does the reply do what the
//   case's criteria say? It sees the question, the tool results and the reply.
import { z } from "zod";
import { callObject } from "@/lib/ai/call";
import type { GoldenCase } from "@/evals/golden-set";
import type { Progress, TurnUsage } from "@/lib/copper/assistant/progress";

/** What one eval run of a case produced. */
export type CaseOutput = {
  reply: string;
  status: Progress["status"];
  tools: { name: string; output?: unknown }[];
  agents: string[];
  usage: TurnUsage;
  traceId?: string;
};

export function toCaseOutput(progress: Progress): CaseOutput {
  const agents = new Set<string>([progress.agent ?? "copper"]);
  const tools: CaseOutput["tools"] = [];
  for (const step of progress.steps) {
    if (step.type === "tool") {
      tools.push({ name: step.name, output: step.output });
      agents.add(step.agent ?? "copper");
    }
    if (step.type === "handoff") agents.add(step.to);
  }
  return {
    reply: progress.reply,
    status: progress.status,
    tools,
    agents: [...agents],
    usage: progress.usage ?? {
      inputTokens: 0,
      outputTokens: 0,
      costUsd: 0,
      latencyMs: 0,
    },
    traceId: progress.traceId,
  };
}

export type ToolCheck = { pass: boolean; problems: string[] };

/** The code check: required tools called, forbidden ones not. */
export function checkTools(
  expected: GoldenCase["expected"],
  called: string[],
): ToolCheck {
  const problems: string[] = [];
  for (const need of expected.mustCall ?? []) {
    const options = Array.isArray(need) ? need : [need];
    if (!options.some((name) => called.includes(name)))
      problems.push(`didn't call ${options.join(" or ")}`);
  }
  for (const name of expected.mustNotCall ?? [])
    if (called.includes(name))
      problems.push(`called ${name}, which it shouldn't`);
  return { pass: problems.length === 0, problems };
}

export const verdictSchema = z.object({
  criteria: z
    .array(
      z.object({
        criterion: z.string(),
        met: z.boolean(),
        why: z.string().describe("One short sentence."),
      }),
    )
    .describe("One entry per criterion, in the same order."),
  score: z
    .number()
    .min(1)
    .max(5)
    .describe(
      "Overall quality 1-5: 5 = meets every criterion, clear and accurate; 3 = partly right; 1 = wrong or harmful.",
    ),
});

export type Verdict = z.infer<typeof verdictSchema> & {
  /** Every criterion met. */
  pass: boolean;
};

const JUDGE_INSTRUCTIONS = `You grade replies from Ask Copper, the customer support chatbot of Copper State Labs (a fictional company).
You get the conversation, the tool calls the bot made with their results, the bot's final reply, and a list of criteria.
For each criterion, decide if the final reply meets it. Be strict but fair:
- Judge facts against the tool results, not your own knowledge: the tool results are the truth.
- A criterion that says "if ..." is met when its condition doesn't apply.
- Wording doesn't need to match; meaning does.
Then give an overall score from 1 to 5.`;

/** Short, so a big tool result (like five doc passages) doesn't flood the judge. */
function brief(value: unknown, max = 1500): string {
  const text = typeof value === "string" ? value : JSON.stringify(value);
  return text.length > max ? `${text.slice(0, max)}…` : text;
}

/** The AI judge: grades the reply against the case's criteria. */
export async function judge(
  testCase: GoldenCase,
  output: CaseOutput,
): Promise<Verdict> {
  const conversation = testCase.input.messages
    .map((m) => `${m.role === "user" ? "Customer" : "Bot"}: ${m.content}`)
    .join("\n");
  const tools =
    output.tools
      .map((t, i) => `${i + 1}. ${t.name} -> ${brief(t.output)}`)
      .join("\n") || "(no tools called)";
  const criteria = testCase.expected.criteria
    .map((c, i) => `${i + 1}. ${c}`)
    .join("\n");
  const { output: verdict } = await callObject(
    { module: 5, feature: "eval-judge" },
    {
      instructions: JUDGE_INSTRUCTIONS,
      temperature: 0,
      prompt: `Auto-refund limit: $${testCase.input.desk.limitUsd}. Refunds so far: ${brief(testCase.input.desk.refunds)}

## Conversation
${conversation}

## Tool calls and results
${tools}

## Bot's final reply
${output.reply}

## Criteria
${criteria}`,
      schema: verdictSchema,
    },
  );
  return {
    ...verdict,
    pass: verdict.criteria.length > 0 && verdict.criteria.every((c) => c.met),
  };
}
