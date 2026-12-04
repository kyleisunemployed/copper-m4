"use server";

// The server action the Ask Copper chat calls. It streams the conversation to
// the model through callStream (lib/ai/call.ts), with or without the tools,
// and sends back each step as it happens, so the panel can show Copper
// thinking and using its tools.
// Module 4: on the Support page the chat also sends the Refund Console's
// "desk" (the auto-refund limit and the refunds so far) and which agent is
// talking. Copper can hand the conversation to the Refund agent, a second
// agent with its own instructions and tools, and the Refund agent can hand it
// back. The agent that ends the turn answers the next message too.
// Module 5: each turn is one Langfuse trace: a span per agent, a span per tool
// call and a generation per model call, with the turn's tokens, cost and time.
// AGENT_MODE=single (or `mode: "single"`) swaps the two agents for one support
// agent that has every tool, so the evals can compare the two setups.
import {
  type LangfuseAgent,
  type LangfuseTool,
  startObservation,
} from "@langfuse/tracing";
import { LangfuseOtelSpanAttributes } from "@langfuse/core";
import { context, trace } from "@opentelemetry/api";
import { hasToolCall, stepCountIs } from "ai";
import { callStream, THOUGHT_SUMMARIES } from "@/lib/ai/call";
import { flushTracing, startTracing } from "@/lib/ai/langfuse";
import { createLive, type Live } from "@/lib/ai/live";
import { defaultModel } from "@/lib/ai/models";
import { costUsd } from "@/lib/ai/pricing";
import {
  COPPER_HANDOFF,
  COPPER_INSTRUCTIONS,
  REFUND_AGENT_INSTRUCTIONS,
  SUPPORT_AGENT_INSTRUCTIONS,
} from "@/lib/copper/assistant/instructions";
import type {
  Agent,
  AgentMode,
  Progress,
  ToolStep,
} from "@/lib/copper/assistant/progress";
import {
  copperTools,
  refundAgentTools,
  supportAgentTools,
  transferToRefundAgent,
} from "@/lib/copper/assistant/tools";
import type { Desk } from "@/lib/copper/orders";

export type ChatMessage = { role: "user" | "assistant"; content: string };

export type AskCopperRequest = {
  messages: ChatMessage[];
  useTools: boolean;
  /** The Refund Console's limit and refunds (Support page only). */
  desk?: Desk;
  /** Who answers first: whoever ended the last turn. Copper by default. */
  agent?: Agent;
  /** Module 5: two agents (default) or one. AGENT_MODE sets the default. */
  mode?: AgentMode;
  /** Module 5: groups a conversation's turns in Langfuse. */
  sessionId?: string;
};

export type AskCopperResult = { progress: Live<Progress> };

/** At most this many model steps (tool calls plus the reply) per agent. */
const MAX_STEPS = 5;

/** Copper → Refund agent → Copper at most, so a turn can't bounce forever. */
const MAX_HANDOFFS = 2;

const HANDOFF_TOOLS: Record<string, Agent> = {
  transfer_to_refund_agent: "refund",
  transfer_to_copper: "copper",
};

// A handoff ends the agent's turn: the other agent answers.
const STOP = [
  stepCountIs(MAX_STEPS),
  hasToolCall("transfer_to_refund_agent", "transfer_to_copper"),
];

const SORRY = "Sorry, something went wrong on my end. Please try again.";

/** Module 5: AGENT_MODE=single switches the app to the one-agent version. */
function defaultMode(): AgentMode {
  return process.env.AGENT_MODE === "single" ? "single" : "multi";
}

/** The agent's name in Langfuse. */
function agentLabel(agent: Agent, mode: AgentMode, desk?: Desk): string {
  if (mode === "single" && desk) return "Support agent";
  return agent === "refund" ? "Refund agent" : "Copper";
}

/** One agent's call: its instructions and only its own tools. */
function agentCall(
  agent: Agent,
  messages: ChatMessage[],
  desk: Desk | undefined,
  mode: AgentMode,
  parent: LangfuseAgent,
) {
  // Module 5: one support agent with every tool and no handoff.
  if (mode === "single" && desk)
    return callStream(
      { module: 5, feature: "support-agent", parent },
      {
        messages,
        providerOptions: THOUGHT_SUMMARIES,
        instructions: SUPPORT_AGENT_INSTRUCTIONS,
        tools: supportAgentTools(desk),
        stopWhen: stepCountIs(MAX_STEPS),
      },
    );
  if (agent === "refund" && desk)
    return callStream(
      { module: 4, feature: "refund-agent", parent },
      {
        messages,
        providerOptions: THOUGHT_SUMMARIES,
        instructions: REFUND_AGENT_INSTRUCTIONS,
        tools: refundAgentTools(desk),
        stopWhen: STOP,
      },
    );
  return callStream(
    { module: 2, feature: "ask-copper", parent },
    {
      messages,
      providerOptions: THOUGHT_SUMMARIES,
      instructions: desk
        ? `${COPPER_INSTRUCTIONS}\n\n${COPPER_HANDOFF}`
        : COPPER_INSTRUCTIONS,
      tools: desk
        ? { ...copperTools, transfer_to_refund_agent: transferToRefundAgent }
        : copperTools,
      stopWhen: STOP,
    },
  );
}

export async function askCopper({
  messages,
  useTools,
  desk,
  agent = "copper",
  mode = defaultMode(),
  sessionId,
}: AskCopperRequest): Promise<AskCopperResult> {
  const { live, update, done } = createLive<Progress>();
  // The single agent is always the one answering; there's no one to hand to.
  const first: Agent = desk && useTools && mode === "multi" ? agent : "copper";
  const progress: Progress = {
    steps: [],
    reply: "",
    status: "working",
    agent: first,
    mode,
  };

  // Module 5: the turn's trace in Langfuse. Inside an eval it nests under the
  // eval's item; otherwise it starts a new trace.
  startTracing();
  const started = performance.now();
  const usage = { inputTokens: 0, outputTokens: 0, costUsd: 0 };
  const lastQuestion = messages.at(-1)?.content ?? "";
  const turn = startObservation(
    "chat",
    {
      input: { messages, desk, agent: first },
      metadata: { mode, useTools, page: desk ? "support" : "shop" },
    },
    { asType: "agent" },
  );
  turn.otelSpan.setAttributes({
    [LangfuseOtelSpanAttributes.TRACE_NAME]: `ask-copper (${mode}-agent)`,
    [LangfuseOtelSpanAttributes.TRACE_TAGS]: [
      `${mode}-agent`,
      desk ? "support-page" : "shop",
    ],
    [LangfuseOtelSpanAttributes.TRACE_INPUT]: lastQuestion,
    ...(sessionId && {
      [LangfuseOtelSpanAttributes.TRACE_SESSION_ID]: sessionId,
    }),
  });
  progress.traceId = turn.traceId;
  const toolSpans = new Map<string, LangfuseTool>();
  let agentSpan = turn as LangfuseAgent;
  // A fresh copy each time, so earlier updates never change underneath the
  // panel.
  const snapshot = (): Progress => ({
    ...progress,
    steps: progress.steps.map((step) => ({ ...step })),
  });
  // Tool call ids are per agent call, so each call's are kept apart.
  let call = 0;
  const toolStep = (id: string) =>
    progress.steps.find(
      (step): step is ToolStep =>
        step.type === "tool" && step.id === `${call}:${id}`,
    );

  /** Reads one agent's stream into progress. Returns who to hand off to. */
  async function follow(
    current: Agent,
    result: ReturnType<typeof callStream>,
  ): Promise<Agent | undefined> {
    let handoff: Agent | undefined;
    for await (const part of result.fullStream) {
      switch (part.type) {
        case "reasoning-delta": {
          const last = progress.steps.at(-1);
          if (last?.type === "thinking" && last.agent === current)
            last.text += part.text;
          else
            progress.steps.push({
              type: "thinking",
              text: part.text,
              agent: current,
            });
          break;
        }
        case "tool-input-start":
          progress.steps.push({
            type: "tool",
            id: `${call}:${part.id}`,
            agent: current,
            name: part.toolName,
            state: "calling",
          });
          break;
        case "tool-call": {
          toolSpans.set(
            `${call}:${part.toolCallId}`,
            agentSpan.startObservation(
              part.toolName,
              { input: part.input },
              { asType: "tool" },
            ),
          );
          const step = toolStep(part.toolCallId);
          if (step) step.input = part.input;
          else
            progress.steps.push({
              type: "tool",
              id: `${call}:${part.toolCallId}`,
              agent: current,
              name: part.toolName,
              state: "calling",
              input: part.input,
            });
          break;
        }
        case "tool-result": {
          toolSpans
            .get(`${call}:${part.toolCallId}`)
            ?.update({ output: part.output })
            .end();
          const step = toolStep(part.toolCallId);
          if (step) Object.assign(step, { output: part.output, state: "done" });
          if (part.toolName in HANDOFF_TOOLS)
            handoff = HANDOFF_TOOLS[part.toolName];
          break;
        }
        case "tool-error": {
          const step = toolStep(part.toolCallId);
          const message =
            part.error instanceof Error
              ? part.error.message
              : String(part.error);
          if (step) Object.assign(step, { output: message, state: "error" });
          toolSpans
            .get(`${call}:${part.toolCallId}`)
            ?.update({ level: "ERROR", statusMessage: message })
            .end();
          break;
        }
        case "text-delta":
          progress.reply += part.text;
          break;
        case "error":
          throw part.error;
        default:
          continue;
      }
      update(snapshot());
    }
    // Module 5: add this agent's tokens and cost to the turn's.
    const total = await result.totalUsage;
    const input = total.inputTokens ?? 0;
    const output = total.outputTokens ?? 0;
    usage.inputTokens += input;
    usage.outputTokens += output;
    usage.costUsd += costUsd(defaultModel(), input, output);
    return handoff;
  }

  /** Module 5: one agent's call, inside its own span in the trace. */
  async function runAgent(current: Agent): Promise<Agent | undefined> {
    agentSpan = turn.startObservation(
      agentLabel(current, mode, desk),
      { input: lastQuestion, metadata: { mode } },
      { asType: "agent" },
    );
    try {
      const handoff = await follow(
        current,
        agentCall(current, messages, desk, mode, agentSpan),
      );
      agentSpan.update({
        output: handoff ? { handedTo: handoff } : progress.reply,
      });
      return handoff;
    } catch (error) {
      agentSpan.update({ level: "ERROR", statusMessage: String(error) });
      throw error;
    } finally {
      agentSpan.end();
    }
  }

  // Read the stream in the background, so the panel gets the first update now.
  // Module 5: inside the turn's span, so tool calls and searches nest in it.
  const inTurn = trace.setSpan(context.active(), turn.otelSpan);
  void context.with(inTurn, async () => {
    try {
      if (!useTools) {
        // Without tools, send no instructions either: "always use your
        // tools" with no tools makes the model answer with nothing.
        await follow(
          "copper",
          callStream(
            { module: 2, feature: "ask-copper", parent: turn },
            { messages, providerOptions: THOUGHT_SUMMARIES },
          ),
        );
      } else {
        let current = first;
        for (let handoffs = 0; ; handoffs++) {
          const next = await runAgent(current);
          if (!next || next === current || handoffs >= MAX_HANDOFFS) break;
          progress.steps.push({ type: "handoff", from: current, to: next });
          progress.agent = current = next;
          progress.reply = "";
          call++;
          update(snapshot());
        }
      }
      progress.status = "done";
      if (!progress.reply.trim()) progress.reply = SORRY;
    } catch (error) {
      progress.status = "error";
      if (!progress.reply.trim()) progress.reply = SORRY;
      turn.update({ level: "ERROR", statusMessage: String(error) });
    }
    // Module 5: the turn's totals, on the panel's last update and in Langfuse.
    progress.usage = {
      ...usage,
      latencyMs: Math.round(performance.now() - started),
    };
    const tools = progress.steps.flatMap((step) =>
      step.type === "tool" ? [step.name] : [],
    );
    turn.update({
      output: { reply: progress.reply, agent: progress.agent, tools },
      metadata: { ...progress.usage },
    });
    turn.otelSpan.setAttribute(
      LangfuseOtelSpanAttributes.TRACE_OUTPUT,
      progress.reply,
    );
    turn.end();
    await flushTracing();
    done(snapshot());
  });

  return { progress: live };
}
