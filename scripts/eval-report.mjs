// npm run eval:report (Module 5): turns eval-results/*.json (written by
// `npm run eval`) into a Markdown report: single agent vs multi agent, then
// every case. CI puts it on the pull request (a comment, the job summary, and
// the "Eval scores" check). Writes eval-report.md and eval-title.txt.
import {
  appendFileSync,
  existsSync,
  readFileSync,
  writeFileSync,
} from "node:fs";

const MIN = Number(process.env.EVAL_MIN_PASS_RATE ?? 0.8);
const LABEL = {
  multi: "Multi agent (Copper + Refund agent)",
  single: "Single agent (one support agent)",
};

const results = ["multi", "single"]
  .map((mode) => `eval-results/${mode}.json`)
  .filter((file) => existsSync(file))
  .map((file) => JSON.parse(readFileSync(file, "utf8")));

const pct = (x) => `${Math.round(x * 100)}%`;
const usd = (x) => `$${x.toFixed(5)}`;
const secs = (ms) => `${(ms / 1000).toFixed(1)}s`;
const cell = (s) =>
  String(s ?? "")
    .replace(/\|/g, "\\|")
    .replace(/\s+/g, " ")
    .trim();

const lines = ["## 🧪 Ask Copper evals", ""];
if (!results.length) {
  lines.push(
    "No eval results: the eval run didn't finish. Open the **evals** job log to see why.",
  );
} else {
  const multi = results.find((r) => r.mode === "multi");
  if (multi)
    lines.push(
      multi.passRate >= MIN
        ? `✅ The multi-agent setup we ship passed **${multi.passed}/${multi.total}** (${pct(multi.passRate)}; the bar is ${pct(MIN)}).`
        : `❌ The multi-agent setup we ship passed **${multi.passed}/${multi.total}** (${pct(multi.passRate)}), under the ${pct(MIN)} bar, so this pull request can't merge.`,
      "",
    );
  lines.push(
    `Model: \`${results[0].model}\`. Judge: Gemini, grading each reply against the golden set's criteria; tools checked by code. A case passes only if both checks pass.`,
    "",
    "| Setup | Pass rate | Avg judge score (1-5) | Avg cost per chat | Avg time per chat | Avg tokens | Langfuse |",
    "|---|---|---|---|---|---|---|",
    ...results.map(
      (r) =>
        `| ${LABEL[r.mode]} | **${pct(r.passRate)}** (${r.passed}/${r.total}) | ${r.avgJudgeScore.toFixed(2)} | ${usd(r.avgCostUsd)} | ${secs(r.avgLatencyMs)} | ${Math.round(r.avgTokens)} | ${r.experimentUrl ? `[experiment](${r.experimentUrl})` : "not uploaded"} |`,
    ),
    "",
  );
  const ids = [...new Set(results.flatMap((r) => r.cases.map((c) => c.id)))];
  lines.push(
    "<details><summary>Every case</summary>",
    "",
    `| Case | ${results.map((r) => r.mode).join(" | ")} | Why it failed |`,
    `|---|${results.map(() => "---").join("|")}|---|`,
  );
  for (const id of ids) {
    const row = results.map((r) => r.cases.find((c) => c.id === id));
    const marks = row.map((c) =>
      !c
        ? "–"
        : `${c.pass ? "✅" : "❌"} ${c.judgeScore}/5${c.traceUrl ? ` [trace](${c.traceUrl})` : ""}`,
    );
    const why = row
      .map((c, i) =>
        c && !c.pass
          ? `**${results[i].mode}:** ${cell([...c.toolProblems, c.judgeReason].join(" "))}`
          : "",
      )
      .filter(Boolean)
      .join("<br>");
    lines.push(`| \`${id}\` | ${marks.join(" | ")} | ${why} |`);
  }
  lines.push("", "</details>");
}

const report = lines.join("\n") + "\n";
writeFileSync("eval-report.md", report);
const title = results.length
  ? results
      .map(
        (r) =>
          `${r.mode} ${pct(r.passRate)} · ${usd(r.avgCostUsd)} · ${secs(r.avgLatencyMs)}`,
      )
      .join("  |  ")
  : "No eval results";
writeFileSync("eval-title.txt", title);
if (process.env.GITHUB_STEP_SUMMARY)
  appendFileSync(process.env.GITHUB_STEP_SUMMARY, report);
console.log(report);
