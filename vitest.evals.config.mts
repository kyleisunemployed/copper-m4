import { defineConfig } from "vitest/config";

// Module 5: the golden-set evals (`npm run eval`). Real Gemini calls, so
// they're kept out of `npm test` and run one file at a time.
export default defineConfig({
  resolve: { tsconfigPaths: true },
  test: {
    environment: "node",
    include: ["evals/**/*.eval.ts"],
    testTimeout: 900_000,
    fileParallelism: false,
  },
});
