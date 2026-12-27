import { playwright } from "@vitest/browser-playwright";
import { defineConfig, defineProject } from "vitest/config";

/** Browser projects share one physical GPU: run them in order, one file at a time. */
const browserProject = (name: string, order: number, benchmark: string[] = []) =>
  defineProject({
    test: {
      name,
      include: [`tests/${name}/**/*.test.ts`],
      sequence: { groupOrder: order },
      fileParallelism: false,
      benchmark: { include: benchmark, retainSamples: true },
      browser: {
        enabled: true,
        headless: true,
        provider: playwright({ launchOptions: { channel: "chromium" } }),
        instances: [{ browser: "chromium" }],
      },
    },
  });

export default defineConfig({
  test: {
    projects: [
      {
        test: {
          name: "cpu",
          include: ["tests/cpu/**/*.test.ts"],
          // Node runs erasable TypeScript directly.
          experimental: { viteModuleRunner: false },
          benchmark: { include: [] },
        },
      },
      browserProject("gpu", 1, ["benchmarks/optics.bench.ts"]),
      browserProject("browser", 2, ["benchmarks/observation.bench.ts"]),
      {
        test: {
          name: "visual",
          benchmark: { include: [] },
          include: ["tests/visual/**/*.test.ts"],
          sequence: { groupOrder: 3 },
          experimental: { viteModuleRunner: false },
        },
      },
    ],
  },
});
