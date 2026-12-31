import { generateText, streamText } from "ai";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { z } from "zod";
import {
  getOptionalEnvValue,
  isHostedServerAuthMode,
} from "@/server/lib/runtime-env";
import {
  dropNullChoiceFields,
  getAgentModel,
  getResearchModel,
  interruptedGenerationCost,
  requireOpenRouterCostUsd,
} from "./openrouter";

vi.mock("@/server/lib/runtime-env", () => ({
  isHostedServerAuthMode: vi.fn(),
  isEveryAppServerAuthMode: async () => false,
  getOptionalEnvValue: vi.fn(async (name: string) =>
    name === "OPENROUTER_API_KEY" ? "test" : undefined,
  ),
  getRequiredEnvValue: vi.fn(async () => "test"),
}));

// A self-host's OPENROUTER_BASE_URL server reports token usage but no cost.
const noCost = { openrouter: { usage: { promptTokens: 10 } } };

afterEach(() => {
  vi.unstubAllGlobals();
});

beforeEach(() => {
  vi.mocked(isHostedServerAuthMode).mockResolvedValue(false);
  vi.mocked(getOptionalEnvValue).mockImplementation(async (name: string) =>
    name === "OPENROUTER_API_KEY" ? "test" : undefined,
  );
});

it("defaults agent chat and suggested questions to the latest GPT Luna", async () => {
  expect((await getAgentModel())?.modelId).toBe("~openai/gpt-luna-latest");
});

it("drops null message and delta fields from OpenAI-compatible responses", () => {
  expect(
    dropNullChoiceFields({
      choices: [
        {
          message: {
            role: "assistant",
            content: "ok",
            tool_calls: null,
            reasoning_content: null,
          },
          delta: {
            content: "hi",
            tool_calls: null,
          },
        },
      ],
    }),
  ).toEqual({
    choices: [
      {
        message: { role: "assistant", content: "ok" },
        delta: { content: "hi" },
      },
    ],
  });
});

it("applies OPENROUTER_BASE_URL and OPENROUTER_REASONING_EFFORT when configured", async () => {
  const env: Record<string, string> = {
    OPENROUTER_API_KEY: "test",
    OPENROUTER_BASE_URL: "https://llm.example.com/v1",
    OPENROUTER_MODEL: "custom/model",
    OPENROUTER_REASONING_EFFORT: "high",
  };
  vi.mocked(getOptionalEnvValue).mockImplementation(
    async (name: string) => env[name],
  );
  let capturedUrl = "";
  let capturedBody: Record<string, unknown> = {};
  vi.stubGlobal(
    "fetch",
    async (input: RequestInfo | URL, init?: RequestInit) => {
      capturedUrl =
        input instanceof Request ? input.url : input.toString();
      capturedBody = JSON.parse(String(init?.body ?? "{}")) as Record<
        string,
        unknown
      >;
      return Response.json({
        model: "custom/model",
        choices: [
          {
            index: 0,
            finish_reason: "stop",
            message: {
              role: "assistant",
              content: "Hello",
              tool_calls: null,
            },
          },
        ],
        usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 },
      });
    },
  );
  const model = await getResearchModel("low");
  const result = await generateText({ model, prompt: "hi", maxRetries: 0 });
  expect(result.text).toBe("Hello");
  expect(capturedUrl).toBe("https://llm.example.com/v1/chat/completions");
  expect(capturedBody.reasoning).toEqual({ effort: "high" });
});

it.each(["research", "suggestion", "chat"])(
  "uses the fallback's answer and cost after a hosted regional rejection for %s",
  async (kind) => {
    vi.mocked(isHostedServerAuthMode).mockResolvedValue(true);
    const requests: { model: string; provider?: unknown }[] = [];
    vi.stubGlobal("fetch", async (_url: string, init: { body: string }) => {
      const request = z
        .object({ model: z.string(), provider: z.unknown().optional() })
        .parse(JSON.parse(init.body));
      requests.push(request);
      if (requests.length === 1)
        return Response.json(
          {
            error: {
              code: 403,
              message: "This model is not available in your region.",
            },
          },
          { status: 403 },
        );
      const { model } = request;
      const usage = {
        prompt_tokens: 10,
        completion_tokens: 3,
        total_tokens: 13,
        cost: 0.002,
      };
      const message = { role: "assistant", content: "Which tools?" };
      const choice = { index: 0, finish_reason: "stop" };
      if (kind === "chat") {
        const chunk = {
          id: "gen-1",
          model,
          choices: [{ ...choice, delta: message }],
          usage,
        };
        return new Response(
          `data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`,
          { headers: { "content-type": "text/event-stream" } },
        );
      }
      return Response.json({
        model,
        choices: [{ ...choice, message }],
        usage,
      });
    });
    const model =
      kind === "research"
        ? await getResearchModel("low")
        : await getAgentModel();
    if (!model) throw new Error("Missing agent model");
    const options = {
      model,
      prompt: "Suggest a question",
      maxRetries: 0,
      ...(kind === "suggestion" && {
        providerOptions: { openrouter: { reasoning: { effort: "low" } } },
        maxOutputTokens: 384,
      }),
    };
    const result =
      kind === "chat" ? streamText(options) : await generateText(options);
    expect(await result.text).toBe("Which tools?");
    expect(requests).toEqual([
      { model: "~openai/gpt-luna-latest" },
      {
        model: "deepseek/deepseek-v4.1-flash-1214",
        provider: {
          data_collection: "deny",
          zdr: true,
          require_parameters: true,
          max_price: { prompt: 0.1, completion: 0.5 },
        },
      },
    ]);
    expect(await requireOpenRouterCostUsd(await result.providerMetadata)).toBe(
      0.002,
    );
  },
);

it("treats a missing cost as free off hosted, and refuses it on hosted", async () => {
  await expect(requireOpenRouterCostUsd(noCost)).resolves.toBe(0);
  vi.mocked(isHostedServerAuthMode).mockResolvedValue(true);
  await expect(requireOpenRouterCostUsd(noCost)).rejects.toThrow();
});

it("reconciles a cancelled hosted stream against its own generation", async () => {
  vi.mocked(isHostedServerAuthMode).mockResolvedValue(true);
  const request = vi.fn(async (url: URL) =>
    Response.json({
      data: { id: url.searchParams.get("id"), total_cost: 0.002 },
    }),
  );
  vi.stubGlobal("fetch", request);
  await expect(interruptedGenerationCost("gen-123")).resolves.toBe(0.002);
});
