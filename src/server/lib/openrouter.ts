import { ConfigurationError, createGatewayFetch } from "@every-app/sdk/server";
import {
  createOpenRouter,
  type LanguageModelV4,
  type OpenRouterChatSettings,
  type OpenRouterProvider,
} from "@openrouter/ai-sdk-provider";
import { APICallError, wrapLanguageModel } from "ai";
import { z } from "zod";
import { gatewayCallFor } from "@/server/lib/gateway-attribution";
import {
  getOptionalEnvValue,
  getRequiredEnvValue,
  isEveryAppServerAuthMode,
  getWorkersEnv,
  isHostedServerAuthMode,
} from "@/server/lib/runtime-env";

const GPT_LUNA = "~openai/gpt-luna-latest";
const DEEPSEEK_FLASH = "deepseek/deepseek-v4.1-flash-1214";

/** Reasoning efforts an OpenRouter-compatible chat API accepts. */
export type ReasoningEffort = "minimal" | "low" | "medium" | "high" | "max";
const REASONING_EFFORTS: readonly ReasoningEffort[] = [
  "minimal",
  "low",
  "medium",
  "high",
  "max",
];

/** OPENROUTER_REASONING_EFFORT, when it names a valid effort. */
async function reasoningEffortOverride(): Promise<ReasoningEffort | undefined> {
  const value = (
    await getOptionalEnvValue("OPENROUTER_REASONING_EFFORT")
  )?.trim();
  if (!value) return undefined;
  const effort = REASONING_EFFORTS.find((name) => name === value);
  if (effort) return effort;
  console.warn(
    `[openrouter] ignoring OPENROUTER_REASONING_EFFORT=${value}; use one of ${REASONING_EFFORTS.join(", ")}`,
  );
  return undefined;
}

// The gateway holds the key. Its binding handles this URL without resolving
// the placeholder host.
const GATEWAY_BASE_URL =
  "https://every-app-gateway.invalid/api/ai/openrouter/api/v1";

/**
 * OpenAI-compatible providers send `null` for absent message fields (for
 * example `tool_calls: null` and `reasoning_content: null`), which the
 * OpenRouter SDK's response schema rejects as "Invalid JSON response". Drop
 * null fields from each choice's message (JSON) and delta (event stream).
 */
export const compatibleProviderFetch: typeof fetch = async (input, init) => {
  const response = await fetch(input, init);
  const type = response.headers.get("content-type") ?? "";
  if (!response.ok || !response.body) return response;
  const headers = new Headers(response.headers);
  headers.delete("content-length");
  headers.delete("content-encoding");
  const init2 = {
    status: response.status,
    statusText: response.statusText,
    headers,
  };
  if (type.includes("application/json")) {
    const body: unknown = await response.json();
    return new Response(JSON.stringify(dropNullChoiceFields(body)), init2);
  }
  if (type.includes("text/event-stream")) {
    return new Response(normalizeEventStream(response.body), init2);
  }
  return response;
};

export function dropNullChoiceFields(body: unknown): unknown {
  if (typeof body !== "object" || body === null) return body;
  const choices = (body as { choices?: unknown }).choices;
  if (!Array.isArray(choices)) return body;
  for (const choice of choices) {
    if (typeof choice !== "object" || choice === null) continue;
    for (const field of ["message", "delta"]) {
      const part = (choice as Record<string, unknown>)[field];
      if (typeof part !== "object" || part === null) continue;
      const record = part as Record<string, unknown>;
      for (const key of Object.keys(record)) {
        if (record[key] === null) delete record[key];
      }
    }
  }
  return body;
}

function normalizeEventStream(
  body: ReadableStream<Uint8Array>,
): ReadableStream<Uint8Array> {
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  let buffer = "";
  const rewrite = (line: string) => {
    if (!line.startsWith("data:")) return line;
    const data = line.slice(5).trim();
    if (!data || data === "[DONE]") return line;
    try {
      return `data: ${JSON.stringify(dropNullChoiceFields(JSON.parse(data)))}`;
    } catch {
      return line;
    }
  };
  return body.pipeThrough(
    new TransformStream<Uint8Array, Uint8Array>({
      transform(chunk, controller) {
        buffer += decoder.decode(chunk, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        if (lines.length) {
          controller.enqueue(
            encoder.encode(lines.map(rewrite).join("\n") + "\n"),
          );
        }
      },
      flush(controller) {
        buffer += decoder.decode();
        if (buffer) controller.enqueue(encoder.encode(rewrite(buffer)));
      },
    }),
  );
}

export async function getOpenRouterProvider() {
  if (await isEveryAppServerAuthMode()) {
    try {
      return createOpenRouter({
        apiKey: "gateway-managed",
        baseURL: GATEWAY_BASE_URL,
        fetch: createGatewayFetch({
          env: (await getWorkersEnv()) ?? {},
          for: gatewayCallFor(),
        }),
      });
    } catch (error) {
      // A missing binding is a setup issue. Attribution errors must surface.
      if (error instanceof ConfigurationError) return null;
      throw error;
    }
  }
  const apiKey = await getOptionalEnvValue("OPENROUTER_API_KEY");
  if (!apiKey) return null;
  const baseURL = await getOptionalEnvValue("OPENROUTER_BASE_URL");
  return createOpenRouter({
    apiKey,
    baseURL,
    fetch: baseURL ? compatibleProviderFetch : undefined,
  });
}

export async function getAgentModel() {
  const provider = await getOpenRouterProvider();
  if (!provider) return null;
  const configured =
    (await getOptionalEnvValue("AGENT_MODEL")) ??
    (await getOptionalEnvValue("OPENROUTER_MODEL"));
  const effort = await reasoningEffortOverride();
  const settings: OpenRouterChatSettings = {
    usage: { include: true },
    ...(effort ? { extraBody: { reasoning: { effort } } } : {}),
  };
  if (configured) return provider.chat(configured, settings);
  return defaultModel(provider, settings);
}

export async function getResearchModel(
  reasoningEffort: "high" | "low",
): Promise<LanguageModelV4> {
  const openrouter = await getOpenRouterProvider();
  if (!openrouter) {
    throw new Error(
      "Missing required environment variable: OPENROUTER_API_KEY",
    );
  }
  const configured = await getOptionalEnvValue("OPENROUTER_MODEL");
  const effectiveEffort = (await reasoningEffortOverride()) ?? reasoningEffort;
  // Include usage so hosted billing can settle the actual cost of each response.
  const settings: OpenRouterChatSettings = {
    usage: { include: true },
    extraBody: { reasoning: { effort: effectiveEffort } },
  };
  if (configured) return openrouter(configured, settings);
  return defaultModel(openrouter, settings);
}

async function defaultModel(
  openrouter: OpenRouterProvider,
  settings: OpenRouterChatSettings,
) {
  const luna = openrouter.chat(GPT_LUNA, settings);
  if (!(await isHostedServerAuthMode())) return luna;

  function regionalFallback(error: unknown) {
    if (
      !APICallError.isInstance(error) ||
      error.message !== "This model is not available in your region."
    )
      throw error;
    console.warn("Luna unavailable in region, trying DeepSeek V4.1 Flash");
    return openrouter.chat(DEEPSEEK_FLASH, {
      ...settings,
      provider: {
        data_collection: "deny",
        // OpenRouter applies the account's Safety Retention policy to ZDR.
        zdr: true,
        require_parameters: true,
        // Cap the fallback at Luna's standard USD per million tokens.
        max_price: { prompt: 0.1, completion: 0.5 },
      },
    });
  }

  // Retry only the rejected request, never a stream that already started.
  return wrapLanguageModel({
    model: luna,
    middleware: {
      specificationVersion: "v4",
      async wrapGenerate({ doGenerate, params }) {
        try {
          return await doGenerate();
        } catch (error) {
          return regionalFallback(error).doGenerate(params);
        }
      },
      async wrapStream({ doStream, params }) {
        try {
          return await doStream();
        } catch (error) {
          return regionalFallback(error).doStream(params);
        }
      },
    },
  });
}

const openRouterUsageSchema = z.object({
  openrouter: z.object({ usage: z.object({ cost: z.number() }) }),
});

/**
 * The cost hosted billing settles, so hosted fails closed when it is missing.
 * Off hosted nothing is billed, and a self-host's own OPENROUTER_BASE_URL
 * provider may report no cost at all.
 */
export async function requireOpenRouterCostUsd(
  providerMetadata: unknown,
): Promise<number> {
  const parsed = openRouterUsageSchema.safeParse(providerMetadata);
  if (parsed.success) return parsed.data.openrouter.usage.cost;
  if (await isHostedServerAuthMode()) throw parsed.error;
  return 0;
}

// Cancelled streams can end before the final usage chunk. Fetch the
// provider's receipt for this generation only. Never estimate the charge.
export async function interruptedGenerationCost(id: string): Promise<number> {
  if (!(await isHostedServerAuthMode())) return 0;
  const key = await getRequiredEnvValue("OPENROUTER_API_KEY");
  const base =
    (await getOptionalEnvValue("OPENROUTER_BASE_URL")) ??
    "https://openrouter.ai/api/v1";
  const url = new URL(base.replace(/\/$/, "") + "/generation");
  url.searchParams.set("id", id);
  const read = () =>
    fetch(url, {
      headers: { Authorization: "Bearer " + key },
      signal: AbortSignal.timeout(5000),
    });
  let response = await read();
  if (response.status === 404) {
    // The generation may take a moment to appear after cancellation.
    await new Promise((resolve) => setTimeout(resolve, 1000));
    response = await read();
  }
  if (!response.ok)
    throw new Error("Could not reconcile interrupted generation");
  const receipt = z
    .object({
      data: z.object({
        id: z.literal(id),
        total_cost: z.number().nonnegative(),
      }),
    })
    .parse(await response.json());
  return receipt.data.total_cost;
}
