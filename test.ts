import { strict as assert } from "node:assert";
import { test } from "node:test";

import {
  DEFAULT_CONTEXT_WINDOW,
  DEFAULT_MAX_TOKENS,
  fetchOpenAICompatibleCatalog,
  modelsEndpoint,
  normalizeBaseUrl,
  parseApiMode,
  parseModelCatalog,
  displayNameFromBaseUrl,
  providerIdForInstance,
  readEnvironmentConfigs,
} from "./model-catalog.ts";
import {
  createOpenAICompatibleProvider,
  restoreStoredModels,
  selectProviderConfigs,
  toPiModel,
} from "./index.ts";

test("normalizes provider roots and builds exactly /v1/models", () => {
  assert.equal(normalizeBaseUrl("https://router.eu.requesty.ai"), "https://router.eu.requesty.ai/v1");
  assert.equal(normalizeBaseUrl("https://router.eu.requesty.ai/v1/"), "https://router.eu.requesty.ai/v1");
  assert.equal(normalizeBaseUrl("http://localhost:4000/api/v1///"), "http://localhost:4000/api/v1");
  assert.equal(modelsEndpoint("http://localhost:4000"), "http://localhost:4000/v1/models");
  assert.throws(() => normalizeBaseUrl("localhost:4000"), /http or https/);
  assert.throws(() => normalizeBaseUrl("https://user:password@example.com"), /credentials/);
  assert.throws(() => normalizeBaseUrl("https://example.com/v1?token=secret"), /query/);
});

test("accepts the documented API mode aliases", () => {
  assert.equal(parseApiMode("chat"), "openai-completions");
  assert.equal(parseApiMode("chat-completions"), "openai-completions");
  assert.equal(parseApiMode("responses"), "openai-responses");
  assert.equal(parseApiMode("both"), "auto");
  assert.throws(() => parseApiMode("not-an-api"), /Invalid OpenAI-compatible API/);
});

test("requires the provider list and reads scoped configuration", () => {
  assert.throws(() => readEnvironmentConfigs({}), /OPENAI_COMPATIBLE_PROVIDERS is required/);
  const config = readEnvironmentConfigs({
    OPENAI_COMPATIBLE_PROVIDERS: "local",
    OPENAI_COMPATIBLE_LOCAL_BASE_URL: "http://localhost:4000/",
    OPENAI_COMPATIBLE_LOCAL_API: "responses",
    OPENAI_COMPATIBLE_LOCAL_API_KEY: "test-key",
    OPENAI_COMPATIBLE_LOCAL_MODEL_TIMEOUT_MS: "2500",
  })[0]!;

  assert.equal(config.baseUrl, "http://localhost:4000/v1");
  assert.equal(config.api, "openai-responses");
  assert.equal(config.apiKey, "test-key");
  assert.equal(config.timeoutMs, 2500);
});

test("maps Requesty model metadata, capabilities, and tiered pricing", () => {
  const [model] = parseModelCatalog(
    {
      object: "list",
      data: [
        {
          api: "chat",
          id: "vertex/claude-sonnet-4-5",
          model_canonical_name: "claude-sonnet-4-5",
          pricing: [
            {
              prompt_tokens_threshold: 0,
              input_price: 3e-6,
              caching_price: 3.75e-6,
              cached_price: 3e-7,
              output_price: 15e-6,
            },
            {
              prompt_tokens_threshold: 200000,
              input_price: 6e-6,
              caching_price: 7.5e-6,
              cached_price: 6e-7,
              output_price: 22.5e-6,
            },
          ],
          max_output_tokens: 64000,
          context_window: 200000,
          supports_vision: true,
          supports_reasoning: true,
          supports_role_developer: false,
        },
      ],
    },
    {
      baseUrl: "https://router.eu.requesty.ai",
      api: "openai-completions",
    },
  );

  assert.ok(model);
  assert.equal(model.id, "vertex/claude-sonnet-4-5");
  assert.equal(model.name, "claude-sonnet-4-5");
  assert.equal(model.api, "openai-completions");
  assert.deepEqual(model.input, ["text", "image"]);
  assert.equal(model.reasoning, true);
  assert.equal(model.contextWindow, 200000);
  assert.equal(model.maxTokens, 64000);
  assert.deepEqual(model.cost, {
    input: 3,
    output: 15,
    cacheRead: 0.3,
    cacheWrite: 3.75,
    tiers: [
      {
        inputTokensAbove: 200000,
        input: 6,
        output: 22.5,
        cacheRead: 0.6,
        cacheWrite: 7.5,
      },
    ],
  });
  assert.equal(model.compat?.supportsDeveloperRole, false);
  assert.equal(model.compat?.supportsReasoningEffort, true);
  assert.equal(model.compat?.supportsStore, false);
});

test("maps LiteLLM model_info per-token pricing and long-context tiers", () => {
  const [model] = parseModelCatalog(
    {
      data: [
        {
          id: "gpt-compatible",
          model_info: {
            input_cost_per_token: 0.000003,
            output_cost_per_token: 0.000015,
            cache_read_input_token_cost: 0.0000003,
            cache_creation_input_token_cost: 0.00000375,
            input_cost_per_token_above_200k_tokens: 0.000006,
            output_cost_per_token_above_200k_tokens: 0.0000225,
            cache_read_input_token_cost_above_200k_tokens: 0.0000006,
            cache_creation_input_token_cost_above_200k_tokens: 0.0000075,
          },
        },
      ],
    },
    { baseUrl: "https://gateway.example", api: "openai-completions" },
  );
  assert.deepEqual(model?.cost, {
    input: 3,
    output: 15,
    cacheRead: 0.3,
    cacheWrite: 3.75,
    tiers: [{
      inputTokensAbove: 200000,
      input: 6,
      output: 22.5,
      cacheRead: 0.6,
      cacheWrite: 7.5,
    }],
  });
});

test("supports mixed/Responses selection and conservative defaults", () => {
  const models = parseModelCatalog(
    {
      data: [
        { id: "chat-model", api: "chat" },
        { id: "responses-model", api: "responses" },
        { id: "chat-model" },
      ],
    },
    {
      baseUrl: "http://localhost:1234/v1",
      api: "auto",
    },
  );

  assert.deepEqual(
    models.map((model) => [model.id, model.api]),
    [
      ["chat-model", "openai-completions"],
      ["responses-model", "openai-responses"],
    ],
  );
  assert.equal(models[0]?.contextWindow, DEFAULT_CONTEXT_WINDOW);
  assert.equal(models[0]?.maxTokens, DEFAULT_MAX_TOKENS);
  assert.deepEqual(models[0]?.input, ["text"]);
  assert.equal(models[0]?.reasoning, false);
});

test("reads named provider groups in order without unsuffixed fallback", () => {
  const configs = readEnvironmentConfigs({
    OPENAI_COMPATIBLE_PROVIDERS: " Requesty, local ",
    OPENAI_COMPATIBLE_REQUESTY_BASE_URL: "https://router.eu.requesty.ai/v1",
    OPENAI_COMPATIBLE_REQUESTY_API_KEY: "requesty-key",
    OPENAI_COMPATIBLE_REQUESTY_API: "auto",
    OPENAI_COMPATIBLE_REQUESTY_NAME: "Requesty EU",
    OPENAI_COMPATIBLE_LOCAL_BASE_URL: "http://localhost:4000",
    OPENAI_COMPATIBLE_LOCAL_API_KEY: "local-key",
    OPENAI_COMPATIBLE_LOCAL_API: "responses",
    OPENAI_COMPATIBLE_LOCAL_CONTEXT_WINDOW: "32768",
  });

  assert.deepEqual(configs.map((config) => config.instanceKey), ["requesty", "local"]);
  assert.deepEqual(configs.map((config) => config.providerId), [
    "openai-compatible-requesty",
    "openai-compatible-local",
  ]);
  assert.equal(configs[0]?.displayName, "Requesty EU");
  assert.equal(configs[0]?.api, "auto");
  assert.equal(configs[0]?.apiKey, "requesty-key");
  assert.deepEqual(configs[0]?.apiKeyEnvVars, ["OPENAI_COMPATIBLE_REQUESTY_API_KEY"]);
  assert.deepEqual(configs[0]?.classifierModelIds, []);
  assert.equal(configs[1]?.api, "openai-responses");
  assert.equal(configs[1]?.defaultContextWindow, 32768);
  assert.equal(configs[1]?.apiKey, "local-key");
  assert.equal(configs[1]?.displayName, "localhost:4000");
  assert.equal(readEnvironmentConfigs({
    OPENAI_COMPATIBLE_PROVIDERS: "local",
    OPENAI_COMPATIBLE_LOCAL_BASE_URL: "http://localhost:4000",
    OPENAI_COMPATIBLE_API_KEY: "wrong-unsuffixed-key",
  })[0]?.apiKey, undefined);
  assert.equal(readEnvironmentConfigs({
    OPENAI_COMPATIBLE_PROVIDERS: "default,local",
    OPENAI_COMPATIBLE_DEFAULT_BASE_URL: "https://default.example/v1",
    OPENAI_COMPATIBLE_LOCAL_BASE_URL: "http://localhost:4000/v1",
    OPENAI_COMPATIBLE_LOCAL_API_KEY: "local-key",
  })[0]?.apiKey, undefined);
});

test("reads decision classifier settings and validates the API/model pairing", () => {
  const config = readEnvironmentConfigs({
    OPENAI_COMPATIBLE_PROVIDERS: "requesty",
    OPENAI_COMPATIBLE_REQUESTY_BASE_URL: "https://router.eu.requesty.ai/v1",
    OPENAI_COMPATIBLE_REQUESTY_API_KEY: "requesty-key",
    OPENAI_COMPATIBLE_REQUESTY_CLASSIFIER_API: "requesty",
    OPENAI_COMPATIBLE_REQUESTY_CLASSIFIER_MODELS: "azure/decision-1@swedencentral",
  })[0]!;

  assert.equal(config.classifierApi, "requesty-questions");
  assert.deepEqual(config.classifierModelIds, ["azure/decision-1@swedencentral"]);
  const provider = createOpenAICompatibleProvider(config);
  const classifier = provider.getAllModels?.().find((model) => model.type === "classifier");
  assert.equal(classifier?.id, "azure/decision-1@swedencentral");
  assert.equal(provider.getModels().length, 0);
  assert.throws(() => readEnvironmentConfigs({
    OPENAI_COMPATIBLE_PROVIDERS: "gateway",
    OPENAI_COMPATIBLE_GATEWAY_BASE_URL: "https://gateway.example/v1",
    OPENAI_COMPATIBLE_GATEWAY_CLASSIFIER_MODELS: "decision/model",
  }), /requires CLASSIFIER_API/);
  assert.throws(() => readEnvironmentConfigs({
    OPENAI_COMPATIBLE_PROVIDERS: "gateway",
    OPENAI_COMPATIBLE_GATEWAY_BASE_URL: "https://gateway.example/v1",
    OPENAI_COMPATIBLE_GATEWAY_CLASSIFIER_API: "unsupported",
  }), /Invalid CLASSIFIER_API/);
});

test("derives deterministic identities and validates named configuration", () => {
  const config = readEnvironmentConfigs({
    OPENAI_COMPATIBLE_PROVIDERS: "default",
    OPENAI_COMPATIBLE_DEFAULT_BASE_URL: "https://example.com/custom/v1",
  })[0]!;
  assert.equal(config.providerId, "openai-compatible-default");
  assert.equal(config.displayName, "example.com/custom");
  assert.equal(providerIdForInstance("My_Local"), "openai-compatible-my_local");
  assert.equal(displayNameFromBaseUrl("https://example.com:8443/custom/v1"), "example.com:8443/custom");
  assert.throws(() => readEnvironmentConfigs({ OPENAI_COMPATIBLE_PROVIDERS: "a,a", OPENAI_COMPATIBLE_A_BASE_URL: "https://a.example" }), /Duplicate/);
  assert.throws(() => readEnvironmentConfigs({ OPENAI_COMPATIBLE_PROVIDERS: "a,b", OPENAI_COMPATIBLE_A_BASE_URL: "https://a.example", OPENAI_COMPATIBLE_B_BASE_URL: "https://b.example", OPENAI_COMPATIBLE_A_NAME: "Same", OPENAI_COMPATIBLE_B_NAME: "Same" }), /Duplicate display NAME/);
  const sameHost = readEnvironmentConfigs({ OPENAI_COMPATIBLE_PROVIDERS: "a,b", OPENAI_COMPATIBLE_A_BASE_URL: "https://same.example/v1", OPENAI_COMPATIBLE_B_BASE_URL: "https://same.example/v1" });
  assert.deepEqual(sameHost.map((config) => config.displayName), ["same.example (a)", "same.example (b)"]);
  assert.throws(() => readEnvironmentConfigs({ OPENAI_COMPATIBLE_PROVIDERS: "bad.key", "OPENAI_COMPATIBLE_BAD.KEY_BASE_URL": "https://bad.example" }), /Invalid/);
});

test("isolates provider identities, models, auth environment names, and refresh selection", async () => {
  const configs = readEnvironmentConfigs({
    OPENAI_COMPATIBLE_PROVIDERS: "a,b",
    OPENAI_COMPATIBLE_A_BASE_URL: "https://a.example/v1",
    OPENAI_COMPATIBLE_A_API_KEY: "a-key",
    OPENAI_COMPATIBLE_B_BASE_URL: "https://b.example/v1",
    OPENAI_COMPATIBLE_B_API_KEY: "b-key",
  });
  const aModel = toPiModel({
    id: "shared-model",
    name: "A shared",
    api: "openai-completions",
    baseUrl: configs[0]!.baseUrl,
    reasoning: false,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 100,
    maxTokens: 10,
  }, configs[0]!.providerId);
  const bModel = toPiModel({ ...aModel, name: "B shared", baseUrl: configs[1]!.baseUrl }, configs[1]!.providerId);
  const providerA = createOpenAICompatibleProvider(configs[0]!, [aModel]);
  const providerB = createOpenAICompatibleProvider(configs[1]!, [bModel]);
  assert.notEqual(providerA.id, providerB.id);
  assert.equal(providerA.baseUrl, configs[0]!.baseUrl);
  assert.equal(providerB.baseUrl, configs[1]!.baseUrl);
  assert.deepEqual(providerA.getModels().map((model) => [model.provider, model.id]), [[configs[0]!.providerId, "shared-model"]]);
  assert.deepEqual(providerB.getModels().map((model) => [model.provider, model.id]), [[configs[1]!.providerId, "shared-model"]]);
  const restoredA = restoreStoredModels({
    models: [aModel, bModel],
    checkedAt: 1,
  }, configs[0]!, configs[0]!.providerId);
  assert.deepEqual(restoredA.map((model) => [model.provider, model.id, model.baseUrl]), [[configs[0]!.providerId, "shared-model", configs[0]!.baseUrl]]);
  const authSignal = new AbortController().signal;
  const authA = await providerA.auth!.apiKey!.resolve({
    ctx: { env: async (name) => name, fileExists: async () => false },
    signal: authSignal,
  });
  const authB = await providerB.auth!.apiKey!.resolve({
    ctx: { env: async (name) => name, fileExists: async () => false },
    signal: authSignal,
  });
  assert.equal(authA?.auth.apiKey, "OPENAI_COMPATIBLE_A_API_KEY");
  assert.equal(authB?.auth.apiKey, "OPENAI_COMPATIBLE_B_API_KEY");
  assert.deepEqual(selectProviderConfigs(configs), configs);
  assert.deepEqual(selectProviderConfigs(configs, "b"), [configs[1]]);
  assert.deepEqual(selectProviderConfigs(configs, "openai-compatible-a"), [configs[0]]);
});

test("maps common LiteLLM/self-hosted fields and ignores malformed duplicates", () => {
  const models = parseModelCatalog(
    {
      models: [
        {
          id: "local/qwen",
          max_model_len: 32768,
          max_output_tokens: 4096,
          supported_parameters: ["tools", "temperature"],
          supports_vision: false,
          cost: { input: 0.2, output: 0.8 },
        },
        { id: "local/qwen" },
        null,
        { name: "" },
      ],
    },
    { baseUrl: "http://localhost:4000/v1", api: "openai-completions" },
  );

  assert.equal(models.length, 1);
  assert.equal(models[0]?.contextWindow, 32768);
  assert.equal(models[0]?.maxTokens, 4096);
  assert.equal(models[0]?.reasoning, false);
  assert.deepEqual(models[0]?.input, ["text"]);
  assert.deepEqual(models[0]?.cost, { input: 0.2, output: 0.8, cacheRead: 0, cacheWrite: 0 });
});

test("fetches the dynamic catalogue with bearer auth and tolerates missing LiteLLM model info", async () => {
  const requests: Array<{ url: string; method: string; authorization: string | null }> = [];
  const models = await fetchOpenAICompatibleCatalog({
    baseUrl: "https://mock-gateway.example",
    api: "openai-completions",
    apiKey: "ephemeral-test-key",
    fetchImpl: async (input, init) => {
      requests.push({
        url: String(input),
        method: init?.method ?? "",
        authorization: new Headers(init?.headers).get("authorization"),
      });
      if (String(input).endsWith("/models")) {
        return new Response(JSON.stringify({ data: [{ id: "served/model", context_window: 12345 }] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response("not found", { status: 404 });
    },
  });
  assert.deepEqual(requests.map(({ url, method }) => [url, method]), [
    ["https://mock-gateway.example/v1/models", "GET"],
    ["https://mock-gateway.example/v1/model/info", "GET"],
  ]);
  assert.ok(requests.every((request) => request.authorization === "Bearer ephemeral-test-key"));
  assert.equal(models[0]?.id, "served/model");
  assert.equal(models[0]?.contextWindow, 12345);
});

test("enriches LiteLLM reasoning metadata and selects Responses in auto mode", async () => {
  const models = await fetchOpenAICompatibleCatalog({
    baseUrl: "https://mock-gateway.example",
    api: "auto",
    fetchImpl: async (input) => {
      if (String(input).endsWith("/models")) {
        return new Response(JSON.stringify({
          data: [{
            id: "gpt-luna-latest",
            mode: "chat",
            max_input_tokens: 922000,
            max_output_tokens: 128000,
            supports_reasoning: true,
            supported_parameters: ["tools", "reasoning_effort"],
          }],
        }), { status: 200, headers: { "content-type": "application/json" } });
      }
      return new Response(JSON.stringify({
        data: [{
          model_name: "gpt-luna-latest",
          litellm_params: { api_key: "must-not-be-retained" },
          model_info: {
            supports_reasoning: true,
            supports_function_calling: true,
            supported_endpoints: ["/v1/chat/completions", "/v1/responses"],
            supported_openai_params: ["tools", "tool_choice", "reasoning_effort"],
            thinking_format: "openai",
            reasoning_effort_levels: ["none", "low", "high", "xhigh"],
            supports_minimal_reasoning_effort: false,
            input_cost_per_token: 0.0000001,
            output_cost_per_token: 0.0000005,
            cache_read_input_token_cost: 0.00000001,
            cache_creation_input_token_cost: 0.000000125,
            input_cost_per_token_above_128k_tokens: null,
            cache_creation_input_token_cost_above_200k_tokens: null,
            other_metric_above_512k_tokens: 0.25,
            input_cost_per_token_above_272k_tokens: 0.0000002,
            output_cost_per_token_above_272k_tokens: 0.00000075,
            cache_read_input_token_cost_above_272k_tokens: 0.00000002,
            cache_creation_input_token_cost_above_272k_tokens: 0.00000025,
          },
        }],
      }), { status: 200, headers: { "content-type": "application/json" } });
    },
  });
  const model = models[0]!;
  assert.equal(model.id, "gpt-luna-latest");
  assert.equal(model.reasoning, true);
  assert.equal(model.compat?.supportsReasoningEffort, true);
  assert.equal(model.compat?.thinkingFormat, "openai");
  assert.deepEqual(model.thinkingLevelMap, {
    off: "none",
    minimal: null,
    low: "low",
    medium: null,
    high: "high",
    xhigh: "xhigh",
    max: null,
  });
  assert.deepEqual(toPiModel(model, "openai-compatible-test").thinkingLevelMap, model.thinkingLevelMap);
  assert.equal(model.api, "openai-responses");
  assert.ok(Math.abs(model.cost.input - 0.1) < 1e-12);
  assert.equal(model.cost.output, 0.5);
  assert.equal(model.cost.cacheRead, 0.01);
  assert.equal(model.cost.cacheWrite, 0.125);
  assert.equal(model.cost.tiers?.length, 1);
  assert.equal(model.cost.tiers?.[0]?.inputTokensAbove, 272000);
  assert.ok(Math.abs((model.cost.tiers?.[0]?.input ?? 0) - 0.2) < 1e-12);
  assert.equal(model.cost.tiers?.[0]?.output, 0.75);
  assert.equal(model.cost.tiers?.[0]?.cacheRead, 0.02);
  assert.equal(model.cost.tiers?.[0]?.cacheWrite, 0.25);
  assert.equal("litellm_params" in model, false);
});

test("sends classifiers to gateway Decisions, System One, and Requesty with scoped bearer auth", async () => {
  const modelId = "azure/decision-1@swedencentral";
  const context = {
    state: { ticket: "Double charged for the same order." },
    questions: {
      refund: {
        type: "bool" as const,
        instructions: "Is a refund requested?",
        criteria: { true: "They ask to return money.", false: "They do not ask to return money." },
      },
      urgency: {
        type: "choice" as const,
        instructions: "How urgent is it?",
        criteria: { low: "Can wait.", high: "Needs attention today." },
      },
      frustration: {
        type: "score" as const,
        instructions: "How frustrated is the customer?",
        criteria: ["calm", "annoyed", "angry"],
      },
    },
  };
  const answers = {
    refund: { type: "noul", noul: 0.96 },
    urgency: { type: "choice", choice: "high", confidence: 0.88, probabilities: { low: 0.12, high: 0.88 } },
    frustration: { type: "score", score: 1.7, confidence: 0.76 },
  };
  const formats = [
    {
      api: "decisions",
      expectedPath: "/v1/decisions",
      response: { answers, usage: { input_tokens: 19, output_tokens: 4 } },
    },
    {
      api: "systemone",
      expectedPath: "/v1/systemone",
      response: { answers, usage: { input_tokens: 19, output_tokens: 4 } },
    },
    {
      api: "openai-decisions",
      expectedPath: "/v1/decisions",
      response: {
        answers: [
          { type: "predicate", name: "refund", probability: 0.96 },
          { type: "choice", name: "urgency", choice: "high", confidence: 0.88, probabilities: { low: 0.12, high: 0.88 } },
          { type: "score", name: "frustration", score: 1.7, confidence: 0.76 },
        ],
        usage: { input_tokens: 19, output_tokens: 4 },
      },
    },
    {
      api: "requesty",
      expectedPath: "/v1/chat/completions",
      response: {
        choices: [{ message: { content: JSON.stringify(answers) } }],
        usage: { prompt_tokens: 19, completion_tokens: 4 },
      },
    },
  ] as const;

  for (const item of formats) {
    let seenPath = "";
    let seenAuthorization: string | null = null;
    let seenBody: Record<string, unknown> | undefined;
    const baseUrl = "https://mock-gateway.example";
    const config = readEnvironmentConfigs({
        OPENAI_COMPATIBLE_PROVIDERS: "requesty",
        OPENAI_COMPATIBLE_REQUESTY_BASE_URL: `${baseUrl}/v1`,
        OPENAI_COMPATIBLE_REQUESTY_API_KEY: "requesty-test-key",
        OPENAI_COMPATIBLE_REQUESTY_CLASSIFIER_API: item.api,
        OPENAI_COMPATIBLE_REQUESTY_CLASSIFIER_MODELS: modelId,
      })[0]!;
      const discovered = parseModelCatalog({ data: [{ id: modelId, context_window: 33000 }] }, config)[0]!;
      const provider = createOpenAICompatibleProvider(config, [discovered]);
      const classifier = provider.getAllModels?.().find((model) => model.type === "classifier");
      assert.ok(classifier);
      assert.equal(classifier.id, modelId);
      assert.equal(classifier.api, item.api === "decisions" ? "requesty-decisions" : item.api === "systemone" ? "typesafe-system-one" : item.api === "openai-decisions" ? "openai-decisions" : "requesty-questions");
      assert.equal(classifier.contextWindow, 33000);
      assert.equal(provider.getModels().some((model) => model.id === modelId), false);
      assert.ok(provider.classify);

      const result = await provider.classify(classifier, context, {
        apiKey: "requesty-test-key",
        fetch: async (input, init) => {
          seenPath = new URL(String(input)).pathname;
          seenAuthorization = new Headers(init?.headers).get("authorization");
          seenBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
          return new Response(JSON.stringify(item.response), {
            status: 200,
            headers: { "content-type": "application/json" },
          });
        },
      });
      assert.equal(result.stopReason, "stop", `${item.api}: ${result.errorMessage}; fixture=${JSON.stringify(item.response)}`);
      assert.equal(result.answers.refund?.type, "bool");
      assert.equal(result.answers.refund?.type === "bool" ? result.answers.refund.probability : undefined, 0.96);
      assert.equal(result.answers.urgency?.type === "choice" ? result.answers.urgency.choice : undefined, "high");
      assert.equal(result.usage?.input, 19);
      assert.equal(seenPath, item.expectedPath);
      assert.equal(seenAuthorization, "Bearer requesty-test-key");
      assert.equal(seenBody?.model, modelId);
      if (item.api === "decisions") {
        assert.equal(seenBody?.input, JSON.stringify(context.state));
        const questions = seenBody?.questions as Record<string, Record<string, unknown>>;
        assert.equal(questions.refund?.type, "noul");
        assert.equal(questions.urgency?.type, "choice");
      } else if (item.api === "systemone") {
        assert.deepEqual(seenBody?.state, context.state);
        const questions = seenBody?.questions as Record<string, Record<string, unknown>>;
        assert.equal(questions.refund?.type, "noul");
      } else if (item.api === "openai-decisions") {
        assert.equal(seenBody?.input, JSON.stringify(context.state));
        const questions = seenBody?.questions as Array<Record<string, unknown>>;
        assert.equal(questions[0]?.type, "predicate");
        assert.equal(questions[1]?.type, "choice");
        assert.equal(questions[2]?.type, "score");
      } else {
        assert.deepEqual(seenBody?.response_format, {
          type: "questions",
          questions: {
            refund: { ...context.questions.refund, type: "noul" },
            urgency: context.questions.urgency,
            frustration: context.questions.frustration,
          },
        });
        assert.equal(seenBody?.stream, false);
      }
  }
});

test("does not leak an API key in a model discovery error", async () => {
  await assert.rejects(
    fetchOpenAICompatibleCatalog({
      baseUrl: "https://mock-gateway.example",
      api: "openai-completions",
      apiKey: "ephemeral-test-key",
      fetchImpl: async () => new Response(JSON.stringify({ error: "invalid ephemeral-test-key credentials" }), {
        status: 401,
        headers: { "content-type": "application/json" },
      }),
    }),
    (error: unknown) => {
      assert(error instanceof Error);
      assert.match(error.message, /HTTP 401/);
      assert.doesNotMatch(error.message, /ephemeral-test-key/);
      return true;
    },
  );
});
