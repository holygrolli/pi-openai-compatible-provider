/**
 * OpenAI-compatible model discovery helpers.
 *
 * This module intentionally has no Pi imports.  Keeping discovery and
 * normalization separate makes it possible to test against LiteLLM, Requesty,
 * and small self-hosted /v1/models implementations without starting Pi.
 */

export type OpenAICompatibleApi = "openai-completions" | "openai-responses";
export type ApiMode = OpenAICompatibleApi | "auto";
export type DecisionClassifierApi =
  | "openai-decisions"
  | "requesty-decisions"
  | "typesafe-system-one"
  | "requesty-questions";
export type ModelInput = "text" | "image";

export const DEFAULT_API: ApiMode = "openai-completions";
export const DEFAULT_CONTEXT_WINDOW = 128_000;
export const DEFAULT_MAX_TOKENS = 16_384;
export const DEFAULT_DISCOVERY_TIMEOUT_MS = 10_000;
export const PROVIDERS_ENV_VAR = "OPENAI_COMPATIBLE_PROVIDERS";

export interface ModelCostTier {
  inputTokensAbove: number;
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
}

export interface ModelCost {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
  tiers?: ModelCostTier[];
}

/**
 * The subset of Pi's compatibility metadata that can be inferred from a
 * remote model record.  The extension casts this to pi-ai's API-specific
 * compatibility type at its boundary.
 */
export interface DiscoveredModelCompat {
  supportsStore?: boolean;
  supportsDeveloperRole?: boolean;
  supportsReasoningEffort?: boolean;
  supportsUsageInStreaming?: boolean;
  supportsFinishReason?: boolean;
  supportsStrictMode?: boolean;
  supportsOpenAIGrammarTools?: boolean;
  maxTokensField?: "max_completion_tokens" | "max_tokens";
  requiresToolResultName?: boolean;
  requiresAssistantAfterToolResult?: boolean;
  requiresThinkingAsText?: boolean;
  requiresReasoningContentOnAssistantMessages?: boolean;
  thinkingFormat?:
    | "openai"
    | "openrouter"
    | "deepseek"
    | "together"
    | "baseten"
    | "zai"
    | "qwen"
    | "chat-template"
    | "qwen-chat-template"
    | "string-thinking"
    | "ant-ling";
  supportsLongCacheRetention?: boolean;
  sessionAffinityFormat?: "openai" | "openai-nosession" | "openrouter";
  sendSessionAffinityHeaders?: boolean;
}

/** A Pi model definition before the provider field is attached. */
export type DiscoveredThinkingLevel = "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";
export type DiscoveredThinkingLevelMap = Partial<Record<DiscoveredThinkingLevel, string | null>>;

export interface DiscoveredModel {
  id: string;
  name: string;
  api: OpenAICompatibleApi;
  baseUrl: string;
  reasoning: boolean;
  thinkingLevelMap?: DiscoveredThinkingLevelMap;
  input: ModelInput[];
  cost: ModelCost;
  contextWindow: number;
  maxTokens: number;
  compat?: DiscoveredModelCompat;
}

export interface CatalogOptions {
  /** Root URL or an OpenAI-compatible base URL. `/v1` is added when absent. */
  baseUrl: string;
  /** API used when a model record does not explicitly identify one. */
  api: ApiMode;
  defaultContextWindow?: number;
  defaultMaxTokens?: number;
  defaultReasoning?: boolean;
  defaultInput?: ModelInput[];
  /** Infer capabilities from supported_parameters when explicit flags are absent. */
  inferCapabilities?: boolean;
}

export interface FetchCatalogOptions extends CatalogOptions {
  apiKey?: string;
  signal?: AbortSignal;
  timeoutMs?: number;
  fetchImpl?: FetchLike;
}

export type FetchLike = (
  input: string | URL,
  init?: RequestInit,
) => Promise<Response>;

type UnknownRecord = Record<string, unknown>;

const COMPAT_THINKING_FORMATS = new Set<NonNullable<DiscoveredModelCompat["thinkingFormat"]>>([
  "openai",
  "openrouter",
  "deepseek",
  "together",
  "baseten",
  "zai",
  "qwen",
  "chat-template",
  "qwen-chat-template",
  "string-thinking",
  "ant-ling",
]);

function asRecord(value: unknown): UnknownRecord | undefined {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as UnknownRecord)
    : undefined;
}

function readPath(record: UnknownRecord, path: string): unknown {
  let current: unknown = record;
  for (const part of path.split(".")) {
    const object = asRecord(current);
    if (!object || !(part in object)) return undefined;
    current = object[part];
  }
  return current;
}

function firstValue(record: UnknownRecord, paths: readonly string[]): unknown {
  for (const path of paths) {
    const value = readPath(record, path);
    if (value !== undefined && value !== null) return value;
  }
  return undefined;
}

function stringValue(record: UnknownRecord, paths: readonly string[]): string | undefined {
  const value = firstValue(record, paths);
  if (typeof value !== "string") return undefined;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

function numberValue(record: UnknownRecord, paths: readonly string[]): number | undefined {
  const value = firstValue(record, paths);
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string" && value.trim().length > 0) {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return undefined;
}

function positiveNumber(value: number | undefined, fallback: number): number {
  return value !== undefined && Number.isFinite(value) && value > 0 ? value : fallback;
}

function booleanValue(record: UnknownRecord, paths: readonly string[]): boolean | undefined {
  const value = firstValue(record, paths);
  if (typeof value === "boolean") return value;
  if (typeof value === "number" && (value === 0 || value === 1)) return value === 1;
  if (typeof value === "string") {
    switch (value.trim().toLowerCase()) {
      case "true":
      case "yes":
      case "y":
      case "1":
        return true;
      case "false":
      case "no":
      case "n":
      case "0":
        return false;
    }
  }
  return undefined;
}

function stringsFromValue(value: unknown): string[] {
  if (Array.isArray(value)) {
    return value.filter((entry): entry is string => typeof entry === "string").map((entry) => entry.trim()).filter(Boolean);
  }
  if (typeof value === "string") {
    return value.split(/[\s,]+/u).map((entry) => entry.trim()).filter(Boolean);
  }
  return [];
}

function stringsValue(record: UnknownRecord, paths: readonly string[]): string[] {
  for (const path of paths) {
    const values = stringsFromValue(readPath(record, path));
    if (values.length > 0) return values;
  }
  return [];
}

function getConfiguredApi(value: unknown): ApiMode {
  if (value === undefined || value === null || String(value).trim() === "") return DEFAULT_API;
  const normalized = String(value).trim().toLowerCase();
  switch (normalized) {
    case "auto":
    case "both":
    case "mixed":
      return "auto";
    case "openai-completions":
    case "chat-completions":
    case "completions":
    case "chat":
      return "openai-completions";
    case "openai-responses":
    case "responses":
    case "response":
      return "openai-responses";
    default:
      throw new Error(
        `Invalid OpenAI-compatible API ${JSON.stringify(value)}. Use openai-completions, openai-responses, or auto.`,
      );
  }
}

export function parseApiMode(value: unknown): ApiMode {
  return getConfiguredApi(value);
}

/**
 * Normalize a provider root or base URL to the URL expected by the OpenAI SDK.
 * Both `https://host` and `https://host/v1` therefore work, without ever
 * producing `.../v1/v1`.
 */
export function normalizeBaseUrl(value: string): string {
  const input = value.trim();
  if (!input) throw new Error("OpenAI-compatible base URL must not be empty.");

  let url: URL;
  try {
    url = new URL(input);
  } catch {
    throw new Error(`Invalid OpenAI-compatible base URL: ${JSON.stringify(value)}`);
  }

  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new Error(`OpenAI-compatible base URL must use http or https: ${JSON.stringify(value)}`);
  }
  if (!url.hostname) {
    throw new Error(`OpenAI-compatible base URL must include a hostname: ${JSON.stringify(value)}`);
  }
  if (url.username || url.password) {
    throw new Error("OpenAI-compatible base URL must not contain embedded credentials.");
  }
  if (url.search || url.hash) {
    throw new Error("OpenAI-compatible base URL must not contain a query string or fragment.");
  }

  const path = url.pathname.replace(/\/+$/u, "");
  url.pathname = path.toLowerCase().endsWith("/v1") ? path || "/v1" : `${path}/v1`;
  return url.toString().replace(/\/+$/u, "");
}

export function modelsEndpoint(baseUrl: string): string {
  return `${normalizeBaseUrl(baseUrl)}/models`;
}

function modelInfoEndpoint(baseUrl: string): string {
  return `${normalizeBaseUrl(baseUrl)}/model/info`;
}

function scopedName(key: string, field: string): string {
  return `OPENAI_COMPATIBLE_${key.toUpperCase()}_${field}`;
}

function requireScopedBaseUrl(env: Record<string, string | undefined>, key: string): string {
  const name = scopedName(key, "BASE_URL");
  const value = env[name];
  if (!value?.trim()) throw new Error(`Missing ${name} for OpenAI-compatible provider ${JSON.stringify(key)}.`);
  return normalizeBaseUrl(value);
}

export interface EnvironmentConfig {
  baseUrl: string;
  api: ApiMode;
  apiKey?: string;
  timeoutMs: number;
  defaultContextWindow: number;
  defaultMaxTokens: number;
  defaultReasoning: boolean;
  defaultInput: ModelInput[];
  inferCapabilities: boolean;
  debug?: boolean;
}

/** Configuration and identity for one independent upstream instance. */
export interface ProviderEnvironmentConfig extends EnvironmentConfig {
  /** Stable key declared in OPENAI_COMPATIBLE_PROVIDERS. */
  instanceKey: string;
  /** Provider registry, selector, credential, and model-store identity. */
  providerId: string;
  /** Human-facing label shown by Pi. */
  displayName: string;
  /** Environment variables Pi should consult for runtime credentials. */
  apiKeyEnvVars: readonly string[];
  /** Optional structured decision API used for the configured classifier model IDs. */
  classifierApi?: DecisionClassifierApi;
  classifierModelIds?: readonly string[];
  /** Explicit NAME value, retained so collisions can be validated precisely. */
  explicitName?: string;
}

export interface ProviderIdentity {
  instanceKey: string;
  providerId: string;
  displayName: string;
}

function envNumber(env: Record<string, string | undefined>, names: readonly string[], fallback: number): number {
  for (const name of names) {
    const raw = env[name];
    if (!raw?.trim()) continue;
    const value = Number(raw);
    if (Number.isFinite(value) && value > 0) return value;
  }
  return fallback;
}

function envBoolean(env: Record<string, string | undefined>, names: readonly string[], fallback: boolean): boolean {
  for (const name of names) {
    const value = booleanValue(env as UnknownRecord, [name]);
    if (value !== undefined) return value;
  }
  return fallback;
}

function envInput(env: Record<string, string | undefined>, names: readonly string[]): ModelInput[] {
  const values = stringsFromValue(
    names.map((name) => env[name]).find((value) => value?.trim()),
  ).map((value) => value.toLowerCase());
  const result: ModelInput[] = ["text"];
  if (values.includes("image") || values.includes("images") || values.includes("vision")) result.push("image");
  return result;
}

/** Read extension configuration without ever requiring a hard-coded secret. */
function runtimeEnvironment(): Record<string, string | undefined> {
  const processLike = (globalThis as typeof globalThis & {
    process?: { env?: Record<string, string | undefined> };
  }).process;
  return processLike?.env ?? {};
}

function firstEnvironmentValue(
  env: Record<string, string | undefined>,
  names: readonly string[],
): string | undefined {
  return names.map((name) => env[name]).find(
    (value): value is string => typeof value === "string" && value.trim().length > 0,
  );
}

function parseDecisionClassifierApi(value: unknown): DecisionClassifierApi | undefined {
  if (value === undefined || value === null || String(value).trim() === "") return undefined;
  switch (String(value).trim().toLowerCase()) {
    case "decisions":
    case "requesty-decisions":
      return "requesty-decisions";
    case "openai-decisions":
      return "openai-decisions";
    case "systemone":
    case "system-one":
    case "typesafe-system-one":
      return "typesafe-system-one";
    case "requesty":
    case "requesty-questions":
      return "requesty-questions";
    default:
      throw new Error(`Invalid CLASSIFIER_API ${JSON.stringify(value)}. Use decisions, systemone, requesty, or openai-decisions.`);
  }
}

function parseClassifierModelIds(value: unknown): string[] {
  if (value === undefined || value === null || String(value).trim() === "") return [];
  const ids = String(value).split(",").map((id) => id.trim()).filter(Boolean);
  if (new Set(ids).size !== ids.length) throw new Error("CLASSIFIER_MODELS must not contain duplicate model IDs.");
  return ids;
}

function configForInstance(
  env: Record<string, string | undefined>,
  instanceKey: string,
): EnvironmentConfig {
  const field = (name: string): string => scopedName(instanceKey, name);
  return {
    baseUrl: requireScopedBaseUrl(env, instanceKey),
    api: parseApiMode(firstEnvironmentValue(env, [field("API")])),
    apiKey: firstEnvironmentValue(env, [field("API_KEY")]),
    timeoutMs: envNumber(env, [field("MODEL_TIMEOUT_MS")], DEFAULT_DISCOVERY_TIMEOUT_MS),
    defaultContextWindow: Math.floor(envNumber(env, [field("CONTEXT_WINDOW")], DEFAULT_CONTEXT_WINDOW)),
    defaultMaxTokens: Math.floor(envNumber(env, [field("MAX_TOKENS")], DEFAULT_MAX_TOKENS)),
    defaultReasoning: envBoolean(env, [field("DEFAULT_REASONING")], false),
    defaultInput: envInput(env, [field("DEFAULT_INPUT")]),
    inferCapabilities: envBoolean(env, [field("INFER_CAPABILITIES")], true),
    debug: envBoolean(env, [field("DEBUG")], false),
  };
}

function normalizeInstanceKey(value: string): string {
  const key = value.trim().toLowerCase();
  if (!key) throw new Error("OPENAI_COMPATIBLE_PROVIDERS contains an empty provider key.");
  if (!/^[a-z0-9_-]+$/u.test(key)) {
    throw new Error(`Invalid OpenAI-compatible provider key ${JSON.stringify(value.trim())}: use only letters, numbers, _ or -.`);
  }
  return key;
}

function validateDisplayName(value: string, key: string): string {
  const name = value.trim();
  if (!name || name.length > 200 || /[\u0000-\u001f\u007f]/u.test(name)) {
    throw new Error(`Invalid NAME for OpenAI-compatible provider ${JSON.stringify(key)}.`);
  }
  return name;
}

export function providerIdForInstance(instanceKey: string): string {
  return `openai-compatible-${normalizeInstanceKey(instanceKey)}`;
}

export function displayNameFromBaseUrl(baseUrl: string): string {
  const url = new URL(normalizeBaseUrl(baseUrl));
  const path = url.pathname.replace(/\/+$/u, "").replace(/\/v1$/iu, "");
  return `${url.hostname}${url.port ? `:${url.port}` : ""}${path && path !== "/" ? path : ""}`;
}

export function providerIdentity(
  instanceKey: string,
  baseUrl: string,
  explicitName?: string,
): ProviderIdentity {
  const key = normalizeInstanceKey(instanceKey);
  return {
    instanceKey: key,
    providerId: providerIdForInstance(key),
    displayName: explicitName !== undefined
      ? validateDisplayName(explicitName, key)
      : displayNameFromBaseUrl(baseUrl),
  };
}

function parseProviderKeys(raw: string): string[] {
  const keys = raw.split(",").map(normalizeInstanceKey);
  const seen = new Set<string>();
  for (const key of keys) {
    if (seen.has(key)) throw new Error(`Duplicate OpenAI-compatible provider key ${JSON.stringify(key)}.`);
    seen.add(key);
  }
  return keys;
}

function disambiguateProviderNames(configs: ProviderEnvironmentConfig[]): ProviderEnvironmentConfig[] {
  const explicit = new Map<string, string>();
  for (const config of configs) {
    if (config.explicitName) {
      const prior = explicit.get(config.explicitName);
      if (prior) throw new Error(`Duplicate display NAME ${JSON.stringify(config.explicitName)} for providers ${JSON.stringify(prior)} and ${JSON.stringify(config.instanceKey)}.`);
      explicit.set(config.explicitName, config.instanceKey);
    }
  }
  const derivedCounts = new Map<string, number>();
  for (const config of configs) {
    if (!config.explicitName) derivedCounts.set(config.displayName, (derivedCounts.get(config.displayName) ?? 0) + 1);
  }
  return configs.map((config) => {
    if (config.explicitName) return config;
    if ((derivedCounts.get(config.displayName) ?? 0) < 2 && !explicit.has(config.displayName)) return config;
    return { ...config, displayName: `${config.displayName} (${config.instanceKey})` };
  });
}

/** Read the configured upstream instances in declaration order. */
export function readEnvironmentConfigs(
  env: Record<string, string | undefined> = runtimeEnvironment(),
): ProviderEnvironmentConfig[] {
  const raw = env[PROVIDERS_ENV_VAR];
  if (typeof raw !== "string") {
    throw new Error(`${PROVIDERS_ENV_VAR} is required and must contain at least one provider key.`);
  }
  const keys = parseProviderKeys(raw);
  if (keys.length === 0) throw new Error(`${PROVIDERS_ENV_VAR} must contain at least one provider key.`);
  const configs = keys.map((key) => {
    try {
      const config = configForInstance(env, key);
      const rawName = env[scopedName(key, "NAME")];
      const explicit = rawName === undefined ? undefined : validateDisplayName(rawName, key);
      const classifierApi = parseDecisionClassifierApi(env[scopedName(key, "CLASSIFIER_API")]);
      const classifierModelIds = parseClassifierModelIds(env[scopedName(key, "CLASSIFIER_MODELS")]);
      if (classifierModelIds.length > 0 && !classifierApi) {
        throw new Error("CLASSIFIER_MODELS requires CLASSIFIER_API (decisions, systemone, requesty, or openai-decisions).");
      }
      return {
        ...config,
        ...providerIdentity(key, config.baseUrl, explicit),
        apiKeyEnvVars: [scopedName(key, "API_KEY")],
        classifierApi,
        classifierModelIds,
        ...(explicit ? { explicitName: explicit } : {}),
      } satisfies ProviderEnvironmentConfig;
    } catch (error) {
      throw new Error(
        `Invalid configuration for OpenAI-compatible provider ${JSON.stringify(key)}: ${error instanceof Error ? error.message : String(error)}`,
        { cause: error },
      );
    }
  });
  const resolved = disambiguateProviderNames(configs);
  const ids = new Set<string>();
  const names = new Set<string>();
  for (const config of resolved) {
    if (ids.has(config.providerId)) throw new Error(`Duplicate provider ID ${JSON.stringify(config.providerId)}.`);
    if (names.has(config.displayName)) throw new Error(`Duplicate provider display name ${JSON.stringify(config.displayName)}.`);
    ids.add(config.providerId);
    names.add(config.displayName);
  }
  return resolved;
}

function fallbackApi(api: ApiMode): OpenAICompatibleApi {
  return api === "openai-responses" ? "openai-responses" : "openai-completions";
}

function remoteApi(value: unknown): OpenAICompatibleApi | undefined {
  if (typeof value !== "string") return undefined;
  switch (value.trim().toLowerCase()) {
    case "openai-responses":
    case "responses":
    case "response":
      return "openai-responses";
    case "openai-completions":
    case "chat-completions":
    case "completions":
      return "openai-completions";
    // Requesty uses `api: "chat"` for its model catalogue.  It describes the
    // catalogue, not an instruction to override an explicitly configured API.
    case "chat":
      return undefined;
    default:
      return undefined;
  }
}

function modelApi(record: UnknownRecord, configured: ApiMode): OpenAICompatibleApi {
  if (configured !== "auto") return fallbackApi(configured);
  const declared = remoteApi(record.api);
  if (declared) return declared;

  const endpoints = stringsValue(record, ["supported_endpoints", "model_info.supported_endpoints"])
    .map((endpoint) => endpoint.toLowerCase());
  const supportsResponses = endpoints.some((endpoint) => endpoint.endsWith("/responses"));
  const supportsChatCompletions = endpoints.some((endpoint) => endpoint.endsWith("/chat/completions"));
  const reasoning = booleanValue(record, ["supports_reasoning", "reasoning", "model_info.supports_reasoning"]) === true ||
    supportedParameters(record).some((parameter) => parameter.includes("reasoning") || parameter.includes("thinking"));

  // LiteLLM can expose both routes for a reasoning model, even though its
  // Chat Completions adapter rejects reasoning_effort when function tools are
  // present. Prefer Responses for that combination when the endpoint exists.
  if (reasoning && supportsResponses) return "openai-responses";
  if (supportsResponses && !supportsChatCompletions) return "openai-responses";
  if (supportsChatCompletions) return "openai-completions";
  return fallbackApi(configured);
}

function modelId(record: UnknownRecord): string | undefined {
  return stringValue(record, ["id", "model", "model_id", "modelId", "model_name", "name"]);
}

function modelName(record: UnknownRecord, id: string): string {
  return (
    stringValue(record, ["name", "display_name", "displayName", "model_canonical_name", "modelCanonicalName"]) ?? id
  );
}

function normalizeInput(record: UnknownRecord, defaults: ModelInput[]): ModelInput[] {
  const values = stringsValue(record, [
    "input_modalities",
    "inputModalities",
    "input",
    "modalities",
    "capabilities.input_modalities",
    "metadata.input_modalities",
    "model_info.input_modalities",
    "architecture.input_modalities",
  ]).map((value) => value.toLowerCase());
  const input: ModelInput[] = ["text"];
  const explicitVision = booleanValue(record, [
    "supports_vision",
    "supportsVision",
    "vision",
    "capabilities.vision",
    "metadata.supports_vision",
    "model_info.supports_vision",
  ]);
  if (
    values.some((value) => value === "image" || value === "images" || value === "vision" || value === "image_url") ||
    explicitVision === true
  ) {
    input.push("image");
  } else if (explicitVision === undefined && defaults.includes("image")) {
    input.push("image");
  }
  return input;
}

function supportedParameters(record: UnknownRecord): string[] {
  return stringsValue(record, [
    "supported_parameters",
    "supportedParameters",
    "capabilities.supported_parameters",
    "metadata.supported_parameters",
    "model_info.supported_parameters",
    "model_info.supported_openai_params",
  ]).map((value) => value.toLowerCase());
}

function inferReasoning(record: UnknownRecord, options: CatalogOptions): boolean {
  const explicit = booleanValue(record, [
    "supports_reasoning",
    "supportsReasoning",
    "reasoning",
    "capabilities.reasoning",
    "metadata.supports_reasoning",
    "model_info.supports_reasoning",
  ]);
  if (explicit !== undefined) return explicit;
  if (options.inferCapabilities !== false) {
    const parameters = supportedParameters(record);
    if (parameters.some((value) => value.includes("reasoning") || value.includes("thinking"))) return true;
  }
  return options.defaultReasoning ?? false;
}

function parseRate(value: unknown): number | undefined {
  if (typeof value === "number" && Number.isFinite(value) && value >= 0) return value;
  if (typeof value === "string" && value.trim().length > 0) {
    const parsed = Number(value);
    if (Number.isFinite(parsed) && parsed >= 0) return parsed;
  }
  return undefined;
}

function ratePerMillion(record: UnknownRecord, perMillionPaths: readonly string[], perTokenPaths: readonly string[]): number | undefined {
  const perMillion = parseRate(firstValue(record, perMillionPaths));
  if (perMillion !== undefined) return perMillion;
  const perToken = parseRate(firstValue(record, perTokenPaths));
  return perToken === undefined ? undefined : perToken * 1_000_000;
}

function tieredRatePaths(field: string, threshold: number): string[] {
  const thresholdK = Math.round(threshold / 1_000);
  const thresholdCompact = String(Math.round(threshold));
  return [
    `${field}_above_${thresholdCompact}_tokens`,
    `${field}_above_${thresholdK}k_tokens`,
    `model_info.${field}_above_${thresholdCompact}_tokens`,
    `model_info.${field}_above_${thresholdK}k_tokens`,
  ];
}

function extractTierThreshold(record: UnknownRecord): number {
  return Math.max(
    0,
    numberValue(record, [
      "prompt_tokens_threshold",
      "input_tokens_above",
      "inputTokensAbove",
      "threshold",
      "model_info.prompt_tokens_threshold",
      "model_info.input_tokens_above",
      "model_info.inputTokensAbove",
      "model_info.threshold",
    ]) ?? 0,
  );
}

function extractPricingRates(record: UnknownRecord, previous: ModelCost, threshold = 0): ModelCost {
  const input =
    ratePerMillion(
      record,
      [
        ...(threshold > 0 ? tieredRatePaths("input_per_million", threshold) : []),
        ...(threshold > 0 ? tieredRatePaths("input_cost_per_million", threshold) : []),
        "input_per_million",
        "input_price_per_million",
        "inputPricePerMillion",
        "prompt_per_million",
        "model_info.input_per_million",
        "model_info.input_price_per_million",
        "model_info.inputPricePerMillion",
        "model_info.prompt_per_million",
      ],
      [
        ...(threshold > 0 ? tieredRatePaths("input_per_token", threshold) : []),
        ...(threshold > 0 ? tieredRatePaths("input_cost_per_token", threshold) : []),
        "input_price",
        "prompt_price",
        "input_cost_per_token",
        "prompt_cost_per_token",
        "prompt",
        "model_info.input_price",
        "model_info.prompt_price",
        "model_info.input_cost_per_token",
        "model_info.prompt_cost_per_token",
        "model_info.prompt",
      ],
    ) ?? previous.input;
  const output =
    ratePerMillion(
      record,
      [
        ...(threshold > 0 ? tieredRatePaths("output_per_million", threshold) : []),
        ...(threshold > 0 ? tieredRatePaths("output_cost_per_million", threshold) : []),
        "output_per_million",
        "output_price_per_million",
        "outputPricePerMillion",
        "completion_per_million",
        "model_info.output_per_million",
        "model_info.output_price_per_million",
        "model_info.outputPricePerMillion",
        "model_info.completion_per_million",
      ],
      [
        ...(threshold > 0 ? tieredRatePaths("output_per_token", threshold) : []),
        ...(threshold > 0 ? tieredRatePaths("output_cost_per_token", threshold) : []),
        "output_price",
        "completion_price",
        "output_cost_per_token",
        "completion_cost_per_token",
        "completion",
        "model_info.output_price",
        "model_info.completion_price",
        "model_info.output_cost_per_token",
        "model_info.completion_cost_per_token",
        "model_info.completion",
      ],
    ) ?? previous.output;
  const cacheRead =
    ratePerMillion(
      record,
      [
        ...(threshold > 0 ? tieredRatePaths("cache_read_per_million", threshold) : []),
        ...(threshold > 0 ? tieredRatePaths("cache_read_input_token_cost_per_million", threshold) : []),
        "cache_read_per_million",
        "cached_per_million",
        "cacheReadPerMillion",
        "model_info.cache_read_per_million",
        "model_info.cached_per_million",
        "model_info.cacheReadPerMillion",
      ],
      [
        ...(threshold > 0 ? tieredRatePaths("cache_read_per_token", threshold) : []),
        ...(threshold > 0 ? tieredRatePaths("cache_read_input_token_cost", threshold) : []),
        "cached_price",
        "cache_read_price",
        "cache_read_cost_per_token",
        "cache_read_input_token_cost",
        "model_info.cached_price",
        "model_info.cache_read_price",
        "model_info.cache_read_cost_per_token",
        "model_info.cache_read_input_token_cost",
      ],
    ) ?? previous.cacheRead;
  const cacheWrite =
    ratePerMillion(
      record,
      [
        ...(threshold > 0 ? tieredRatePaths("cache_write_per_million", threshold) : []),
        ...(threshold > 0 ? tieredRatePaths("cache_creation_input_token_cost_per_million", threshold) : []),
        "cache_write_per_million",
        "caching_per_million",
        "cacheWritePerMillion",
        "model_info.cache_write_per_million",
        "model_info.caching_per_million",
        "model_info.cacheWritePerMillion",
      ],
      [
        ...(threshold > 0 ? tieredRatePaths("cache_write_per_token", threshold) : []),
        ...(threshold > 0 ? tieredRatePaths("cache_creation_input_token_cost", threshold) : []),
        "caching_price",
        "caching_5m_price",
        "cache_write_price",
        "cache_write_cost_per_token",
        "cache_creation_input_token_cost",
        "model_info.caching_price",
        "model_info.caching_5m_price",
        "model_info.cache_write_price",
        "model_info.cache_write_cost_per_token",
        "model_info.cache_creation_input_token_cost",
      ],
    ) ?? previous.cacheWrite;
  return { input, output, cacheRead, cacheWrite };
}

const TIERED_PRICE_FIELDS = new Set([
  "input_per_million", "input_cost_per_million", "input_per_token", "input_cost_per_token",
  "output_per_million", "output_cost_per_million", "output_per_token", "output_cost_per_token",
  "cache_read_per_million", "cache_read_input_token_cost_per_million", "cache_read_per_token", "cache_read_input_token_cost",
  "cache_write_per_million", "cache_creation_input_token_cost_per_million", "cache_write_per_token", "cache_creation_input_token_cost",
]);

function pricingTierThreshold(key: string): number | undefined {
  const match = /^(.*)_above_(\d+)(k)?_tokens$/u.exec(key);
  if (!match || !TIERED_PRICE_FIELDS.has(match[1]!)) return undefined;
  const threshold = Number(match[2]) * (match[3] ? 1_000 : 1);
  return Number.isFinite(threshold) && threshold > 0 ? threshold : undefined;
}

/**
 * Model APIs are inconsistent about pricing units. Pi expects dollars per
 * million tokens, while Requesty/LiteLLM-style metadata generally reports
 * dollars per token. Keep explicit `cost.input` fields in Pi's native units,
 * but normalize prompt/completion and *_cost_per_token fields here.
 */
function parseCosts(record: UnknownRecord): ModelCost {
  const zero: ModelCost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
  const pricing = firstValue(record, ["pricing", "prices"]);
  const entries = Array.isArray(pricing)
    ? pricing.map(asRecord).filter((entry): entry is UnknownRecord => entry !== undefined)
    : [];

  if (entries.length > 0) {
    const sorted = [...entries].sort(
      (left, right) =>
        (numberValue(left, ["prompt_tokens_threshold", "input_tokens_above", "inputTokensAbove", "threshold"]) ?? 0) -
        (numberValue(right, ["prompt_tokens_threshold", "input_tokens_above", "inputTokensAbove", "threshold"]) ?? 0),
    );
    let current = zero;
    const tiers: ModelCostTier[] = [];
    for (const entry of sorted) {
      const threshold = extractTierThreshold(entry);
      current = extractPricingRates(entry, current, threshold);
      if (threshold === 0) {
        // The first zero-threshold Requesty entry is the base price.
        continue;
      }
      tiers.push({ inputTokensAbove: threshold, ...current });
    }
    // If a provider omitted a zero-threshold entry, use the lowest tier as the
    // base and retain only the later tiers.
    const baseEntry = sorted.find(
      (entry) => extractTierThreshold(entry) === 0,
    );
    const base = baseEntry ? extractPricingRates(baseEntry, zero) : extractPricingRates(sorted[0]!, zero);
    return tiers.length > 0 ? { ...base, tiers } : base;
  }

  // `cost` is already documented as Pi's $/million-token shape. Preserve that
  // interpretation for backwards compatibility with custom-compatible APIs.
  const directCost = asRecord(firstValue(record, ["cost"]));
  if (directCost) {
    const inferred = extractPricingRates(directCost, zero);
    return {
      input: parseRate(firstValue(directCost, ["input", "prompt"])) ?? inferred.input,
      output: parseRate(firstValue(directCost, ["output", "completion"])) ?? inferred.output,
      cacheRead: parseRate(firstValue(directCost, ["cacheRead", "cache_read", "cached"])) ?? inferred.cacheRead,
      cacheWrite: parseRate(firstValue(directCost, ["cacheWrite", "cache_write", "caching"])) ?? inferred.cacheWrite,
    };
  }

  // LiteLLM commonly nests input_cost_per_token/output_cost_per_token under
  // model_info. A pricing object with prompt/completion uses the same
  // per-token convention; normalize both to Pi's native units.
  let inferred = extractPricingRates(record, zero);
  const pricingObject = asRecord(pricing);
  if (pricingObject) inferred = extractPricingRates(pricingObject, inferred);

  const sources = [record, asRecord(record.model_info), pricingObject].filter(
    (source): source is UnknownRecord => source !== undefined,
  );
  const thresholds = new Set<number>();
  for (const source of sources) {
    for (const [key, value] of Object.entries(source)) {
      const threshold = pricingTierThreshold(key);
      if (threshold !== undefined && parseRate(value) !== undefined) thresholds.add(threshold);
    }
  }
  if (thresholds.size > 0) {
    const tiers = [...thresholds]
      .sort((left, right) => left - right)
      .map((inputTokensAbove) => ({
        inputTokensAbove,
        ...extractPricingRates(asRecord(record.model_info) ?? record, inferred, inputTokensAbove),
      }));
    return { ...inferred, tiers };
  }
  return inferred;
}

const THINKING_LEVELS: readonly DiscoveredThinkingLevel[] = [
  "off", "minimal", "low", "medium", "high", "xhigh", "max",
];

function thinkingLevelKey(value: string): DiscoveredThinkingLevel | undefined {
  const normalized = value.trim().toLowerCase();
  if (normalized === "none") return "off";
  return THINKING_LEVELS.find((level) => level === normalized);
}

function parseThinkingLevelMap(record: UnknownRecord): DiscoveredThinkingLevelMap | undefined {
  const map: DiscoveredThinkingLevelMap = {};
  const explicit = asRecord(firstValue(record, [
    "thinking_level_map",
    "thinkingLevelMap",
    "model_info.thinking_level_map",
    "model_info.thinkingLevelMap",
  ]));
  for (const [rawLevel, rawValue] of Object.entries(explicit ?? {})) {
    const level = thinkingLevelKey(rawLevel);
    if (!level) continue;
    if (rawValue === null) map[level] = null;
    else if (typeof rawValue === "string" && rawValue.trim()) map[level] = rawValue.trim();
  }

  const explicitLevels = new Set(Object.keys(map));
  const effortLevels = firstValue(record, [
    "reasoning_effort_levels",
    "reasoningEffortLevels",
    "model_info.reasoning_effort_levels",
    "model_info.reasoningEffortLevels",
  ]);
  if (Array.isArray(effortLevels)) {
    for (const level of THINKING_LEVELS) {
      if (!explicitLevels.has(level)) map[level] = null;
    }
    for (const value of effortLevels) {
      if (typeof value !== "string") continue;
      const level = thinkingLevelKey(value);
      if (level && !explicitLevels.has(level)) map[level] = level === "off" ? "none" : value;
    }
  }

  const supportFields: Array<[string, DiscoveredThinkingLevel, string]> = [
    ["supports_none_reasoning_effort", "off", "none"],
    ["supports_minimal_reasoning_effort", "minimal", "minimal"],
    ["supports_low_reasoning_effort", "low", "low"],
    ["supports_medium_reasoning_effort", "medium", "medium"],
    ["supports_high_reasoning_effort", "high", "high"],
    ["supports_xhigh_reasoning_effort", "xhigh", "xhigh"],
    ["supports_max_reasoning_effort", "max", "max"],
  ];
  for (const [field, level, wireValue] of supportFields) {
    if (map[level] !== undefined) continue;
    const supported = booleanValue(record, [field, `model_info.${field}`]);
    if (supported === true) map[level] = wireValue;
    else if (supported === false) map[level] = null;
  }
  return Object.keys(map).length > 0 ? map : undefined;
}

function parseCompat(record: UnknownRecord, reasoning: boolean): DiscoveredModelCompat {
  const developerRole = booleanValue(record, [
    "supports_role_developer",
    "supportsDeveloperRole",
    "supports_developer_role",
    "capabilities.supports_role_developer",
    "metadata.supports_role_developer",
    "model_info.supports_role_developer",
  ]);
  const reasoningEffort = booleanValue(record, [
    "supports_reasoning_effort",
    "supportsReasoningEffort",
    "capabilities.supports_reasoning_effort",
    "metadata.supports_reasoning_effort",
    "model_info.supports_reasoning_effort",
  ]);
  const compat: DiscoveredModelCompat = {
    // A generic compatible endpoint is less likely to understand Pi's optional
    // `store` field.  Requesty and LiteLLM both safely accept the remaining
    // standard OpenAI fields.
    supportsStore: false,
    supportsDeveloperRole: developerRole ?? false,
    supportsUsageInStreaming:
      booleanValue(record, ["supports_usage_in_streaming", "supportsUsageInStreaming"]) ?? true,
    supportsFinishReason: booleanValue(record, ["supports_finish_reason", "supportsFinishReason"]) ?? true,
    supportsStrictMode: booleanValue(record, ["supports_strict_mode", "supportsStrictMode"]) ?? false,
    supportsOpenAIGrammarTools: false,
    supportsLongCacheRetention: false,
  };

  if (reasoningEffort !== undefined) {
    compat.supportsReasoningEffort = reasoningEffort;
  } else if (reasoning) {
    compat.supportsReasoningEffort = true;
  }

  const maxTokensField = stringValue(record, ["max_tokens_field", "maxTokensField"]);
  if (maxTokensField === "max_tokens" || maxTokensField === "max_completion_tokens") {
    compat.maxTokensField = maxTokensField;
  }

  const strict = booleanValue(record, ["supports_strict_tools", "supportsStrictTools"]);
  if (strict !== undefined) compat.supportsStrictMode = strict;

  const thinkingFormat = stringValue(record, [
    "thinking_format",
    "thinkingFormat",
    "model_info.thinking_format",
    "model_info.thinkingFormat",
  ]);
  if (thinkingFormat && COMPAT_THINKING_FORMATS.has(thinkingFormat as NonNullable<DiscoveredModelCompat["thinkingFormat"]>)) {
    compat.thinkingFormat = thinkingFormat as DiscoveredModelCompat["thinkingFormat"];
  }

  return compat;
}

function payloadModels(payload: unknown): unknown[] {
  if (Array.isArray(payload)) return payload;
  const object = asRecord(payload);
  if (!object) throw new Error("The /v1/models response must be a JSON object or array.");
  const data = object.data ?? object.models;
  if (!Array.isArray(data)) {
    throw new Error('The /v1/models response does not contain a "data" array.');
  }
  return data;
}

function mergeModelInfo(payload: unknown, infoPayload: unknown): unknown {
  const infoById = new Map<string, UnknownRecord>();
  for (const item of payloadModels(infoPayload)) {
    const info = asRecord(item);
    const id = info && modelId(info);
    if (info && id && !infoById.has(id)) infoById.set(id, info);
  }
  return {
    data: payloadModels(payload).map((item) => {
      const record = asRecord(item);
      if (!record) return item;
      const info = infoById.get(modelId(record) ?? "");
      if (!info) return item;
      return {
        ...record,
        model_info: {
          ...(asRecord(info.model_info) ?? {}),
          ...(asRecord(record.model_info) ?? {}),
        },
      };
    }),
  };
}

/** Convert an OpenAI-compatible model-list response to Pi model definitions. */
export function parseModelCatalog(payload: unknown, options: CatalogOptions): DiscoveredModel[] {
  const baseUrl = normalizeBaseUrl(options.baseUrl);
  const fallbackContextWindow = positiveNumber(options.defaultContextWindow, DEFAULT_CONTEXT_WINDOW);
  const fallbackMaxTokens = positiveNumber(options.defaultMaxTokens, DEFAULT_MAX_TOKENS);
  const defaults: ModelInput[] = options.defaultInput?.includes("image") ? ["text", "image"] : ["text"];
  const seen = new Set<string>();
  const models: DiscoveredModel[] = [];

  for (const item of payloadModels(payload)) {
    const record = asRecord(item);
    if (!record) continue;
    const id = modelId(record);
    if (!id || seen.has(id)) continue;
    seen.add(id);

    const reasoning = inferReasoning(record, options);
    const thinkingLevelMap = parseThinkingLevelMap(record);
    const contextWindow = positiveNumber(
      numberValue(record, [
        "context_window",
        "contextWindow",
        "max_context_length",
        "maxContextLength",
        "max_model_len",
        "maxModelLen",
        "max_input_tokens",
        "metadata.context_window",
        "model_info.context_window",
        "model_info.max_context_length",
        "model_info.max_model_len",
        "model_info.max_input_tokens",
      ]),
      fallbackContextWindow,
    );
    const maxTokens = positiveNumber(
      numberValue(record, [
        "max_output_tokens",
        "maxOutputTokens",
        "max_tokens",
        "maxTokens",
        "max_completion_tokens",
        "maxCompletionTokens",
        "metadata.max_output_tokens",
        "model_info.max_output_tokens",
        "model_info.max_tokens",
        "model_info.max_model_len",
      ]),
      fallbackMaxTokens,
    );

    models.push({
      id,
      name: modelName(record, id),
      api: modelApi(record, options.api),
      baseUrl,
      reasoning,
      ...(thinkingLevelMap ? { thinkingLevelMap } : {}),
      input: normalizeInput(record, defaults),
      cost: parseCosts(record),
      contextWindow,
      maxTokens,
      compat: parseCompat(record, reasoning),
    });
  }

  return models;
}

function errorBody(body: string, apiKey: string | undefined): string {
  let safe = body.trim();
  if (apiKey && apiKey.length > 0) safe = safe.replaceAll(apiKey, "[redacted]");
  if (safe.length > 800) safe = `${safe.slice(0, 800)}…`;
  return safe;
}

function requestSignal(signal: AbortSignal | undefined, timeoutMs: number): { signal: AbortSignal; dispose: () => void } {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(new Error("Model discovery timed out")), timeoutMs);
  const combined = signal ? AbortSignal.any([signal, controller.signal]) : controller.signal;
  return {
    signal: combined,
    dispose: () => clearTimeout(timeout),
  };
}

/** Fetch and parse `GET <baseUrl>/models` (normally `/v1/models`). */
export async function fetchOpenAICompatibleCatalog(options: FetchCatalogOptions): Promise<DiscoveredModel[]> {
  const baseUrl = normalizeBaseUrl(options.baseUrl);
  const timeoutMs = positiveNumber(options.timeoutMs, DEFAULT_DISCOVERY_TIMEOUT_MS);
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  if (typeof fetchImpl !== "function") throw new Error("This runtime does not provide fetch().");

  const request = requestSignal(options.signal, timeoutMs);
  try {
    const headers: Record<string, string> = { Accept: "application/json" };
    const apiKey = options.apiKey?.trim();
    if (apiKey) headers.Authorization = `Bearer ${apiKey}`;

    const response = await fetchImpl(modelsEndpoint(baseUrl), {
      method: "GET",
      headers,
      signal: request.signal,
    });
    if (!response.ok) {
      const body = await response.text().catch(() => "");
      const suffix = errorBody(body, apiKey);
      throw new Error(
        `Model discovery failed with HTTP ${response.status}${response.statusText ? ` ${response.statusText}` : ""}${suffix ? `: ${suffix}` : "."}`,
      );
    }

    let payload: unknown;
    try {
      payload = await response.json();
    } catch {
      throw new Error("Model discovery returned invalid JSON.");
    }
    options.signal?.throwIfAborted();

    try {
      const infoResponse = await fetchImpl(modelInfoEndpoint(baseUrl), {
        method: "GET",
        headers,
        signal: request.signal,
      });
      if (infoResponse.ok) {
        const infoPayload: unknown = await infoResponse.json();
        options.signal?.throwIfAborted();
        payload = mergeModelInfo(payload, infoPayload);
      }
    } catch {
      // `/model/info` is a LiteLLM extension, not part of the OpenAI API.
      // Model discovery must remain usable with gateways that do not expose it.
      options.signal?.throwIfAborted();
    }

    return parseModelCatalog(payload, { ...options, baseUrl });
  } finally {
    request.dispose();
  }
}

export function isOffline(env: Record<string, string | undefined> = runtimeEnvironment()): boolean {
  const value = env.PI_OFFLINE?.trim().toLowerCase();
  return value === "1" || value === "true" || value === "yes";
}

export function isDebugEnabled(
  env: Record<string, string | undefined> = runtimeEnvironment(),
  instanceKey?: string,
): boolean {
  if (!instanceKey) return false;
  return envBoolean(env, [scopedName(normalizeInstanceKey(instanceKey), "DEBUG")], false);
}
