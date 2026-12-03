import { calculateCost } from "@earendil-works/pi-ai/models";
import type {
  ClassifierApi,
  ClassifierContext,
  ClassifierModel,
  ClassifierOptions,
  ClassifierResult,
  ProviderClassifier,
} from "@earendil-works/pi-ai";

import type { DecisionClassifierApi } from "./model-catalog.ts";

const ROUTES: Record<DecisionClassifierApi, string> = {
  "openai-decisions": "decisions",
  "requesty-decisions": "decisions",
  "typesafe-system-one": "systemone",
  "requesty-questions": "chat/completions",
};

type RecordValue = Record<string, unknown>;

const DEFAULT_CLASSIFIER_TIMEOUT_MS = 60_000;

function isRecord(value: unknown): value is RecordValue {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function textValue(value: unknown): string | undefined {
  return typeof value === "string" ? value : undefined;
}

function requestUrl(model: ClassifierModel<ClassifierApi>, api: DecisionClassifierApi): URL {
  const base = model.baseUrl.replace(/\/+$/u, "");
  return new URL(`${base}/${ROUTES[api]}`);
}

function wireSystemOneQuestions(context: ClassifierContext): RecordValue {
  return Object.fromEntries(Object.entries(context.questions).map(([name, question]) => [
    name,
    question.type === "bool" ? { ...question, type: "noul" } : question,
  ]));
}

function decisionInstructions(instructions: string, criteria: { true: string; false: string }): string {
  return `${instructions}\n\nTrue means: ${criteria.true}\nFalse means: ${criteria.false}`;
}

function wireDecisionQuestions(context: ClassifierContext): RecordValue[] {
  return Object.entries(context.questions).map(([name, question]) => {
    if (question.type === "bool") {
      return {
        type: "predicate",
        name,
        instructions: decisionInstructions(question.instructions, question.criteria),
      };
    }
    if (question.type === "choice") {
      return {
        type: "choice",
        name,
        instructions: question.instructions,
        choices: Object.entries(question.criteria).map(([value, description]) => ({ value, description })),
      };
    }
    return {
      type: "score",
      name,
      instructions: question.instructions,
      levels: question.criteria.map((label) => ({ label })),
    };
  });
}

function requestPayload(
  model: ClassifierModel<ClassifierApi>,
  context: ClassifierContext,
  api: DecisionClassifierApi,
): RecordValue {
  if (api === "openai-decisions") {
    return {
      model: model.id,
      input: JSON.stringify(context.state),
      questions: wireDecisionQuestions(context),
    };
  }
  if (api === "requesty-decisions") {
    return {
      model: model.id,
      input: JSON.stringify(context.state),
      questions: wireSystemOneQuestions(context),
    };
  }
  if (api === "typesafe-system-one") {
    return {
      model: model.id,
      state: context.state,
      questions: wireSystemOneQuestions(context),
    };
  }
  return {
    model: model.id,
    messages: [{ role: "user", content: JSON.stringify(context.state) }],
    response_format: {
      type: "questions",
      questions: wireSystemOneQuestions(context),
    },
    stream: false,
  };
}

function parsedRequestyBody(body: unknown): RecordValue {
  if (!isRecord(body)) throw new Error("Requesty returned an unexpected chat-completions response.");
  const choices = body.choices;
  const first = Array.isArray(choices) ? choices[0] : undefined;
  const message = isRecord(first) && isRecord(first.message) ? first.message : undefined;
  const content = textValue(message?.content);
  if (!content) throw new Error("Requesty decision response did not contain assistant JSON content.");
  try {
    const parsed: unknown = JSON.parse(content);
    if (!isRecord(parsed)) throw new Error();
    return parsed;
  } catch {
    throw new Error("Requesty decision response contained invalid JSON content.");
  }
}

function requiredNumber(label: string, value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value)) throw new Error(`Decision API returned an invalid ${label}.`);
  return value;
}

function parseSystemOneAnswers(body: unknown, context: ClassifierContext): RecordValue {
  if (!isRecord(body) || !isRecord(body.answers)) throw new Error("System One API returned an unexpected response.");
  const answers: RecordValue = {};
  for (const [name, question] of Object.entries(context.questions)) {
    const answer = body.answers[name];
    if (!isRecord(answer)) throw new Error(`System One API omitted answer ${JSON.stringify(name)}.`);
    if (question.type === "bool") {
      if (answer.type !== "noul") throw new Error(`System One API returned an invalid answer for ${JSON.stringify(name)}.`);
      answers[name] = { type: "bool", probability: requiredNumber(`${name}.noul`, answer.noul) };
    } else if (question.type === "choice") {
      if (answer.type !== "choice" || typeof answer.choice !== "string" || !isRecord(answer.probabilities)) {
        throw new Error(`System One API returned an invalid answer for ${JSON.stringify(name)}.`);
      }
      answers[name] = {
        type: "choice",
        choice: answer.choice,
        confidence: requiredNumber(`${name}.confidence`, answer.confidence),
        probabilities: numericMap(answer.probabilities, name),
      };
    } else {
      if (answer.type !== "score") throw new Error(`System One API returned an invalid answer for ${JSON.stringify(name)}.`);
      answers[name] = {
        type: "score",
        score: requiredNumber(`${name}.score`, answer.score),
        confidence: requiredNumber(`${name}.confidence`, answer.confidence),
      };
    }
  }
  return answers;
}

function parseDecisionsAnswers(body: unknown, context: ClassifierContext): RecordValue {
  if (!isRecord(body) || !Array.isArray(body.answers)) throw new Error("Decisions API returned an unexpected response.");
  const byName = new Map<string, unknown>();
  for (const item of body.answers) {
    if (isRecord(item) && typeof item.name === "string") byName.set(item.name, item);
  }
  const answers: RecordValue = {};
  for (const [name, question] of Object.entries(context.questions)) {
    const answer = byName.get(name);
    if (!isRecord(answer)) throw new Error(`Decisions API omitted answer ${JSON.stringify(name)}.`);
    if (question.type === "bool") {
      if (answer.type !== "predicate") throw new Error(`Decisions API returned an invalid answer for ${JSON.stringify(name)}.`);
      answers[name] = { type: "bool", probability: requiredNumber(`${name}.probability`, answer.probability) };
    } else if (question.type === "choice") {
      if (answer.type !== "choice" || (typeof answer.choice !== "string" && typeof answer.choice !== "boolean") || !isRecord(answer.probabilities)) {
        throw new Error(`Decisions API returned an invalid answer for ${JSON.stringify(name)}.`);
      }
      const choice = String(answer.choice);
      const probabilities = numericMap(answer.probabilities, name);
      answers[name] = {
        type: "choice",
        choice,
        confidence: typeof answer.confidence === "number" ? answer.confidence : requiredNumber(`${name}.probability`, probabilities[choice]),
        probabilities,
      };
    } else {
      if (answer.type !== "score") throw new Error(`Decisions API returned an invalid answer for ${JSON.stringify(name)}.`);
      answers[name] = {
        type: "score",
        score: requiredNumber(`${name}.score`, answer.score),
        confidence: requiredNumber(`${name}.confidence`, answer.confidence),
      };
    }
  }
  return answers;
}

function numericMap(value: RecordValue, name: string): Record<string, number> {
  return Object.fromEntries(Object.entries(value).map(([key, probability]) => [
    key,
    requiredNumber(`${name}.probabilities.${key}`, probability),
  ]));
}

function parseUsage(value: unknown, model: ClassifierModel<ClassifierApi>): ClassifierResult["usage"] {
  if (!isRecord(value)) return undefined;
  const input = typeof value.input_tokens === "number"
    ? value.input_tokens
    : typeof value.prompt_tokens === "number" ? value.prompt_tokens : 0;
  const output = typeof value.output_tokens === "number"
    ? value.output_tokens
    : typeof value.completion_tokens === "number" ? value.completion_tokens : 0;
  if (!Number.isFinite(input) || !Number.isFinite(output) || (input <= 0 && output <= 0)) return undefined;
  const usage: NonNullable<ClassifierResult["usage"]> = {
    input,
    output,
    cacheRead: 0,
    cacheWrite: 0,
    totalTokens: input + output,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  };
  calculateCost(model, usage);
  return usage;
}

function safeBody(body: string, apiKey: string | undefined): string {
  let safe = body.trim();
  if (apiKey) safe = safe.replaceAll(apiKey, "[redacted]");
  return safe.length > 800 ? `${safe.slice(0, 800)}…` : safe;
}

function applyHeaders(model: ClassifierModel<ClassifierApi>, options?: ClassifierOptions): Headers {
  const headers = new Headers({ Authorization: `Bearer ${options?.apiKey ?? ""}`, "Content-Type": "application/json", Accept: "application/json" });
  for (const source of [model.headers, options?.headers]) {
    if (!source) continue;
    for (const [name, value] of Object.entries(source)) {
      if (value === null) headers.delete(name);
      else headers.set(name, value);
    }
  }
  return headers;
}

function resultBase(model: ClassifierModel<ClassifierApi>): ClassifierResult {
  return {
    api: model.api,
    provider: model.provider,
    model: model.id,
    answers: {},
    stopReason: "stop",
    timestamp: Date.now(),
  };
}

/** Build a Pi classifier transport for gateway Decisions, System One, or Requesty questions. */
export function decisionClassifier(api: DecisionClassifierApi): ProviderClassifier {
  return {
    async classify(model, context, options) {
      const result = resultBase(model);
      try {
        if (model.api !== api) throw new Error(`Unsupported decision classifier API: ${model.api}`);
        if (!options?.apiKey) throw new Error(`No API key for provider: ${model.provider}`);

        let payload: unknown = requestPayload(model, context, api);
        const transformed = await options.onPayload?.(payload, model);
        if (transformed !== undefined) payload = transformed;

        const timeout = AbortSignal.timeout(
          options.timeoutMs && options.timeoutMs > 0 ? options.timeoutMs : DEFAULT_CLASSIFIER_TIMEOUT_MS,
        );
        const signal = options.signal ? AbortSignal.any([options.signal, timeout]) : timeout;
        const fetchImpl = options.fetch ?? globalThis.fetch;
        const response = await fetchImpl(requestUrl(model, api), {
          method: "POST",
          headers: applyHeaders(model, options),
          body: JSON.stringify(payload),
          signal,
        });
        const text = await response.text();
        if (!response.ok) {
          const detail = safeBody(text, options.apiKey);
          throw new Error(`${api} request failed with HTTP ${response.status}${detail ? `: ${detail}` : "."}`);
        }

        let body: unknown;
        try {
          body = JSON.parse(text);
        } catch {
          throw new Error(`${api} returned invalid JSON.`);
        }
        await options.onResponse?.({ status: response.status, headers: Object.fromEntries(response.headers.entries()) }, model);
        const output = api === "openai-decisions"
          ? parseDecisionsAnswers(body, context)
          : api === "requesty-questions"
            ? parseSystemOneAnswers({ answers: parsedRequestyBody(body) }, context)
            : parseSystemOneAnswers(body, context);
        result.answers = output as ClassifierResult["answers"];
        const usage = isRecord(body) ? parseUsage(body.usage, model) : undefined;
        if (usage) result.usage = usage;
        return result;
      } catch (error) {
        result.stopReason = options?.signal?.aborted ? "aborted" : "error";
        result.errorMessage = error instanceof Error ? error.message : String(error);
        if (options?.apiKey) result.errorMessage = result.errorMessage.replaceAll(options.apiKey, "[redacted]");
        return result;
      }
    },
  };
}
