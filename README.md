# Dynamic OpenAI-compatible provider for Pi

This directory contains a Pi extension that registers the provider
`openai-compatible`. It delegates requests to Pi's built-in OpenAI-compatible
adapters and discovers models from:

```text
GET <base URL>/v1/models
```

It supports both the standard Chat Completions API and the OpenAI Responses API. It can also register structured classifier models for gateway Decisions (`/v1/decisions`), System One (`/v1/systemone`), or Requesty's documented `response_format: { type: "questions" }` interface. Classifiers are non-streaming and separate from chat models. The model catalogue is fetched by the asynchronous extension factory before startup, and is fetched again by Pi's model refresh flow. The last successful catalogue is persisted by Pi's model store, so cached models remain available when a server is temporarily offline.

## Install a release

This is distributed as a Pi package through Git. npm publication is not
required. Install a stable, immutable release tag globally:

```bash
pi install git:github.com/holygrolli/pi-openai-compatible-provider@v0.1.0
```

For a project-local installation, record the package in `.pi/settings.json`:

```bash
pi install git:github.com/holygrolli/pi-openai-compatible-provider@v0.1.0 -l
```

To try a release without adding it to settings:

```bash
pi -e git:github.com/holygrolli/pi-openai-compatible-provider@v0.1.0
```

Replace `v0.1.0` with a later release tag to upgrade a pinned installation.
Review extension source before installing it: Pi extensions run with the full
permissions of the Pi process. This package requires Node.js `>=22.19.0` and Pi `>=1.0.0`.

## Development and releases

The repository uses Git-only releases. It remains marked `private` in
`package.json` intentionally: there is no npm publishing workflow or npm
registry credential.

Pull requests must pass the CI workflow. Use Conventional Commit pull-request
titles because Release Please uses the squash-merged title to determine the
next version and changelog entry:

| Title | Version impact |
| --- | --- |
| `fix: ...` | Patch release |
| `feat: ...` | Minor release |
| `feat!: ...` or a `BREAKING CHANGE:` footer | Major release |
| `docs:`, `test:`, `ci:`, `chore:` | No release by default |

After changes reach `main`, Release Please opens or updates one release PR.
A maintainer reviews and merges that PR. Release Please then commits the
version and `CHANGELOG.md`, creates the matching `vX.Y.Z` tag and GitHub
Release, and the release workflow verifies that exact tag before attaching a
package tarball and SHA-256 checksum.

The release workflow authenticates through the same GitHub App pattern used
by the maintainer's other repositories. Configure these repository secrets:

- `TOKEN_APP_ID` — the GitHub App ID;
- `TOKEN_APP_PRIVATE_KEY` — the App's PEM private key.

The workflow creates a short-lived installation token with
`tibdex/github-app-token` and passes it to Release Please and `gh`. This means
generated release PRs, tags, and releases can trigger normal CI. The App must
be installed on this repository with permission to read/write repository
contents, issues, pull requests, and metadata. Enable the repository setting
that allows GitHub Actions to create and approve pull requests if required.
Never use an API key or provider credential for these secrets.

For a local workflow check, install [`act`](https://github.com/nektos/act) and
run the CI job with a runner image appropriate for the host architecture:

```bash
act pull_request -j test --matrix node-version:24.x \
  -P ubuntu-latest=catthehacker/ubuntu:act-22.04

# Validate the release workflow graph without calling GitHub or mutating tags
act push -j release-please --dryrun \
  -P ubuntu-latest=catthehacker/ubuntu:act-22.04
```

The release workflow's real Release Please/API execution should only be run by
GitHub Actions with the configured release token. The first release must be
bootstrapped deliberately: create `v0.1.0` from the reviewed initial-release
commit, then let subsequent releases be managed by Release Please. Do not
create a second `v0.1.0` release PR/tag.

## Run it

From this directory, load it explicitly:

```bash
pi -e ./index.ts --list-models
# The package manifest also supports: pi -e . --list-models
```

To make this project-local package load automatically after the project is
trusted, install the local package into project settings:

```bash
pi install ./ -l
```

The root URL and `/v1` form are both accepted. The extension normalizes either
form and fetches the catalogue from `/v1/models`. It also tries LiteLLM's
`/v1/model/info` endpoint on each refresh to enrich catalog entries with
reasoning levels, supported endpoints, and pricing. Providers that do not expose
this optional endpoint continue to work.

### Multiple OpenAI-compatible providers

Use `OPENAI_COMPATIBLE_PROVIDERS` to configure independent upstream instances.
The list is explicit and its order is retained during registration; keys are
case-insensitive stable identifiers containing only letters, numbers, `_`, and
`-`.

```bash
export OPENAI_COMPATIBLE_PROVIDERS='requesty,local'

export OPENAI_COMPATIBLE_REQUESTY_BASE_URL='https://router.eu.requesty.ai/v1'
export OPENAI_COMPATIBLE_REQUESTY_API_KEY='your-requesty-key'
export OPENAI_COMPATIBLE_REQUESTY_API='auto'
export OPENAI_COMPATIBLE_REQUESTY_NAME='Requesty EU'

export OPENAI_COMPATIBLE_LOCAL_BASE_URL='http://localhost:4000/v1'
export OPENAI_COMPATIBLE_LOCAL_API_KEY='your-local-key'
export OPENAI_COMPATIBLE_LOCAL_API='openai-completions'
export OPENAI_COMPATIBLE_LOCAL_NAME='Local LiteLLM'

pi -e ./index.ts --list-models
```

Every named group supports the following variables. `NAME` is optional; URL
host, port, and non-`/v1` path are used for the default display label.

| Purpose | Variable |
| --- | --- |
| Provider display label | `OPENAI_COMPATIBLE_<KEY>_NAME` |
| Base URL | `OPENAI_COMPATIBLE_<KEY>_BASE_URL` |
| API mode | `OPENAI_COMPATIBLE_<KEY>_API` |
| API key | `OPENAI_COMPATIBLE_<KEY>_API_KEY` |
| Discovery timeout | `OPENAI_COMPATIBLE_<KEY>_MODEL_TIMEOUT_MS` |
| Default context window | `OPENAI_COMPATIBLE_<KEY>_CONTEXT_WINDOW` |
| Default max output | `OPENAI_COMPATIBLE_<KEY>_MAX_TOKENS` |
| Default reasoning | `OPENAI_COMPATIBLE_<KEY>_DEFAULT_REASONING` |
| Default input | `OPENAI_COMPATIBLE_<KEY>_DEFAULT_INPUT` |
| Capability inference | `OPENAI_COMPATIBLE_<KEY>_INFER_CAPABILITIES` |
| Debug logging | `OPENAI_COMPATIBLE_<KEY>_DEBUG` |
| Classifier API (`decisions`, `systemone`, `requesty`, or `openai-decisions`) | `OPENAI_COMPATIBLE_<KEY>_CLASSIFIER_API` |
| Classifier model IDs (comma-separated) | `OPENAI_COMPATIBLE_<KEY>_CLASSIFIER_MODELS` |

The **instance key** (`requesty`) is the stable configuration and persistence
identity. Pi's **provider ID** is derived from it (`openai-compatible-requesty`)
and is the selector, credential, and model-cache boundary. The **display name**
(`Requesty EU`) is only the human-facing label. Keep the instance key stable:
changing it creates a new Pi provider identity, credential slot, and model
cache. Remote model IDs are not rewritten, so two providers may expose the
same ID safely:

```text
/model openai-compatible-requesty/vertex/claude-sonnet-4-5
/model openai-compatible-local/vertex/claude-sonnet-4-5
/login openai-compatible-requesty
/login openai-compatible-local
```

Keep the instance key stable: it is part of the provider identity and model
cache boundary. Do not put API keys in this repository, shell scripts
committed to it, or package settings.

### Requesty EU example

Do not put an API key in this repository. Set it in the scoped environment:

```bash
export OPENAI_COMPATIBLE_PROVIDERS='requesty'
export OPENAI_COMPATIBLE_REQUESTY_BASE_URL='https://router.eu.requesty.ai/v1'
export OPENAI_COMPATIBLE_REQUESTY_API_KEY='your-requesty-key'
export OPENAI_COMPATIBLE_REQUESTY_API='auto'
pi -e ./index.ts --list-models
```

Requesty documents the EU OpenAI-compatible base URL as
`https://router.eu.requesty.ai/v1`. Set it explicitly when using the named
configuration. To use the Responses API explicitly, set
`OPENAI_COMPATIBLE_REQUESTY_API=openai-responses`; use
`openai-completions` for Chat Completions. `chat`, `chat-completions`,
`completions`, `responses`, `response`, `both`, and `mixed` are accepted chat
API aliases; `both`/`mixed` are aliases for `auto`.

### Decision/classifier models

Set `CLASSIFIER_API` and `CLASSIFIER_MODELS` on the same named provider to register typed decision models. An explicit model ID is registered even if `/v1/models` does not list it; matching catalog metadata is used when available. Configure the exact Decision model ID as `azure/decision-1@swedencentral` when that ID is enabled for your account:

```bash
export OPENAI_COMPATIBLE_PROVIDERS='requesty'
export OPENAI_COMPATIBLE_REQUESTY_BASE_URL='https://router.eu.requesty.ai/v1'
export OPENAI_COMPATIBLE_REQUESTY_API_KEY='your-requesty-key'
export OPENAI_COMPATIBLE_REQUESTY_CLASSIFIER_API='decisions'
export OPENAI_COMPATIBLE_REQUESTY_CLASSIFIER_MODELS='azure/decision-1@swedencentral'
```

`CLASSIFIER_API=decisions` calls Requesty's `POST /v1/decisions`; set it to
`systemone` to call `POST /v1/systemone`. Both paths use the same configured
base URL and scoped bearer credential. The Requesty `/v1/decisions` body uses
`input` plus a named question map (`noul`, `choice`, or `score`); System One
uses `state` plus that question map. Both return normalized typed answers.
These exact paths, the model ID `azure/decision-1@swedencentral`, and the
scoped API key were verified against the configured Requesty endpoint.

`CLASSIFIER_API=requesty` is also available for Requesty's documented
`POST /v1/chat/completions` decision interface with
`response_format: { type: "questions", questions: ... }`. Use this mode only
for model/key combinations approved for that interface. For another gateway
whose `/v1/decisions` expects OpenAI's array-of-questions wire format, select
`CLASSIFIER_API=openai-decisions` instead.

Each provider instance selects one classifier route. To keep both Requesty
routes available at once in Pi, configure two named instances with the same
base URL, API key, and classifier model ID, setting one instance to
`decisions` and the other to `systemone`. Alternatively, change the single
instance's `CLASSIFIER_API` value to switch endpoints. The extension maps Pi's
typed `bool`, `choice`, and `score` questions and returns normalized answers.

Classifier models are not chat models. Other extensions can invoke one via Pi's
model registry:

```ts
const model = ctx.modelRegistry.getModelOfType(
  "classifier",
  "openai-compatible-requesty",
  "azure/decision-1@swedencentral",
);
if (!model) throw new Error("Classifier model is not configured");
const result = await ctx.modelRegistry.classify(model, {
  state: { ticket: "I was charged twice and need a refund." },
  questions: {
    refund: {
      type: "bool",
      instructions: "Is the customer asking for a refund?",
      criteria: { true: "They request a refund.", false: "They do not request a refund." },
    },
    urgency: {
      type: "choice",
      instructions: "How urgent is the issue?",
      criteria: { low: "Can wait.", high: "Needs action today." },
    },
  },
});
```

`result.answers` contains probabilities and typed selections. The registry
resolves the provider's scoped credential at request time; API keys are never
copied into model definitions.

## LiteLLM and self-hosted servers

```bash
export OPENAI_COMPATIBLE_PROVIDERS='local'
export OPENAI_COMPATIBLE_LOCAL_BASE_URL='http://localhost:4000/v1'
export OPENAI_COMPATIBLE_LOCAL_API_KEY='your-local-or-litellm-key'
export OPENAI_COMPATIBLE_LOCAL_API='openai-completions'
pi -e ./index.ts --list-models
```

If the configured URL has no `/v1` suffix, `/v1` is added automatically. Only
`OPENAI_COMPATIBLE_PROVIDERS` and its scoped
`OPENAI_COMPATIBLE_<KEY>_*` variables are recognized; there is no unsuffixed
or unsuffixed environment-variable fallback.

## Dynamic refresh

The initial asynchronous fetch makes models available to `--list-models`.
Pi also refreshes the provider when the model selector opens. In an interactive session, use the aggregate command to refresh every
configured upstream, or pass an instance key/provider ID to target one:

```text
/refresh-openai-compatible-models
/refresh-openai-compatible-models local
/refresh-openai-compatible-models openai-compatible-requesty
```

The command reports each provider's display name, provider ID, endpoint, model
count, and independent errors. A failed or offline endpoint does not prevent a
healthy provider from starting or refreshing. Each provider keeps its own last
successful Pi model-store catalogue, so cached models remain usable when its
endpoint is temporarily unavailable. `PI_OFFLINE=1` and `pi --offline` skip
network discovery for all instances.
The extension honors `PI_OFFLINE=1` and `pi --offline`, skips network discovery,
and uses any previously persisted catalogue.

## Model-list metadata

The mapper understands the normal OpenAI `{ "data": [{ "id": "..." }] }`
shape, a top-level array, and a `{ "models": [...] }` compatibility shape. It
also understands common metadata from Requesty and LiteLLM, including:

- `context_window`, `max_output_tokens`, and common aliases;
- `supports_vision` / input modalities;
- `supports_reasoning` and supported parameter lists, including LiteLLM's
  `model_info.supports_reasoning` and `model_info.supported_openai_params`;
- LiteLLM `model_info.supported_endpoints`: with API mode `auto`, reasoning
  models use `/responses` when LiteLLM advertises it, avoiding the known
  Chat Completions restriction on reasoning effort with function tools;
- LiteLLM `reasoning_effort_levels` and per-level support flags are mapped to
  Pi's `thinkingLevelMap`; nested `model_info.thinking_format` is also read;
- `supports_role_developer`;
- Requesty's tiered `pricing` entries and LiteLLM `model_info` pricing fields
  such as `input_cost_per_token`, `output_cost_per_token`,
  `cache_read_input_token_cost`, and `cache_creation_input_token_cost` (per-token
  prices are converted to Pi's dollars-per-million-token rates, including
  long-context `*_above_<N>k_tokens` tiers).

Unknown or malformed model records are ignored, duplicate IDs are removed, and
all HTTP errors are surfaced without including the API key.

## Tests

Catalog discovery, classifier request/response mapping, and credential headers
are covered without external services:

```bash
npm test
npm run check
```

`test.ts` uses mocked fetch implementations to verify URL normalization,
Authorization handling, Requesty-style metadata, tiered pricing, chat API
selection, and the `/v1/decisions`, `/v1/systemone`, and Requesty
`/v1/chat/completions` classifier wire formats. The standard chat stream still
uses Pi's built-in `openAICompletionsApi()` and `openAIResponsesApi()` adapters;
classifier calls are non-streaming and return typed answers through Pi's
classifier API.
