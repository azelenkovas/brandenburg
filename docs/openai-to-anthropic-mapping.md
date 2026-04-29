# OpenAI → Anthropic API Mapping Guide

This guide describes how to translate incoming OpenAI-compatible requests into
Anthropic requests, and how to translate Anthropic responses back into
OpenAI-compatible responses. The focus is the **Chat Completions** endpoint
(`POST /v1/chat/completions`) mapped to the Anthropic **Messages** endpoint
(`POST /v1/messages`).

---

## 1. Request: `CreateChatCompletionRequest` → `CreateMessageParams`

### 1.1 Top-level fields

| OpenAI field | Anthropic field | Notes |
|---|---|---|
| `model` | `model` | Translate model name (e.g. `"gpt-4o"` → `"claude-opus-4-6"`). |
| `messages` | `messages` + `system` | System/developer role messages are extracted into `system`; all others become `messages`. See §1.2. |
| `temperature` | `temperature` | Direct pass-through (`f64`). |
| `top_p` | `top_p` | Direct pass-through (`f64`). |
| `stream` | `stream` | Direct pass-through (`bool`). |
| `stop` (`StopConfiguration`) | `stop_sequences` (`Vec<String>`) | Unwrap the single-string variant into a one-element vec. |
| `max_completion_tokens` | `max_tokens` | **Required** in Anthropic; use `max_completion_tokens`, falling back to `max_tokens`. Must set a default if both are absent. |
| `max_tokens` | `max_tokens` | Fallback if `max_completion_tokens` is absent. |
| `tools` | `tools` | See §1.4. |
| `tool_choice` | `tool_choice` | See §1.5. |
| `parallel_tool_calls` | `tool_choice.disable_parallel_tool_use` | Inverted: `parallel_tool_calls: false` → `disable_parallel_tool_use: true`. Apply the flag to whichever `ToolChoice` variant is used. |
| `response_format` | `output_config.format` | See §1.6. |
| `reasoning_effort` | `thinking` | See §1.7. |
| `user` | `metadata.user_id` | OpenAI passes an opaque string; wrap it in `Metadata`. |
| `metadata` | `metadata.user_id` | OpenAI `metadata` is a free-form `HashMap<String, String>`; only `user_id` is expressible in Anthropic. |
| `service_tier` | `service_tier` | OpenAI is an enum (`auto`, `default`, `flex`, `scale`, `priority`); Anthropic uses a plain `String`. Convert to lowercase string. |
| `n` | *(no equivalent)* | Anthropic always returns exactly one completion. Reject or ignore values > 1. |
| `presence_penalty` | *(no equivalent)* | Drop silently. |
| `frequency_penalty` | *(no equivalent)* | Drop silently. |
| `logit_bias` | *(no equivalent)* | Drop silently. |
| `logprobs` | *(no equivalent)* | Drop silently. |
| `top_logprobs` | *(no equivalent)* | Drop silently. |
| `seed` | *(no equivalent)* | Drop silently. |
| `store` | *(no equivalent)* | Drop silently. |
| `prediction` | *(no equivalent)* | Drop silently. |
| `modalities` | *(no equivalent)* | Drop silently (audio output is not supported). |
| `audio` | *(no equivalent)* | Drop silently. |
| `stream_options` | *(no equivalent)* | Usage is always available in Anthropic; the option is irrelevant. |
| `function_call` / `functions` | `tool_choice` / `tools` | Deprecated OpenAI fields. Map to `tools` / `tool_choice` the same way as the non-deprecated variants. |

### 1.2 Message conversion: `ChatCompletionRequestMessage` → `InputMessage` + `SystemPrompt`

Anthropic only has two message roles (`user`, `assistant`) and a separate
`system` field. The full mapping is:

| OpenAI role / type | Anthropic target | Notes |
|---|---|---|
| `System(SystemMessageFields)` | `system` (`SystemPrompt`) | Extract before building the `messages` array. If more than one system message exists, concatenate their content (newline-separated). |
| `Developer(DeveloperMessageFields)` | `system` (`SystemPrompt`) | Treat identically to `System`. |
| `User(UserMessageFields)` | `InputMessage { role: User, content }` | See §1.3 for content-part mapping. |
| `Assistant(AssistantMessageFields)` | `InputMessage { role: Assistant, content }` | See §1.3. Tool calls in the assistant turn become `InputContentBlock::ToolUse` blocks. |
| `Tool(ToolMessageFields)` | `InputMessage { role: User, content: Blocks([InputContentBlock::ToolResult { … }]) }` | See §1.3. |
| `Function(FunctionMessageFields)` | Same as `Tool` above | Deprecated; treat identically. |

**Ordering constraint**: Anthropic requires messages to alternate between `user`
and `assistant` roles. When converting, consecutive tool-result messages
(which become `user`-role) must be merged into a single `InputMessage` whose
`content` is a block array.

### 1.3 Content-part mapping

#### User content: `UserContentPart` → `InputContentBlock`

| OpenAI variant | Anthropic variant | Notes |
|---|---|---|
| `Text { text }` | `InputContentBlock::Text { text, cache_control: None, citations: None }` | Direct. |
| `Image { image_url: ImageUrl { url, detail } }` | `InputContentBlock::Image { source: ImageSource::Url { url }, cache_control: None }` | `detail` has no Anthropic equivalent; drop it. If `url` is a `data:` URI, decode it and use `ImageSource::Base64 { data, media_type }` instead. |
| `Audio { input_audio }` | *(no equivalent)* | Not supported by Anthropic. Return an error. |
| `File { file: FileContentRef { file_data, … } }` | `InputContentBlock::Document { source: PdfSource::Base64 { data: file_data, media_type }, … }` | Map base64 file data to a `Document` block. |

#### Assistant content: `AssistantContentPart` → `InputContentBlock`

When converting a prior assistant turn back into the request (for multi-turn):

| OpenAI variant | Anthropic variant | Notes |
|---|---|---|
| `Text { text }` | `InputContentBlock::Text { text, … }` | Direct. |
| `Refusal { refusal }` | `InputContentBlock::Text { text: refusal, … }` | Anthropic has no explicit refusal block in input; include the text. |

#### Tool calls in an assistant message: `ToolCall` → `InputContentBlock::ToolUse`

| OpenAI field | Anthropic field | Notes |
|---|---|---|
| `id` | `id` | Direct. |
| `function.name` | `name` | Direct. |
| `function.arguments` (JSON-encoded `String`) | `input` (`Value`) | Parse the JSON string into a `serde_json::Value`. |
| `kind` (always `"function"`) | *(type discriminant)* | No field needed; `ToolUse` variant carries the type. |

#### Tool result message: `ToolMessageFields` → `InputContentBlock::ToolResult`

| OpenAI field | Anthropic field | Notes |
|---|---|---|
| `tool_call_id` | `tool_use_id` | Direct. |
| `content` (`UserMessageContent`) | `content` (`Option<Value>`) | Convert content to a JSON value; plain string → `Value::String`. |

### 1.4 Tool definition: `ChatCompletionTool` → Anthropic `Tool`

| OpenAI field | Anthropic field | Notes |
|---|---|---|
| `function.name` | `name` | Direct. |
| `function.description` | `description` | Direct (`Option<String>`). |
| `function.parameters` (`Value`) | `input_schema` (`InputSchema { type: "object", properties, required }`) | Extract `properties` and `required` from the JSON Schema object. |
| `function.strict` | `strict` | Direct (`Option<bool>`). |
| `kind` (always `"function"`) | `type` | Set to `None` or omit; user-defined tools do not require a `type` field. |

### 1.5 Tool choice: `ToolChoiceOption` → `ToolChoice`

| OpenAI value | Anthropic value |
|---|---|
| `Mode(None)` | `ToolChoice::None` |
| `Mode(Auto)` | `ToolChoice::Auto { disable_parallel_tool_use: None }` |
| `Mode(Required)` | `ToolChoice::Any { disable_parallel_tool_use: None }` |
| `Named(NamedToolChoice { function: { name } })` | `ToolChoice::Tool { name, disable_parallel_tool_use: None }` |

When `parallel_tool_calls: false` is set, add `disable_parallel_tool_use: true`
to whichever variant is produced above.

### 1.6 Response format: `ResponseFormat` → `OutputConfig`

| OpenAI variant | Anthropic field | Notes |
|---|---|---|
| `Text` | `output_config: None` | No structured output requested. |
| `JsonObject` | *(no direct equivalent)* | Instruct the model via a system prompt addition (e.g. "Respond with valid JSON."). |
| `JsonSchema { json_schema: JsonSchemaConfig { name, schema, … } }` | `output_config: Some(OutputConfig { format: Some(JsonOutputFormat { type: "json_schema", schema }) })` | Pass `json_schema.schema` through. `name` and `description` from `JsonSchemaConfig` have no Anthropic equivalent. |

### 1.7 Reasoning effort: `reasoning_effort` → `ThinkingConfig`

| OpenAI value | Anthropic value |
|---|---|
| `"low"` | `ThinkingConfig::Enabled { budget_tokens: <small>, display: None }` |
| `"medium"` | `ThinkingConfig::Enabled { budget_tokens: <medium>, display: None }` |
| `"high"` | `ThinkingConfig::Enabled { budget_tokens: <large>, display: None }` |
| absent / `null` | `ThinkingConfig::Disabled` or omit the field |

Specific `budget_tokens` values are a policy decision; the mapping table above
shows the intent. Anthropic also supports `ThinkingConfig::Adaptive` (no direct
OpenAI equivalent).

---

## 2. Response: `Message` → `CreateChatCompletionResponse`

### 2.1 Top-level fields

| Anthropic field | OpenAI field | Notes |
|---|---|---|
| `id` | `id` | Direct. |
| `type` (always `"message"`) | `object` | Set to `"chat.completion"`. |
| `role` (always `"assistant"`) | `choices[0].message.role` | Direct. |
| `content` (`Vec<ContentBlock>`) | `choices[0].message.content` + `choices[0].message.tool_calls` | See §2.2. |
| `model` | `model` | Direct. |
| `stop_reason` | `choices[0].finish_reason` | See §2.3. |
| `usage` | `usage` | See §2.4. |
| `stop_sequence` | *(no field)* | No OpenAI field; can be discarded. |
| `stop_details` | *(no field)* | Refusal detail has no OpenAI equivalent. |
| `container` | *(no field)* | No OpenAI equivalent. |

Set `CreateChatCompletionResponse.created` to the current Unix timestamp (no
Anthropic equivalent).

### 2.2 Content block → response message

| Anthropic `ContentBlock` variant | OpenAI target | Notes |
|---|---|---|
| `Text { text, … }` | Concatenate into `ChatCompletionResponseMessage.content` | Join multiple text blocks with no separator. |
| `ToolUse { id, name, input, … }` | Append a `ToolCall` to `ChatCompletionResponseMessage.tool_calls` | Serialize `input` back to a JSON string for `ToolCallFunction.arguments`. |
| `Thinking { thinking, … }` | *(drop)* | No OpenAI equivalent. |
| `RedactedThinking { … }` | *(drop)* | No OpenAI equivalent. |
| `ServerToolUse { … }` | *(drop)* | Internal Anthropic server tool; no OpenAI equivalent. |
| `WebSearchToolResult { … }` | *(drop)* | No OpenAI equivalent in the response body. |
| `WebFetchToolResult { … }` | *(drop)* | No OpenAI equivalent. |
| `CodeExecutionToolResult { … }` | *(drop)* | No OpenAI equivalent. |
| `ContainerUpload { … }` | *(drop)* | No OpenAI equivalent. |

#### `ToolUse` → `ToolCall`

| Anthropic field | OpenAI field | Notes |
|---|---|---|
| `id` | `ToolCall.id` | Direct. |
| `name` | `ToolCall.function.name` | Direct. |
| `input` (`Value`) | `ToolCall.function.arguments` (`String`) | Serialize to a JSON string. |
| *(variant tag)* | `ToolCall.kind` | Always `"function"`. |

### 2.3 Stop reason: `StopReason` → `FinishReason`

| Anthropic `StopReason` | OpenAI `FinishReason` |
|---|---|
| `EndTurn` | `Stop` |
| `MaxTokens` | `Length` |
| `StopSequence` | `Stop` |
| `ToolUse` | `ToolCalls` |
| `PauseTurn` | `Stop` |
| `Refusal` | `ContentFilter` |

### 2.4 Usage: `Usage` → `CompletionUsage`

| Anthropic field | OpenAI field | Notes |
|---|---|---|
| `input_tokens` | `prompt_tokens` | Direct (cast `i64` → `u32`). |
| `output_tokens` | `completion_tokens` | Direct (cast `i64` → `u32`). |
| `input_tokens + output_tokens` | `total_tokens` | Computed sum. |
| `cache_read_input_tokens` | `prompt_tokens_details.cached_tokens` | Direct (cast `i64` → `u32`). |
| `cache_creation_input_tokens` | *(no equivalent)* | No OpenAI field. |
| `server_tool_use` | *(no equivalent)* | No OpenAI field. |

---

## 3. Streaming

Anthropic streams a sequence of server-sent events (`MessageStreamEvent`).
OpenAI streams a sequence of `CreateChatCompletionStreamResponse` chunks.

### 3.1 Event-to-chunk mapping

| Anthropic event | OpenAI chunk delta | Notes |
|---|---|---|
| `MessageStart { message }` | First chunk: `delta.role = "assistant"`, `delta.content = None` | Emit one chunk to establish the role. |
| `ContentBlockStart { index, content_block: Text { … } }` | Chunk: `delta.content = Some("")` | Signal the start of a text block. |
| `ContentBlockDelta { index, delta: Text { text } }` | Chunk: `delta.content = Some(text)` | Stream text incrementally. |
| `ContentBlockStart { index, content_block: ToolUse { id, name, … } }` | Chunk: `delta.tool_calls = [ToolCallChunk { index, id: Some(id), kind: Some("function"), function: Some({ name: Some(name), arguments: Some("") }) }]` | Start a tool call. |
| `ContentBlockDelta { index, delta: InputJson { partial_json } }` | Chunk: `delta.tool_calls = [ToolCallChunk { index, id: None, kind: None, function: Some({ name: None, arguments: Some(partial_json) }) }]` | Stream tool input JSON. |
| `ContentBlockStop { index }` | *(no chunk)* | No OpenAI equivalent; skip. |
| `ContentBlockStart { … Thinking … }` | *(skip)* | No OpenAI equivalent. |
| `ContentBlockDelta { … Thinking … }` | *(skip)* | No OpenAI equivalent. |
| `MessageDelta { delta: MessageDelta { stop_reason, … }, usage }` | Final content chunk with `finish_reason` set, followed by optional usage chunk | Map `stop_reason` using §2.3. If `stream_options.include_usage` was requested, emit a trailing chunk with `usage` set (see §2.4) and empty `choices`. |
| `MessageStop` | `data: [DONE]` SSE sentinel | Terminate the stream. |

---

## 4. Error: `anthropic::ErrorResponse` → `openai::ErrorResponse`

### 4.1 Outer wrapper

Both APIs use `{ "error": { … } }`. The wrapper structure is the same; only
the inner detail differs.

### 4.2 Error type mapping

| Anthropic `ErrorDetail` variant | OpenAI `ErrorDetail.kind` | Suggested HTTP status |
|---|---|---|
| `InvalidRequest` | `"invalid_request_error"` | 400 |
| `Authentication` | `"invalid_api_key"` | 401 |
| `Billing` | `"billing_error"` | 402 |
| `Permission` | `"insufficient_quota"` | 403 |
| `NotFound` | `"model_not_found"` | 404 |
| `RateLimit` | `"rate_limit_error"` | 429 |
| `GatewayTimeout` | `"timeout"` | 504 |
| `Api` | `"api_error"` | 500 |
| `Overloaded` | `"server_error"` | 529 |

The `message` string is passed through unchanged. OpenAI `code` and `param`
fields have no Anthropic equivalents; set them to `None`.

---

## 5. Models: `anthropic::ListModelsResponse` → `openai::ListModelsResponse`

### 5.1 List response wrapper

| Anthropic field | OpenAI field | Notes |
|---|---|---|
| `data` (`Vec<ModelInfo>`) | `data` (`Vec<Model>`) | Convert each element (see §5.2). |
| `has_more`, `first_id`, `last_id` | *(no equivalent)* | OpenAI `ListModelsResponse` has no pagination fields. |
| *(absent)* | `object` | Hard-code to `"list"`. |

### 5.2 Individual model: `anthropic::ModelInfo` → `openai::Model`

| Anthropic field | OpenAI field | Notes |
|---|---|---|
| `id` | `id` | Direct. |
| `created_at` (ISO 8601 string) | `created` (Unix timestamp `i64`) | Parse the ISO string and convert to Unix seconds. |
| `type` (always `"model"`) | `object` | Direct (`"model"`). |
| *(absent)* | `owned_by` | Hard-code to `"anthropic"`. |
| `display_name`, `capabilities`, etc. | *(no equivalent)* | Drop; not present in the OpenAI model object. |

---

## 6. Embeddings

**OpenAI endpoint**: `POST /v1/embeddings`
**Anthropic equivalent**: None.

Anthropic does not offer a text-embeddings API. The proxy **must** return `501 Not Implemented` with an OpenAI-shaped error body:

```json
{ "error": { "type": "invalid_request_error", "message": "Embeddings are not supported by the Anthropic backend.", "code": null, "param": null } }
```

If the routing config selects the OpenAI passthrough backend, the request is forwarded unchanged to `POST {openai_base_url}/v1/embeddings`.

---

## 7. Images

**OpenAI endpoints**:
- `POST /v1/images/generations`
- `POST /v1/images/edits`
- `POST /v1/images/variations`

**Anthropic equivalent**: None. Anthropic models can *understand* images (vision) but cannot *generate* or *edit* them.

All image generation/edit/variation endpoints **must** return `501 Not Implemented` when the Anthropic backend is selected:

```json
{ "error": { "type": "invalid_request_error", "message": "Image generation is not supported by the Anthropic backend.", "code": null, "param": null } }
```

If the routing config selects the OpenAI passthrough backend, requests are forwarded unchanged.

---

## 8. Files

**OpenAI endpoints**: `POST /v1/files`, `GET /v1/files`, `GET /v1/files/{file_id}`, `DELETE /v1/files/{file_id}`, `GET /v1/files/{file_id}/content`

**Anthropic equivalent**: None. Anthropic has no persistent file-storage API.

### 8.1 Role of the Files API in the proxy

The Files API is a prerequisite for the Batches API (§11): OpenAI clients upload a JSONL file and reference its `file_id` in a batch create request. The proxy must implement a **virtual file store** (in-memory or on-disk) to accept file uploads and return them when creating a batch. The file store does not need to be backed by Anthropic.

### 8.2 Request / response fields

#### Upload: `POST /v1/files`

| OpenAI request field | Proxy action |
|---|---|
| `file` (multipart, JSONL or other binary) | Store bytes under a generated `file_id`. |
| `purpose` (`"batch"`, `"fine-tune"`, `"assistants"`, …) | Store alongside the file; return it verbatim in the response. |

Response (`File` object):

| OpenAI field | Value |
|---|---|
| `id` | Generated, e.g. `file-<uuid>`. |
| `object` | `"file"` |
| `bytes` | Size of the uploaded bytes. |
| `created_at` | Unix timestamp of upload time. |
| `filename` | Original filename from the multipart `Content-Disposition`. |
| `purpose` | Echoed from the request. |
| `status` | `"processed"` (files are synchronously available in the proxy store). |

#### List / retrieve / delete

| Operation | Proxy action |
|---|---|
| `GET /v1/files` | Return all stored `File` objects as `{ "object": "list", "data": [...] }`. |
| `GET /v1/files/{file_id}` | Return the stored `File` object or `404`. |
| `DELETE /v1/files/{file_id}` | Remove from store; return `{ "id": file_id, "object": "file", "deleted": true }`. |
| `GET /v1/files/{file_id}/content` | Return the raw bytes of the stored file. Used by the proxy itself when reading batch input. |

---

## 9. Moderations

**OpenAI endpoint**: `POST /v1/moderations`
**Anthropic equivalent**: None. Anthropic does not expose a dedicated content-classification endpoint.

### 9.1 Emulation via Claude

The proxy *may* emulate the endpoint by sending the input text to Claude with a short classification system prompt, but this incurs latency and token cost. The simpler approach is to **return `501 Not Implemented`**:

```json
{ "error": { "type": "invalid_request_error", "message": "Moderations are not supported by the Anthropic backend.", "code": null, "param": null } }
```

### 9.2 OpenAI response shape (for reference if emulating)

```json
{
  "id": "modr-...",
  "model": "omni-moderation-latest",
  "results": [{
    "flagged": false,
    "categories": { "hate": false, "harassment": false, "self-harm": false, ... },
    "category_scores": { "hate": 0.001, "harassment": 0.0004, ... }
  }]
}
```

If emulation is implemented, map Claude's classification output into the categories/scores above. Set all unsupported category scores to `0.0`.

---

## 10. Audio

**OpenAI endpoints**:
- `POST /v1/audio/transcriptions` — speech-to-text (Whisper)
- `POST /v1/audio/translations` — speech-to-text + translate to English
- `POST /v1/audio/speech` — text-to-speech

**Anthropic equivalent**: None. Anthropic models do not process audio input and do not synthesise speech.

All audio endpoints **must** return `501 Not Implemented` when the Anthropic backend is selected:

```json
{ "error": { "type": "invalid_request_error", "message": "Audio transcription/speech is not supported by the Anthropic backend.", "code": null, "param": null } }
```

---

## 11. Batches

**OpenAI endpoint**: `POST /v1/batches` (and related CRUD endpoints)
**Anthropic endpoint**: `POST /v1/messages/batches`

This is the only API in this section with a real Anthropic equivalent. The mapping is non-trivial because OpenAI uses file references while Anthropic uses inline requests.

### 11.1 Create batch: `CreateBatchRequest` → `CreateMessageBatchParams`

#### High-level flow

1. Read the JSONL file from the proxy's virtual file store using `input_file_id`.
2. Parse each JSONL line as an OpenAI batch request item (see §11.2).
3. Translate each item's `body` using the chat-completions mapping (§1).
4. POST the translated inline request array to Anthropic.
5. Store the mapping `{anthropic_batch_id → openai_batch_record}` for subsequent polling.

#### Field mapping

| OpenAI `CreateBatchRequest` field | Anthropic action | Notes |
|---|---|---|
| `input_file_id` | Read file bytes from proxy store | Parse as JSONL; each line becomes one `MessageBatchRequest`. |
| `endpoint` | Validate | Must be `"/v1/chat/completions"`; return 400 for other values. |
| `completion_window` | *(no equivalent)* | Anthropic does not expose a deadline parameter. Ignore. |
| `metadata` | *(no equivalent)* | Drop silently. |

#### JSONL input item: `BatchRequestItem`

| OpenAI field | Anthropic field | Notes |
|---|---|---|
| `custom_id` | `custom_id` | Direct. |
| `method` | *(validate)* | Must be `"POST"`; reject otherwise. |
| `url` | *(validate)* | Must be `"/v1/chat/completions"`. |
| `body` (`CreateChatCompletionRequest`) | `params` (`CreateMessageParams`) | Translate using §1. |

Anthropic `CreateMessageBatchParams`:
```json
{ "requests": [ { "custom_id": "req-1", "params": { /* translated MessageParams */ } }, … ] }
```

### 11.2 Batch object: `anthropic::MessageBatch` → `openai::Batch`

| Anthropic field | OpenAI field | Notes |
|---|---|---|
| `id` | `id` | Direct. |
| `type` (`"message_batch"`) | `object` | Set to `"batch"`. |
| `processing_status` | `status` | See §11.3. |
| `request_counts.processing` + `request_counts.succeded` + `request_counts.errored` + `request_counts.canceled` + `request_counts.expired` | `request_counts.total` | Sum all. |
| `request_counts.succeded` | `request_counts.completed` | Direct. |
| `request_counts.errored` | `request_counts.failed` | Direct. |
| `created_at` (ISO 8601) | `created_at` (Unix `i64`) | Parse and convert. |
| `expires_at` (ISO 8601) | `expires_at` (Unix `i64`) | Parse and convert. |
| `ended_at` (ISO 8601) | `completed_at` / `failed_at` / `expired_at` / `cancelled_at` | Set the appropriate field based on terminal `status` (see §11.3). |
| `cancel_initiated_at` (ISO 8601) | `cancelling_at` (Unix `i64`) | Parse and convert. |
| `results_url` | *(stored internally)* | Used to fetch results when building the output file (see §11.5). |
| *(absent)* | `input_file_id` | Store the original `input_file_id` from the create request and echo it back. |
| *(absent)* | `endpoint` | Store from the create request (`"/v1/chat/completions"`). |
| *(absent)* | `completion_window` | Store from the create request and echo it back. |
| *(absent)* | `output_file_id` | Set once results are fetched and written to the proxy file store (§11.5). |
| *(absent)* | `error_file_id` | Set once error results are written to the proxy file store (§11.5). |

### 11.3 Status mapping: `processing_status` → `status`

Anthropic has three `processing_status` values; OpenAI has eight. Use the stored state and `request_counts` to disambiguate:

| Anthropic `processing_status` | OpenAI `status` | Condition |
|---|---|---|
| `in_progress` | `in_progress` | — |
| `canceling` | `cancelling` | — |
| `ended` | `completed` | `request_counts.errored == 0` and `request_counts.expired == 0` and `request_counts.canceled == 0` |
| `ended` | `failed` | All requests errored (`request_counts.errored == total`) |
| `ended` | `expired` | `request_counts.expired > 0` |
| `ended` | `cancelled` | `request_counts.canceled > 0` and no successes |

When `ended` is ambiguous (mixed successes and errors), prefer `completed` and populate both `output_file_id` and `error_file_id`.

### 11.4 Retrieve / list / cancel

| OpenAI operation | Anthropic operation |
|---|---|
| `GET /v1/batches/{batch_id}` | `GET /v1/messages/batches/{batch_id}` → translate response (§11.2) |
| `GET /v1/batches` | `GET /v1/messages/batches` → translate each item; wrap in `{ "object": "list", "data": [...], "has_more": has_more, "first_id": ..., "last_id": ... }` |
| `POST /v1/batches/{batch_id}/cancel` | `POST /v1/messages/batches/{batch_id}/cancel` → translate response (§11.2) |

### 11.5 Output file construction

OpenAI clients retrieve results via the Files API (`GET /v1/files/{output_file_id}/content`). The proxy must build this file lazily when the batch status is `ended`:

1. Fetch `GET {anthropic_base_url}/v1/messages/batches/{batch_id}/results` (streamed JSONL).
2. For each result line (`{ custom_id, result: { type, message } }`):
   - `type == "succeeded"`: translate `message` using §2, wrap as `{ "id": "...", "custom_id": custom_id, "response": { "status_code": 200, "request_id": message.id, "body": <translated_response> }, "error": null }`.
   - `type == "errored"`: wrap as `{ "id": "...", "custom_id": custom_id, "response": null, "error": { "code": error.type, "message": error.message } }`.
   - `type == "expired"` or `"canceled"`: write to the error file with an appropriate message.
3. Write success lines to `output_file_id` and error/expired/canceled lines to `error_file_id` in the proxy file store.

---

## 12. Fine-tuning

**OpenAI endpoints**: `POST /v1/fine_tuning/jobs`, `GET /v1/fine_tuning/jobs`, `GET /v1/fine_tuning/jobs/{job_id}`, `POST /v1/fine_tuning/jobs/{job_id}/cancel`, `GET /v1/fine_tuning/jobs/{job_id}/events`, `GET /v1/fine_tuning/jobs/{job_id}/checkpoints`

**Anthropic equivalent**: None publicly available. Anthropic offers fine-tuning only through an enterprise partnership programme, not via a self-serve API.

All fine-tuning endpoints **must** return `501 Not Implemented` when the Anthropic backend is selected:

```json
{ "error": { "type": "invalid_request_error", "message": "Fine-tuning is not supported by the Anthropic backend.", "code": null, "param": null } }
```
