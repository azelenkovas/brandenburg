#![allow(dead_code)]
//! OpenAI-compatible API types for the AI gateway proxy.
//!
//! These types model the request/response contracts of the OpenAI Chat
//! Completions API (openapi.with-code-samples.yml, version 2.3.0) and can be
//! used to deserialise incoming client requests and serialise outgoing
//! responses without coupling to any specific backend SDK.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

// ---------------------------------------------------------------------------
// Error
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ErrorDetail {
    pub code: Option<String>,
    pub message: String,
    pub param: Option<String>,
    #[serde(rename = "type")]
    pub kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Model {
    /// The model identifier.
    pub id: String,
    /// Unix timestamp (seconds) when the model was created.
    pub created: i64,
    /// Always `"model"`.
    pub object: String,
    pub owned_by: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ListModelsResponse {
    pub object: String, // always "list"
    pub data: Vec<Model>,
}

// ---------------------------------------------------------------------------
// Service tier
// ---------------------------------------------------------------------------

/// Processing tier for a request. `null` in the spec is represented as
/// `Option<ServiceTier>` at the call site.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ServiceTier {
    Auto,
    Default,
    Flex,
    Scale,
    Priority,
}

// ---------------------------------------------------------------------------
// Stop configuration
// ---------------------------------------------------------------------------

/// One or more stop sequences.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum StopConfiguration {
    Single(String),
    Multiple(Vec<String>),
}

// ---------------------------------------------------------------------------
// Response format
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct JsonSchemaConfig {
    /// Must be a-z / A-Z / 0-9 / underscores / dashes, max 64 chars.
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Arbitrary JSON Schema object.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schema: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

/// Discriminated by the `type` field.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { json_schema: JsonSchemaConfig },
}

// ---------------------------------------------------------------------------
// Streaming options
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionStreamOptions {
    /// Emit a final chunk with token usage statistics.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,
    /// Include obfuscation fields to normalise payload sizes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_obfuscation: Option<bool>,
}

// ---------------------------------------------------------------------------
// Content parts
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ImageDetail {
    Auto,
    Low,
    High,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImageUrl {
    /// URL or base-64 encoded image data.
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<ImageDetail>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum InputAudioFormat {
    Wav,
    Mp3,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InputAudio {
    /// Base64-encoded audio data.
    pub data: String,
    pub format: InputAudioFormat,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FileContentRef {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
    /// Base64-encoded file data.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_data: Option<String>,
    /// ID of an uploaded file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_id: Option<String>,
}

/// Content parts valid in user messages (text, image, audio, file).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum UserContentPart {
    Text {
        text: String,
    },
    #[serde(rename = "image_url")]
    Image {
        image_url: ImageUrl,
    },
    #[serde(rename = "input_audio")]
    Audio {
        input_audio: InputAudio,
    },
    File {
        file: FileContentRef,
    },
}

/// Content parts valid in assistant messages (text or refusal).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AssistantContentPart {
    Text { text: String },
    Refusal { refusal: String },
}

/// Generic content that can be either a bare string or an array of typed parts.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum StringOrParts<T> {
    Text(String),
    Parts(Vec<T>),
}

pub type UserMessageContent = StringOrParts<UserContentPart>;
pub type SystemMessageContent = StringOrParts<serde_json::Value>; // only text parts allowed
pub type AssistantMessageContent = StringOrParts<AssistantContentPart>;

// ---------------------------------------------------------------------------
// Tool calls
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    /// JSON-encoded arguments string.
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCallFunction {
    pub name: String,
    /// JSON-encoded arguments string.
    pub arguments: String,
}

/// A fully-resolved tool call (non-streaming).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    /// Always `"function"`.
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

/// Partial tool call delta produced during streaming.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCallChunk {
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<ToolCallChunkFunction>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCallChunkFunction {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

// ---------------------------------------------------------------------------
// Request messages
// ---------------------------------------------------------------------------

/// Audio reference used inside assistant messages for multi-turn audio.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AssistantAudioRef {
    pub id: String,
}

/// Fields for a `developer`-role message (inner struct – role is the enum tag).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeveloperMessageFields {
    pub content: StringOrParts<serde_json::Value>, // only text parts in practice
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Fields for a `system`-role message.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SystemMessageFields {
    pub content: UserMessageContent,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Fields for a `user`-role message.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserMessageFields {
    pub content: UserMessageContent,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Fields for an `assistant`-role message.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AssistantMessageFields {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<AssistantMessageContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<AssistantAudioRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Deprecated – use `tool_calls`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<FunctionCall>,
}

/// Fields for a `tool`-role message.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolMessageFields {
    pub content: UserMessageContent,
    pub tool_call_id: String,
}

/// Fields for a (deprecated) `function`-role message.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionMessageFields {
    pub content: Option<String>,
    pub name: String,
}

/// All possible request messages, discriminated by `role`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum ChatCompletionRequestMessage {
    Developer(DeveloperMessageFields),
    System(SystemMessageFields),
    User(UserMessageFields),
    Assistant(AssistantMessageFields),
    Tool(ToolMessageFields),
    Function(FunctionMessageFields),
}

// ---------------------------------------------------------------------------
// Response message
// ---------------------------------------------------------------------------

/// URL annotation attached to an assistant message when web search is used.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UrlCitation {
    pub start_index: u32,
    pub end_index: u32,
    pub url: String,
    pub title: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessageAnnotation {
    #[serde(rename = "type")]
    pub kind: String, // always "url_citation"
    pub url_citation: UrlCitation,
}

/// Audio data attached to an assistant response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponseAudio {
    pub id: String,
    pub expires_at: i64,
    /// Base64-encoded audio bytes.
    pub data: String,
    pub transcript: String,
}

/// The message returned in a non-streaming chat completion choice.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionResponseMessage {
    /// Always `"assistant"`.
    pub role: String,
    pub content: Option<String>,
    pub refusal: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Vec<MessageAnnotation>>,
    /// Deprecated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<FunctionCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<ResponseAudio>,
}

// ---------------------------------------------------------------------------
// Streaming delta
// ---------------------------------------------------------------------------

/// The delta produced in each streamed chunk.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionStreamResponseDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallChunk>>,
    /// Deprecated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<FunctionCall>,
}

// ---------------------------------------------------------------------------
// Token log-probabilities
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TopLogprob {
    pub token: String,
    pub logprob: f64,
    pub bytes: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionTokenLogprob {
    pub token: String,
    pub logprob: f64,
    pub bytes: Option<Vec<u8>>,
    pub top_logprobs: Vec<TopLogprob>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChoiceLogprobs {
    pub content: Option<Vec<ChatCompletionTokenLogprob>>,
    pub refusal: Option<Vec<ChatCompletionTokenLogprob>>,
}

// ---------------------------------------------------------------------------
// Finish reason
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    FunctionCall,
}

// ---------------------------------------------------------------------------
// Usage
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct CompletionTokensDetails {
    #[serde(default)]
    pub reasoning_tokens: u32,
    #[serde(default)]
    pub audio_tokens: u32,
    #[serde(default)]
    pub accepted_prediction_tokens: u32,
    #[serde(default)]
    pub rejected_prediction_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct PromptTokensDetails {
    #[serde(default)]
    pub audio_tokens: u32,
    #[serde(default)]
    pub cached_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CompletionUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

// ---------------------------------------------------------------------------
// Tool definitions (for the request)
// ---------------------------------------------------------------------------

/// JSON Schema object for function parameters.
pub type FunctionParameters = Value;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionObject {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<FunctionParameters>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionTool {
    /// Always `"function"`.
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionObject,
}

// ---------------------------------------------------------------------------
// Tool choice
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoiceMode {
    None,
    Auto,
    Required,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NamedToolChoiceFunction {
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NamedToolChoice {
    /// Always `"function"`.
    #[serde(rename = "type")]
    pub kind: String,
    pub function: NamedToolChoiceFunction,
}

/// Controls which tool (if any) the model calls.
///
/// - `"none"` / `"auto"` / `"required"` → `Mode` variant
/// - `{"type": "function", "function": {"name": "..."}}` → `Named` variant
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum ToolChoiceOption {
    Mode(ToolChoiceMode),
    Named(NamedToolChoice),
}

// ---------------------------------------------------------------------------
// Prediction (predicted outputs)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PredictionContent {
    /// Always `"content"`.
    #[serde(rename = "type")]
    pub kind: String,
    /// The predicted text content.
    pub content: StringOrParts<serde_json::Value>,
}

// ---------------------------------------------------------------------------
// Audio output configuration
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum AudioOutputFormat {
    Wav,
    Aac,
    Mp3,
    Flac,
    Opus,
    Pcm16,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioOutputConfig {
    pub voice: String,
    pub format: AudioOutputFormat,
}

// ---------------------------------------------------------------------------
// CreateChatCompletionRequest
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateChatCompletionRequest {
    /// The model to use (e.g. `"gpt-4o"`, `"o3"`).
    pub model: String,

    /// Conversation history. At least one message is required.
    pub messages: Vec<ChatCompletionRequestMessage>,

    // --- Sampling / generation ---
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,

    /// How many choices to generate per input message.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<ChatCompletionStreamOptions>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<StopConfiguration>,

    /// Upper bound on generated tokens (preferred over `max_tokens`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u32>,

    /// Deprecated – prefer `max_completion_tokens`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,

    /// Token bias adjustments keyed by token ID string.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_bias: Option<HashMap<String, i32>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u8>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,

    // --- Tools ---
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ChatCompletionTool>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoiceOption>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,

    // --- Multimodal ---
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Vec<String>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioOutputConfig>,

    // --- Reasoning ---
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,

    // --- Storage / distillation ---
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<HashMap<String, String>>,

    // --- Predicted outputs ---
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prediction: Option<PredictionContent>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<ServiceTier>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,

    // --- Deprecated function calling ---
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<Value>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub functions: Option<Vec<FunctionObject>>,
}

// ---------------------------------------------------------------------------
// CreateChatCompletionResponse  (non-streaming)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionChoice {
    pub index: u32,
    pub finish_reason: FinishReason,
    pub message: ChatCompletionResponseMessage,
    pub logprobs: Option<ChoiceLogprobs>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateChatCompletionResponse {
    pub id: String,
    /// Always `"chat.completion"`.
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<CompletionUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<ServiceTier>,
    /// Deprecated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
}

// ---------------------------------------------------------------------------
// CreateChatCompletionStreamResponse  (one SSE chunk)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionStreamChoice {
    pub index: u32,
    pub delta: ChatCompletionStreamResponseDelta,
    pub finish_reason: Option<FinishReason>,
    pub logprobs: Option<ChoiceLogprobs>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateChatCompletionStreamResponse {
    pub id: String,
    /// Always `"chat.completion.chunk"`.
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatCompletionStreamChoice>,
    /// Only present when `stream_options.include_usage` is true, and only
    /// populated on the final chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<CompletionUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<ServiceTier>,
    /// Deprecated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
}

// ---------------------------------------------------------------------------
// Legacy Completions API  (/completions)
// ---------------------------------------------------------------------------

/// The prompt(s) to generate completions for.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum CompletionPrompt {
    String(String),
    StringArray(Vec<String>),
    TokenArray(Vec<u32>),
    TokenArrayArray(Vec<Vec<u32>>),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CompletionChoiceLogprobs {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_offset: Option<Vec<i32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_logprobs: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<Vec<HashMap<String, f64>>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CompletionChoice {
    pub finish_reason: String, // "stop" | "length" | "content_filter"
    pub index: u32,
    pub logprobs: Option<CompletionChoiceLogprobs>,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateCompletionRequest {
    pub model: String,
    pub prompt: Option<CompletionPrompt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_of: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub echo: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_bias: Option<HashMap<String, i32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<StopConfiguration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<ChatCompletionStreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suffix: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateCompletionResponse {
    pub id: String,
    /// Always `"text_completion"`.
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<CompletionUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
}

// ---------------------------------------------------------------------------
// Embeddings API  (/embeddings)
// ---------------------------------------------------------------------------

/// Input to the embeddings endpoint (string, token array, or batches thereof).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum EmbeddingInput {
    String(String),
    StringArray(Vec<String>),
    TokenArray(Vec<u32>),
    TokenArrayArray(Vec<Vec<u32>>),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingEncodingFormat {
    Float,
    Base64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateEmbeddingRequest {
    pub input: EmbeddingInput,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<EmbeddingEncodingFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

/// A single embedding vector.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Embedding {
    pub index: u32,
    /// The embedding vector; length depends on the model.
    pub embedding: Vec<f32>,
    /// Always `"embedding"`.
    pub object: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmbeddingUsage {
    pub prompt_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateEmbeddingResponse {
    /// Always `"list"`.
    pub object: String,
    pub model: String,
    pub data: Vec<Embedding>,
    pub usage: EmbeddingUsage,
}

// ---------------------------------------------------------------------------
// Images API  (/images/generations, /images/edits, /images/variations)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ImageQuality {
    Standard,
    Hd,
    Low,
    Medium,
    High,
    Auto,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ImageResponseFormat {
    Url,
    B64Json,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ImageOutputFormat {
    Png,
    Jpeg,
    Webp,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ImageBackground {
    Transparent,
    Opaque,
    Auto,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ImageModeration {
    Low,
    Auto,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ImageStyle {
    Vivid,
    Natural,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateImageRequest {
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<ImageQuality>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ImageResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_format: Option<ImageOutputFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_compression: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moderation: Option<ImageModeration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<ImageBackground>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub style: Option<ImageStyle>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateImageEditRequest {
    pub prompt: String,
    /// Binary image data; represented as `Value` to handle single file or array.
    pub image: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ImageResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_format: Option<ImageOutputFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_compression: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<ImageQuality>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<ImageBackground>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateImageVariationRequest {
    /// Binary image data (PNG, square, <4 MB for dall-e-2).
    pub image: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ImageResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

/// A single generated image (URL or base-64).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Image {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Only present for dall-e-3.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revised_prompt: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImageGenInputUsageDetails {
    pub text_tokens: u32,
    pub image_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImageGenOutputTokensDetails {
    pub image_tokens: u32,
    pub text_tokens: u32,
}

/// Token usage for gpt-image-1 generation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImageGenUsage {
    pub input_tokens: u32,
    pub total_tokens: u32,
    pub output_tokens: u32,
    pub input_tokens_details: ImageGenInputUsageDetails,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens_details: Option<ImageGenOutputTokensDetails>,
}

/// Response from `/images/generations` and `/images/edits`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImagesResponse {
    pub created: i64,
    pub data: Vec<Image>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<ImageGenUsage>,
}

// ---------------------------------------------------------------------------
// Files API  (/files)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FilePurpose {
    Assistants,
    AssistantsOutput,
    Batch,
    BatchOutput,
    #[serde(rename = "fine-tune")]
    FineTune,
    #[serde(rename = "fine-tune-results")]
    FineTuneResults,
    Vision,
    UserData,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FileStatus {
    Uploaded,
    Processed,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OpenAIFile {
    pub id: String,
    pub bytes: i64,
    pub created_at: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<i64>,
    pub filename: String,
    /// Always `"file"`.
    pub object: String,
    pub purpose: FilePurpose,
    pub status: FileStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_details: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ListFilesResponse {
    pub object: String,
    pub data: Vec<OpenAIFile>,
    pub first_id: String,
    pub last_id: String,
    pub has_more: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeleteFileResponse {
    pub id: String,
    pub object: String,
    pub deleted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FileExpirationAfter {
    /// Always `"created_at"`.
    pub anchor: String,
    /// Seconds after the anchor (3600–2 592 000).
    pub seconds: u32,
}

// ---------------------------------------------------------------------------
// Uploads API  (/uploads)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum UploadStatus {
    Pending,
    Completed,
    Cancelled,
    Expired,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateUploadRequest {
    pub filename: String,
    pub purpose: String,
    pub bytes: i64,
    pub mime_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_after: Option<FileExpirationAfter>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Upload {
    pub id: String,
    pub created_at: i64,
    pub filename: String,
    pub bytes: i64,
    pub purpose: String,
    pub status: UploadStatus,
    pub expires_at: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>, // always "upload"
    /// The finalised file object; only present after `status = completed`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<OpenAIFile>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UploadPart {
    pub id: String,
    pub created_at: i64,
    pub upload_id: String,
    /// Always `"upload.part"`.
    pub object: String,
}

// ---------------------------------------------------------------------------
// Moderations API  (/moderations)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModerationImageUrlRef {
    pub url: String,
}

/// A single item in a multi-modal moderation input.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ModerationInputItem {
    #[serde(rename = "image_url")]
    ImageUrl {
        image_url: ModerationImageUrlRef,
    },
    Text {
        text: String,
    },
}

/// The `input` field of a moderation request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum ModerationInput {
    Single(String),
    StringArray(Vec<String>),
    MultiModal(Vec<ModerationInputItem>),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateModerationRequest {
    pub input: ModerationInput,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModerationCategories {
    pub hate: bool,
    #[serde(rename = "hate/threatening")]
    pub hate_threatening: bool,
    pub harassment: bool,
    #[serde(rename = "harassment/threatening")]
    pub harassment_threatening: bool,
    pub illicit: Option<bool>,
    #[serde(rename = "illicit/violent")]
    pub illicit_violent: Option<bool>,
    #[serde(rename = "self-harm")]
    pub self_harm: bool,
    #[serde(rename = "self-harm/intent")]
    pub self_harm_intent: bool,
    #[serde(rename = "self-harm/instructions")]
    pub self_harm_instructions: bool,
    pub sexual: bool,
    #[serde(rename = "sexual/minors")]
    pub sexual_minors: bool,
    pub violence: bool,
    #[serde(rename = "violence/graphic")]
    pub violence_graphic: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModerationCategoryScores {
    pub hate: f64,
    #[serde(rename = "hate/threatening")]
    pub hate_threatening: f64,
    pub harassment: f64,
    #[serde(rename = "harassment/threatening")]
    pub harassment_threatening: f64,
    pub illicit: f64,
    #[serde(rename = "illicit/violent")]
    pub illicit_violent: f64,
    #[serde(rename = "self-harm")]
    pub self_harm: f64,
    #[serde(rename = "self-harm/intent")]
    pub self_harm_intent: f64,
    #[serde(rename = "self-harm/instructions")]
    pub self_harm_instructions: f64,
    pub sexual: f64,
    #[serde(rename = "sexual/minors")]
    pub sexual_minors: f64,
    pub violence: f64,
    #[serde(rename = "violence/graphic")]
    pub violence_graphic: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModerationCategoryAppliedInputTypes {
    pub hate: Vec<String>,
    #[serde(rename = "hate/threatening")]
    pub hate_threatening: Vec<String>,
    pub harassment: Vec<String>,
    #[serde(rename = "harassment/threatening")]
    pub harassment_threatening: Vec<String>,
    pub illicit: Vec<String>,
    #[serde(rename = "illicit/violent")]
    pub illicit_violent: Vec<String>,
    #[serde(rename = "self-harm")]
    pub self_harm: Vec<String>,
    #[serde(rename = "self-harm/intent")]
    pub self_harm_intent: Vec<String>,
    #[serde(rename = "self-harm/instructions")]
    pub self_harm_instructions: Vec<String>,
    pub sexual: Vec<String>,
    #[serde(rename = "sexual/minors")]
    pub sexual_minors: Vec<String>,
    pub violence: Vec<String>,
    #[serde(rename = "violence/graphic")]
    pub violence_graphic: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModerationResult {
    pub flagged: bool,
    pub categories: ModerationCategories,
    pub category_scores: ModerationCategoryScores,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub category_applied_input_types: Option<ModerationCategoryAppliedInputTypes>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateModerationResponse {
    pub id: String,
    pub model: String,
    pub results: Vec<ModerationResult>,
}

// ---------------------------------------------------------------------------
// Audio API  (/audio/speech, /audio/transcriptions, /audio/translations)
// ---------------------------------------------------------------------------

/// Output format for `/audio/transcriptions`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum AudioResponseFormat {
    Json,
    Text,
    Srt,
    VerboseJson,
    Vtt,
    DiarizedJson,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum SpeechResponseFormat {
    Mp3,
    Opus,
    Aac,
    Flac,
    Wav,
    Pcm,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum SpeechStreamFormat {
    Sse,
    Audio,
}

/// A built-in voice name **or** a custom voice object `{ "id": "voice_..." }`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum VoiceIdsOrCustomVoice {
    BuiltIn(String),
    Custom { id: String },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateSpeechRequest {
    pub model: String,
    pub input: String,
    pub voice: VoiceIdsOrCustomVoice,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<SpeechResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_format: Option<SpeechStreamFormat>,
}

/// Server-side voice-activity-detection configuration for transcription chunking.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VadConfig {
    /// Always `"server_vad"`.
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefix_padding_ms: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub silence_duration_ms: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
}

/// Chunking strategy for transcription: the string `"auto"` or a VadConfig.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum TranscriptionChunkingStrategy {
    Auto(String),
    Vad(VadConfig),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateTranscriptionRequest {
    /// Audio file contents (binary/base64 encoded at the gateway boundary).
    pub file: String,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<AudioResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Extra fields to include, e.g. `["logprobs"]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include: Option<Vec<String>>,
    /// Granularities for timestamps: `["word"]`, `["segment"]`, or both.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp_granularities: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunking_strategy: Option<TranscriptionChunkingStrategy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub known_speaker_names: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub known_speaker_references: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TranscriptionTokenLogprob {
    pub token: String,
    pub logprob: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<Vec<f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TranscriptUsageInputTokenDetails {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_tokens: Option<u32>,
}

/// Usage for models billed per token.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TranscriptTextUsageTokens {
    /// Always `"tokens"`.
    #[serde(rename = "type")]
    pub kind: String,
    pub input_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_token_details: Option<TranscriptUsageInputTokenDetails>,
    pub output_tokens: u32,
    pub total_tokens: u32,
}

/// Usage for models billed per second of audio.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TranscriptTextUsageDuration {
    /// Always `"duration"`.
    #[serde(rename = "type")]
    pub kind: String,
    pub seconds: f64,
}

/// Discriminated union of the two transcription usage variants.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum TranscriptTextUsage {
    Tokens(TranscriptTextUsageTokens),
    Duration(TranscriptTextUsageDuration),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateTranscriptionResponseJson {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Vec<TranscriptionTokenLogprob>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<TranscriptTextUsage>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TranscriptionWord {
    pub word: String,
    pub start: f32,
    pub end: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TranscriptionSegment {
    pub id: u32,
    pub seek: u32,
    pub start: f32,
    pub end: f32,
    pub text: String,
    pub tokens: Vec<u32>,
    pub temperature: f32,
    pub avg_logprob: f32,
    pub compression_ratio: f32,
    pub no_speech_prob: f32,
}

/// A speaker-annotated segment from the diarized transcription model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TranscriptionDiarizedSegment {
    /// Always `"transcript.text.segment"`.
    #[serde(rename = "type")]
    pub kind: String,
    pub id: String,
    pub start: f32,
    pub end: f32,
    pub text: String,
    pub speaker: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateTranscriptionResponseVerboseJson {
    pub language: String,
    pub duration: f64,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub words: Option<Vec<TranscriptionWord>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segments: Option<Vec<TranscriptionSegment>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<TranscriptTextUsageDuration>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateTranscriptionResponseDiarizedJson {
    /// Always `"transcribe"`.
    pub task: String,
    pub duration: f64,
    pub text: String,
    pub segments: Vec<TranscriptionDiarizedSegment>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<TranscriptTextUsage>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateTranslationRequest {
    /// Audio file contents (binary at the gateway boundary).
    pub file: String,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateTranslationResponseJson {
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateTranslationResponseVerboseJson {
    pub language: String,
    pub duration: f64,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segments: Option<Vec<TranscriptionSegment>>,
}

// ---------------------------------------------------------------------------
// Batches API  (/batches)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum BatchStatus {
    Validating,
    Failed,
    InProgress,
    Finalizing,
    Completed,
    Expired,
    Cancelling,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BatchError {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BatchErrors {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Vec<BatchError>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BatchRequestCounts {
    pub total: u32,
    pub completed: u32,
    pub failed: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BatchUsageInputDetails {
    pub cached_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BatchUsageOutputDetails {
    pub reasoning_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BatchUsage {
    pub input_tokens: u32,
    pub input_tokens_details: BatchUsageInputDetails,
    pub output_tokens: u32,
    pub output_tokens_details: BatchUsageOutputDetails,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Batch {
    pub id: String,
    /// Always `"batch"`.
    pub object: String,
    pub endpoint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub errors: Option<BatchErrors>,
    pub input_file_id: String,
    pub completion_window: String,
    pub status: BatchStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_file_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_file_id: Option<String>,
    pub created_at: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub in_progress_at: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finalizing_at: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failed_at: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expired_at: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cancelling_at: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cancelled_at: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_counts: Option<BatchRequestCounts>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<BatchUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<HashMap<String, String>>,
}

/// Request body for `POST /v1/batches`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateBatchRequest {
    pub input_file_id: String,
    pub endpoint: String,
    pub completion_window: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<HashMap<String, String>>,
}

/// File expiration policy attached to batch output files.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BatchFileExpirationAfter {
    /// Always `"created_at"`.
    pub anchor: String,
    pub seconds: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ListBatchesResponse {
    /// Always `"list"`.
    pub object: String,
    pub data: Vec<Batch>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_id: Option<String>,
    pub has_more: bool,
}

// ---------------------------------------------------------------------------
// Fine-Tuning API  (/fine_tuning/jobs)
// ---------------------------------------------------------------------------

/// A hyperparameter field that can be the string `"auto"` or a numeric value.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum AutoOrValue {
    Auto(String),
    Integer(i64),
    Number(f64),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuneSupervisedHyperparameters {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<AutoOrValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub learning_rate_multiplier: Option<AutoOrValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_epochs: Option<AutoOrValue>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuneSupervisedMethod {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hyperparameters: Option<FineTuneSupervisedHyperparameters>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuneDPOHyperparameters {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beta: Option<AutoOrValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<AutoOrValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub learning_rate_multiplier: Option<AutoOrValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_epochs: Option<AutoOrValue>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuneDPOMethod {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hyperparameters: Option<FineTuneDPOHyperparameters>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuneReinforcementHyperparameters {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<AutoOrValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub learning_rate_multiplier: Option<AutoOrValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_epochs: Option<AutoOrValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute_multiplier: Option<AutoOrValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_interval: Option<AutoOrValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_samples: Option<AutoOrValue>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuneReinforcementMethod {
    /// One of the grader types (GraderStringCheck, GraderPython, etc.).
    pub grader: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hyperparameters: Option<FineTuneReinforcementHyperparameters>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FineTuneMethodType {
    Supervised,
    Dpo,
    Reinforcement,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuneMethod {
    #[serde(rename = "type")]
    pub kind: FineTuneMethodType,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supervised: Option<FineTuneSupervisedMethod>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dpo: Option<FineTuneDPOMethod>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reinforcement: Option<FineTuneReinforcementMethod>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WandbConfig {
    pub project: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entity: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuningIntegration {
    /// Always `"wandb"`.
    #[serde(rename = "type")]
    pub kind: String,
    pub wandb: WandbConfig,
}

/// Deprecated `hyperparameters` field on `CreateFineTuningJobRequest`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LegacyFineTuneHyperparameters {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<AutoOrValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub learning_rate_multiplier: Option<AutoOrValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_epochs: Option<AutoOrValue>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateFineTuningJobRequest {
    pub model: String,
    pub training_file: String,
    /// Deprecated – use `method` instead.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hyperparameters: Option<LegacyFineTuneHyperparameters>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suffix: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validation_file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integrations: Option<Vec<FineTuningIntegration>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub method: Option<FineTuneMethod>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<HashMap<String, String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuningJobError {
    pub code: String,
    pub message: String,
    pub param: Option<String>,
}

/// Hyperparameters returned in the `FineTuningJob` response object.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuningJobHyperparameters {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<AutoOrValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub learning_rate_multiplier: Option<AutoOrValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_epochs: Option<AutoOrValue>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FineTuningJobStatus {
    ValidatingFiles,
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuningJob {
    pub id: String,
    /// Always `"fine_tuning.job"`.
    pub object: String,
    pub created_at: i64,
    pub error: Option<FineTuningJobError>,
    pub fine_tuned_model: Option<String>,
    pub finished_at: Option<i64>,
    pub hyperparameters: FineTuningJobHyperparameters,
    pub model: String,
    pub organization_id: String,
    pub result_files: Vec<String>,
    pub status: FineTuningJobStatus,
    pub trained_tokens: Option<i64>,
    pub training_file: String,
    pub validation_file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integrations: Option<Vec<FineTuningIntegration>>,
    pub seed: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_finish: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub method: Option<FineTuneMethod>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<HashMap<String, String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuningJobCheckpointMetrics {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_loss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_mean_token_accuracy: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_loss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_mean_token_accuracy: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_valid_loss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_valid_mean_token_accuracy: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuningJobCheckpoint {
    pub id: String,
    /// Always `"fine_tuning.job.checkpoint"`.
    pub object: String,
    pub created_at: i64,
    pub fine_tuned_model_checkpoint: String,
    pub step_number: u32,
    pub metrics: FineTuningJobCheckpointMetrics,
    pub fine_tuning_job_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FineTuningJobEventLevel {
    Info,
    Warn,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FineTuningJobEventKind {
    Message,
    Metrics,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuningJobEvent {
    pub id: String,
    /// Always `"fine_tuning.job.event"`.
    pub object: String,
    pub created_at: i64,
    pub level: FineTuningJobEventLevel,
    pub message: String,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<FineTuningJobEventKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ListPaginatedFineTuningJobsResponse {
    /// Always `"list"`.
    pub object: String,
    pub data: Vec<FineTuningJob>,
    pub has_more: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ListFineTuningJobEventsResponse {
    /// Always `"list"`.
    pub object: String,
    pub data: Vec<FineTuningJobEvent>,
    pub has_more: bool,
}

// ---------------------------------------------------------------------------
// Stored Chat Completions  (GET /chat/completions + CRUD on stored completions)
// ---------------------------------------------------------------------------

/// Paginated list of stored chat completions.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionList {
    /// Always `"list"`.
    pub object: String,
    pub data: Vec<CreateChatCompletionResponse>,
    pub first_id: String,
    pub last_id: String,
    pub has_more: bool,
}

/// Returned by DELETE /chat/completions/{completion_id}.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionDeleted {
    /// Always `"chat.completion.deleted"`.
    pub object: String,
    pub id: String,
    pub deleted: bool,
}

/// Body for POST /chat/completions/{completion_id} (update metadata).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UpdateChatCompletionRequest {
    pub metadata: Option<HashMap<String, String>>,
}

// ---------------------------------------------------------------------------
// Responses API  (POST /responses etc.)
// ---------------------------------------------------------------------------

/// Returned by DELETE /responses/{response_id}.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeleteResponseResponse {
    pub id: String,
    /// Always `"response.deleted"`.
    pub object: String,
    pub deleted: bool,
}

/// Returned by POST /responses/input_tokens.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenCountsResource {
    /// Always `"response.input_tokens"`.
    pub object: String,
    pub input_tokens: u32,
}

// ---------------------------------------------------------------------------
// Fine-tuning checkpoint permissions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FineTuningCheckpointPermission {
    pub id: String,
    /// Always `"checkpoint.permission"`.
    pub object: String,
    pub created_at: i64,
    pub project_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ListFineTuningCheckpointPermissionResponse {
    /// Always `"list"`.
    pub object: String,
    pub data: Vec<FineTuningCheckpointPermission>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_id: Option<String>,
    pub has_more: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateFineTuningCheckpointPermissionRequest {
    pub project_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeleteFineTuningCheckpointPermissionResponse {
    pub id: String,
    /// Always `"checkpoint.permission"`.
    pub object: String,
    pub deleted: bool,
}

// ---------------------------------------------------------------------------
// Delete responses for Assistants, Threads, Messages, Vector Stores
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeleteAssistantResponse {
    pub id: String,
    /// Always `"assistant.deleted"`.
    pub object: String,
    pub deleted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeleteThreadResponse {
    pub id: String,
    /// Always `"thread.deleted"`.
    pub object: String,
    pub deleted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeleteMessageResponse {
    pub id: String,
    /// Always `"thread.message.deleted"`.
    pub object: String,
    pub deleted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeleteVectorStoreResponse {
    pub id: String,
    /// Always `"vector_store.deleted"`.
    pub object: String,
    pub deleted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeleteVectorStoreFileResponse {
    pub id: String,
    /// Always `"vector_store.file.deleted"`.
    pub object: String,
    pub deleted: bool,
}

// ---------------------------------------------------------------------------
// DeleteModelResponse  (DELETE /models/{model})
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeleteModelResponse {
    pub id: String,
    /// Always `"model"`.
    pub object: String,
    pub deleted: bool,
}

// ---------------------------------------------------------------------------
// CompleteUploadRequest  (POST /uploads/{upload_id}/complete)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CompleteUploadRequest {
    /// Ordered list of part IDs that make up the upload.
    pub part_ids: Vec<String>,
    /// Optional MD5 checksum to verify upload integrity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub md5: Option<String>,
}

// ---------------------------------------------------------------------------
// ListFineTuningJobCheckpointsResponse  (GET /fine_tuning/jobs/{id}/checkpoints)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ListFineTuningJobCheckpointsResponse {
    /// Always `"list"`.
    pub object: String,
    pub data: Vec<FineTuningJobCheckpoint>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_id: Option<String>,
    pub has_more: bool,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    // Helper: round-trip a value through JSON serialization and back.
    fn roundtrip<T: Serialize + for<'de> Deserialize<'de> + std::fmt::Debug + PartialEq>(
        value: &T,
    ) {
        let json = serde_json::to_string(value).expect("serialize");
        let back: T = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(value, &back);
    }

    // Helper: assert a value serializes to a specific JSON shape.
    fn assert_json<T: Serialize>(value: &T, expected: Value) {
        let actual: Value = serde_json::to_value(value).expect("to_value");
        assert_eq!(actual, expected);
    }

    // -----------------------------------------------------------------------
    // Error
    // -----------------------------------------------------------------------

    #[test]
    fn error_response_roundtrip() {
        let v = ErrorResponse {
            error: ErrorDetail {
                code: Some("invalid_api_key".into()),
                message: "Incorrect API key.".into(),
                param: None,
                kind: "invalid_request_error".into(),
            },
        };
        roundtrip(&v);
    }

    #[test]
    fn error_response_json_shape() {
        let v = ErrorResponse {
            error: ErrorDetail {
                code: None,
                message: "bad request".into(),
                param: Some("model".into()),
                kind: "invalid_request_error".into(),
            },
        };
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["error"]["type"], "invalid_request_error");
        assert!(j["error"]["code"].is_null());
    }

    // -----------------------------------------------------------------------
    // Model / ListModelsResponse
    // -----------------------------------------------------------------------

    #[test]
    fn model_roundtrip() {
        let v = Model {
            id: "gpt-4o".into(),
            created: 1_700_000_000,
            object: "model".into(),
            owned_by: "openai".into(),
        };
        roundtrip(&v);
    }

    #[test]
    fn list_models_response_roundtrip() {
        let v = ListModelsResponse {
            object: "list".into(),
            data: vec![Model {
                id: "gpt-4o-mini".into(),
                created: 1_700_000_001,
                object: "model".into(),
                owned_by: "openai".into(),
            }],
        };
        roundtrip(&v);
    }

    // -----------------------------------------------------------------------
    // ServiceTier
    // -----------------------------------------------------------------------

    #[test]
    fn service_tier_serializes_snake_case() {
        assert_eq!(
            serde_json::to_value(ServiceTier::Auto).unwrap(),
            json!("auto")
        );
        assert_eq!(
            serde_json::to_value(ServiceTier::Priority).unwrap(),
            json!("priority")
        );
    }

    #[test]
    fn service_tier_deserializes() {
        let t: ServiceTier = serde_json::from_str(r#""flex""#).unwrap();
        assert_eq!(t, ServiceTier::Flex);
    }

    // -----------------------------------------------------------------------
    // StopConfiguration
    // -----------------------------------------------------------------------

    #[test]
    fn stop_single_roundtrip() {
        let v = StopConfiguration::Single("\\n".into());
        roundtrip(&v);
    }

    #[test]
    fn stop_multiple_roundtrip() {
        let v = StopConfiguration::Multiple(vec!["stop1".into(), "stop2".into()]);
        roundtrip(&v);
    }

    // -----------------------------------------------------------------------
    // ResponseFormat
    // -----------------------------------------------------------------------

    #[test]
    fn response_format_text_roundtrip() {
        let v = ResponseFormat::Text;
        roundtrip(&v);
        assert_json(&v, json!({"type": "text"}));
    }

    #[test]
    fn response_format_json_object_roundtrip() {
        let v = ResponseFormat::JsonObject;
        roundtrip(&v);
        assert_json(&v, json!({"type": "json_object"}));
    }

    #[test]
    fn response_format_json_schema_roundtrip() {
        let v = ResponseFormat::JsonSchema {
            json_schema: JsonSchemaConfig {
                name: "my_schema".into(),
                description: Some("A schema".into()),
                schema: Some(json!({"type": "object"})),
                strict: Some(true),
            },
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["type"], "json_schema");
        assert_eq!(j["json_schema"]["name"], "my_schema");
    }

    // -----------------------------------------------------------------------
    // Content parts
    // -----------------------------------------------------------------------

    #[test]
    fn user_content_part_text_roundtrip() {
        let v = UserContentPart::Text {
            text: "hello".into(),
        };
        roundtrip(&v);
        assert_json(&v, json!({"type": "text", "text": "hello"}));
    }

    #[test]
    fn user_content_part_image_roundtrip() {
        let v = UserContentPart::Image {
            image_url: ImageUrl {
                url: "https://example.com/img.png".into(),
                detail: Some(ImageDetail::High),
            },
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["type"], "image_url");
        assert_eq!(j["image_url"]["detail"], "high");
    }

    #[test]
    fn user_content_part_audio_roundtrip() {
        let v = UserContentPart::Audio {
            input_audio: InputAudio {
                data: "base64data".into(),
                format: InputAudioFormat::Wav,
            },
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "input_audio", "input_audio": {"data": "base64data", "format": "wav"}}),
        );
    }

    #[test]
    fn assistant_content_part_refusal_roundtrip() {
        let v = AssistantContentPart::Refusal {
            refusal: "I cannot do that.".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "refusal", "refusal": "I cannot do that."}),
        );
    }

    // -----------------------------------------------------------------------
    // Tool calls
    // -----------------------------------------------------------------------

    #[test]
    fn tool_call_roundtrip() {
        let v = ToolCall {
            id: "call_abc".into(),
            kind: "function".into(),
            function: ToolCallFunction {
                name: "get_weather".into(),
                arguments: r#"{"location":"Paris"}"#.into(),
            },
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["type"], "function");
    }

    #[test]
    fn tool_call_chunk_roundtrip() {
        let v = ToolCallChunk {
            index: 0,
            id: Some("call_1".into()),
            kind: Some("function".into()),
            function: Some(ToolCallChunkFunction {
                name: Some("fn_name".into()),
                arguments: Some("{".into()),
            }),
        };
        roundtrip(&v);
    }

    // -----------------------------------------------------------------------
    // ChatCompletionRequestMessage variants
    // -----------------------------------------------------------------------

    #[test]
    fn request_message_system_roundtrip() {
        let v = ChatCompletionRequestMessage::System(SystemMessageFields {
            content: StringOrParts::Text("You are a helpful assistant.".into()),
            name: None,
        });
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["role"], "system");
    }

    #[test]
    fn request_message_user_roundtrip() {
        let v = ChatCompletionRequestMessage::User(UserMessageFields {
            content: StringOrParts::Parts(vec![UserContentPart::Text { text: "Hi!".into() }]),
            name: Some("alice".into()),
        });
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["role"], "user");
        assert_eq!(j["name"], "alice");
    }

    #[test]
    fn request_message_assistant_with_tool_calls_roundtrip() {
        let v = ChatCompletionRequestMessage::Assistant(AssistantMessageFields {
            content: None,
            refusal: None,
            name: None,
            audio: None,
            tool_calls: Some(vec![ToolCall {
                id: "call_1".into(),
                kind: "function".into(),
                function: ToolCallFunction {
                    name: "search".into(),
                    arguments: "{}".into(),
                },
            }]),
            function_call: None,
        });
        roundtrip(&v);
    }

    #[test]
    fn request_message_tool_roundtrip() {
        let v = ChatCompletionRequestMessage::Tool(ToolMessageFields {
            content: StringOrParts::Text("result".into()),
            tool_call_id: "call_1".into(),
        });
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["role"], "tool");
        assert_eq!(j["tool_call_id"], "call_1");
    }

    #[test]
    fn request_message_developer_roundtrip() {
        let v = ChatCompletionRequestMessage::Developer(DeveloperMessageFields {
            content: StringOrParts::Text("dev instructions".into()),
            name: None,
        });
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["role"], "developer");
    }

    #[test]
    fn request_message_function_roundtrip() {
        let v = ChatCompletionRequestMessage::Function(FunctionMessageFields {
            content: Some("result".into()),
            name: "my_func".into(),
        });
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["role"], "function");
    }

    // -----------------------------------------------------------------------
    // ToolChoiceOption
    // -----------------------------------------------------------------------

    #[test]
    fn tool_choice_mode_none_roundtrip() {
        let v = ToolChoiceOption::Mode(ToolChoiceMode::None);
        roundtrip(&v);
        assert_json(&v, json!("none"));
    }

    #[test]
    fn tool_choice_named_roundtrip() {
        let v = ToolChoiceOption::Named(NamedToolChoice {
            kind: "function".into(),
            function: NamedToolChoiceFunction {
                name: "my_fn".into(),
            },
        });
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["type"], "function");
        assert_eq!(j["function"]["name"], "my_fn");
    }

    // -----------------------------------------------------------------------
    // CreateChatCompletionRequest
    // -----------------------------------------------------------------------

    #[test]
    fn create_chat_completion_request_minimal_roundtrip() {
        let v = CreateChatCompletionRequest {
            model: "gpt-4o".into(),
            messages: vec![ChatCompletionRequestMessage::User(UserMessageFields {
                content: StringOrParts::Text("Hello".into()),
                name: None,
            })],
            temperature: None,
            top_p: None,
            n: None,
            stream: None,
            stream_options: None,
            stop: None,
            max_completion_tokens: None,
            max_tokens: None,
            presence_penalty: None,
            frequency_penalty: None,
            logit_bias: None,
            logprobs: None,
            top_logprobs: None,
            seed: None,
            response_format: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            modalities: None,
            audio: None,
            reasoning_effort: None,
            store: None,
            metadata: None,
            prediction: None,
            service_tier: None,
            user: None,
            function_call: None,
            functions: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["model"], "gpt-4o");
        // Optional absent fields should not appear in JSON
        assert!(j.get("temperature").is_none());
        assert!(j.get("stream").is_none());
    }

    #[test]
    fn create_chat_completion_request_with_tools_roundtrip() {
        let v = CreateChatCompletionRequest {
            model: "gpt-4o".into(),
            messages: vec![],
            tools: Some(vec![ChatCompletionTool {
                kind: "function".into(),
                function: FunctionObject {
                    name: "get_weather".into(),
                    description: Some("Get the weather".into()),
                    parameters: Some(json!({"type": "object", "properties": {}})),
                    strict: Some(false),
                },
            }]),
            tool_choice: Some(ToolChoiceOption::Mode(ToolChoiceMode::Auto)),
            temperature: Some(0.7),
            top_p: None,
            n: None,
            stream: Some(false),
            stream_options: None,
            stop: None,
            max_completion_tokens: Some(512),
            max_tokens: None,
            presence_penalty: None,
            frequency_penalty: None,
            logit_bias: None,
            logprobs: None,
            top_logprobs: None,
            seed: None,
            response_format: None,
            parallel_tool_calls: Some(true),
            modalities: None,
            audio: None,
            reasoning_effort: None,
            store: None,
            metadata: None,
            prediction: None,
            service_tier: None,
            user: None,
            function_call: None,
            functions: None,
        };
        roundtrip(&v);
    }

    // -----------------------------------------------------------------------
    // CreateChatCompletionResponse
    // -----------------------------------------------------------------------

    #[test]
    fn create_chat_completion_response_roundtrip() {
        let v = CreateChatCompletionResponse {
            id: "chatcmpl-abc".into(),
            object: "chat.completion".into(),
            created: 1_700_000_000,
            model: "gpt-4o".into(),
            choices: vec![ChatCompletionChoice {
                index: 0,
                finish_reason: FinishReason::Stop,
                message: ChatCompletionResponseMessage {
                    role: "assistant".into(),
                    content: Some("Hello!".into()),
                    refusal: None,
                    tool_calls: None,
                    annotations: None,
                    function_call: None,
                    audio: None,
                },
                logprobs: None,
            }],
            usage: Some(CompletionUsage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                completion_tokens_details: None,
                prompt_tokens_details: None,
            }),
            service_tier: None,
            system_fingerprint: Some("fp_abc123".into()),
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["choices"][0]["finish_reason"], "stop");
    }

    // -----------------------------------------------------------------------
    // CreateChatCompletionStreamResponse
    // -----------------------------------------------------------------------

    #[test]
    fn stream_response_roundtrip() {
        let v = CreateChatCompletionStreamResponse {
            id: "chatcmpl-stream".into(),
            object: "chat.completion.chunk".into(),
            created: 1_700_000_000,
            model: "gpt-4o".into(),
            choices: vec![ChatCompletionStreamChoice {
                index: 0,
                delta: ChatCompletionStreamResponseDelta {
                    role: Some("assistant".into()),
                    content: Some("Hi".into()),
                    refusal: None,
                    tool_calls: None,
                    function_call: None,
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
            service_tier: None,
            system_fingerprint: None,
        };
        roundtrip(&v);
    }

    // -----------------------------------------------------------------------
    // Legacy Completions
    // -----------------------------------------------------------------------

    #[test]
    fn completion_prompt_variants() {
        let s = CompletionPrompt::String("test".into());
        assert_json(&s, json!("test"));

        let a = CompletionPrompt::StringArray(vec!["a".into(), "b".into()]);
        assert_json(&a, json!(["a", "b"]));

        let t = CompletionPrompt::TokenArray(vec![1212, 318]);
        assert_json(&t, json!([1212, 318]));
    }

    #[test]
    fn create_completion_request_roundtrip() {
        let v = CreateCompletionRequest {
            model: "gpt-3.5-turbo-instruct".into(),
            prompt: Some(CompletionPrompt::String("Once upon a time".into())),
            best_of: None,
            echo: Some(false),
            frequency_penalty: Some(0.0),
            logit_bias: None,
            logprobs: Some(0),
            max_tokens: Some(16),
            n: Some(1),
            presence_penalty: Some(0.0),
            seed: None,
            stop: Some(StopConfiguration::Single("\n".into())),
            stream: None,
            stream_options: None,
            suffix: None,
            temperature: Some(1.0),
            top_p: Some(1.0),
            user: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["model"], "gpt-3.5-turbo-instruct");
        assert_eq!(j["prompt"], "Once upon a time");
        assert_eq!(j["stop"], "\n");
    }

    #[test]
    fn create_completion_response_roundtrip() {
        let v = CreateCompletionResponse {
            id: "cmpl-abc".into(),
            object: "text_completion".into(),
            created: 1_700_000_000,
            model: "gpt-3.5-turbo-instruct".into(),
            choices: vec![CompletionChoice {
                finish_reason: "stop".into(),
                index: 0,
                logprobs: None,
                text: "...and they lived happily ever after.".into(),
            }],
            usage: Some(CompletionUsage {
                prompt_tokens: 5,
                completion_tokens: 7,
                total_tokens: 12,
                completion_tokens_details: None,
                prompt_tokens_details: None,
            }),
            system_fingerprint: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["object"], "text_completion");
        assert_eq!(
            j["choices"][0]["text"],
            "...and they lived happily ever after."
        );
    }

    #[test]
    fn completion_choice_logprobs_roundtrip() {
        let v = CompletionChoiceLogprobs {
            text_offset: Some(vec![0, 5, 10]),
            token_logprobs: Some(vec![-0.1, -0.5]),
            tokens: Some(vec!["Hello".into(), " world".into()]),
            top_logprobs: Some(vec![{
                let mut m = HashMap::new();
                m.insert("Hello".to_string(), -0.1_f64);
                m
            }]),
        };
        roundtrip(&v);
    }

    // -----------------------------------------------------------------------
    // Embeddings
    // -----------------------------------------------------------------------

    #[test]
    fn embedding_input_variants() {
        assert_json(&EmbeddingInput::String("hello".into()), json!("hello"));
        assert_json(
            &EmbeddingInput::StringArray(vec!["a".into(), "b".into()]),
            json!(["a", "b"]),
        );
        assert_json(&EmbeddingInput::TokenArray(vec![1, 2, 3]), json!([1, 2, 3]));
        assert_json(
            &EmbeddingInput::TokenArrayArray(vec![vec![1, 2], vec![3, 4]]),
            json!([[1, 2], [3, 4]]),
        );
    }

    #[test]
    fn create_embedding_request_roundtrip() {
        let v = CreateEmbeddingRequest {
            input: EmbeddingInput::String("The quick brown fox".into()),
            model: "text-embedding-3-small".into(),
            encoding_format: Some(EmbeddingEncodingFormat::Float),
            dimensions: Some(1536),
            user: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["encoding_format"], "float");
        assert_eq!(j["dimensions"], 1536);
    }

    #[test]
    fn embedding_encoding_format_base64_serializes() {
        assert_json(&EmbeddingEncodingFormat::Base64, json!("base64"));
    }

    #[test]
    fn create_embedding_response_roundtrip() {
        let v = CreateEmbeddingResponse {
            object: "list".into(),
            model: "text-embedding-3-small".into(),
            data: vec![Embedding {
                index: 0,
                embedding: vec![0.0023, -0.0093],
                object: "embedding".into(),
            }],
            usage: EmbeddingUsage {
                prompt_tokens: 8,
                total_tokens: 8,
            },
        };
        roundtrip(&v);
    }

    // -----------------------------------------------------------------------
    // Images
    // -----------------------------------------------------------------------

    #[test]
    fn image_quality_serializes() {
        assert_json(&ImageQuality::Hd, json!("hd"));
        assert_json(&ImageQuality::High, json!("high"));
        assert_json(&ImageQuality::Auto, json!("auto"));
    }

    #[test]
    fn image_response_format_serializes() {
        assert_json(&ImageResponseFormat::B64Json, json!("b64_json"));
        assert_json(&ImageResponseFormat::Url, json!("url"));
    }

    #[test]
    fn create_image_request_roundtrip() {
        let v = CreateImageRequest {
            prompt: "A cute cat".into(),
            model: Some("dall-e-3".into()),
            n: Some(1),
            quality: Some(ImageQuality::Hd),
            response_format: Some(ImageResponseFormat::Url),
            output_format: None,
            output_compression: None,
            stream: None,
            size: Some("1024x1024".into()),
            moderation: Some(ImageModeration::Auto),
            background: None,
            style: Some(ImageStyle::Vivid),
            user: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["quality"], "hd");
        assert_eq!(j["style"], "vivid");
        assert_eq!(j["moderation"], "auto");
        assert!(j.get("background").is_none());
    }

    #[test]
    fn create_image_edit_request_roundtrip() {
        let v = CreateImageEditRequest {
            prompt: "Add a hat".into(),
            image: json!("base64encodedimage"),
            mask: None,
            model: Some("gpt-image-1".into()),
            n: Some(1),
            size: Some("1024x1024".into()),
            response_format: None,
            output_format: Some(ImageOutputFormat::Png),
            output_compression: None,
            stream: None,
            quality: Some(ImageQuality::High),
            background: Some(ImageBackground::Transparent),
            user: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["output_format"], "png");
        assert_eq!(j["background"], "transparent");
    }

    #[test]
    fn create_image_variation_request_roundtrip() {
        let v = CreateImageVariationRequest {
            image: "base64data".into(),
            model: Some("dall-e-2".into()),
            n: Some(2),
            response_format: Some(ImageResponseFormat::Url),
            size: Some("512x512".into()),
            user: None,
        };
        roundtrip(&v);
    }

    #[test]
    fn images_response_roundtrip() {
        let v = ImagesResponse {
            created: 1_700_000_000,
            data: vec![Image {
                b64_json: Some("abc123".into()),
                url: None,
                revised_prompt: None,
            }],
            background: Some("opaque".into()),
            output_format: Some("png".into()),
            size: Some("1024x1024".into()),
            quality: Some("high".into()),
            usage: Some(ImageGenUsage {
                input_tokens: 50,
                total_tokens: 100,
                output_tokens: 50,
                input_tokens_details: ImageGenInputUsageDetails {
                    text_tokens: 10,
                    image_tokens: 40,
                },
                output_tokens_details: Some(ImageGenOutputTokensDetails {
                    image_tokens: 50,
                    text_tokens: 0,
                }),
            }),
        };
        roundtrip(&v);
    }

    // -----------------------------------------------------------------------
    // Files
    // -----------------------------------------------------------------------

    #[test]
    fn file_purpose_renames() {
        assert_json(&FilePurpose::FineTune, json!("fine-tune"));
        assert_json(&FilePurpose::FineTuneResults, json!("fine-tune-results"));
        assert_json(&FilePurpose::Assistants, json!("assistants"));
        assert_json(&FilePurpose::BatchOutput, json!("batch_output"));
    }

    #[test]
    fn openai_file_roundtrip() {
        let v = OpenAIFile {
            id: "file-abc123".into(),
            bytes: 120_000,
            created_at: 1_677_610_602,
            expires_at: Some(1_680_202_602),
            filename: "data.jsonl".into(),
            object: "file".into(),
            purpose: FilePurpose::FineTune,
            status: FileStatus::Processed,
            status_details: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["purpose"], "fine-tune");
        assert_eq!(j["status"], "processed");
    }

    #[test]
    fn list_files_response_roundtrip() {
        let v = ListFilesResponse {
            object: "list".into(),
            data: vec![],
            first_id: "file-abc123".into(),
            last_id: "file-abc456".into(),
            has_more: false,
        };
        roundtrip(&v);
    }

    #[test]
    fn delete_file_response_roundtrip() {
        let v = DeleteFileResponse {
            id: "file-abc123".into(),
            object: "file".into(),
            deleted: true,
        };
        roundtrip(&v);
    }

    #[test]
    fn file_expiration_after_roundtrip() {
        let v = FileExpirationAfter {
            anchor: "created_at".into(),
            seconds: 86_400,
        };
        roundtrip(&v);
    }

    // -----------------------------------------------------------------------
    // Uploads
    // -----------------------------------------------------------------------

    #[test]
    fn upload_status_serializes() {
        assert_json(&UploadStatus::Pending, json!("pending"));
        assert_json(&UploadStatus::Completed, json!("completed"));
        assert_json(&UploadStatus::Expired, json!("expired"));
    }

    #[test]
    fn create_upload_request_roundtrip() {
        let v = CreateUploadRequest {
            filename: "training.jsonl".into(),
            purpose: "fine-tune".into(),
            bytes: 2_147_483_648,
            mime_type: "application/jsonl".into(),
            expires_after: None,
        };
        roundtrip(&v);
    }

    #[test]
    fn upload_roundtrip() {
        let v = Upload {
            id: "upload_abc123".into(),
            created_at: 1_719_184_911,
            filename: "training_examples.jsonl".into(),
            bytes: 2_147_483_648,
            purpose: "fine-tune".into(),
            status: UploadStatus::Completed,
            expires_at: 1_719_127_296,
            object: Some("upload".into()),
            file: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["status"], "completed");
    }

    #[test]
    fn upload_part_roundtrip() {
        let v = UploadPart {
            id: "part_def456".into(),
            created_at: 1_719_186_911,
            upload_id: "upload_abc123".into(),
            object: "upload.part".into(),
        };
        roundtrip(&v);
    }

    // -----------------------------------------------------------------------
    // Moderations
    // -----------------------------------------------------------------------

    #[test]
    fn moderation_input_single_roundtrip() {
        let v = CreateModerationRequest {
            input: ModerationInput::Single("I want to hurt someone".into()),
            model: Some("omni-moderation-latest".into()),
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["input"], "I want to hurt someone");
    }

    #[test]
    fn moderation_input_array_roundtrip() {
        let v = CreateModerationRequest {
            input: ModerationInput::StringArray(vec!["text1".into(), "text2".into()]),
            model: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert!(j["input"].is_array());
        assert!(j.get("model").is_none());
    }

    #[test]
    fn moderation_input_multimodal_roundtrip() {
        let v = CreateModerationRequest {
            input: ModerationInput::MultiModal(vec![
                ModerationInputItem::Text {
                    text: "bad content".into(),
                },
                ModerationInputItem::ImageUrl {
                    image_url: ModerationImageUrlRef {
                        url: "https://example.com/img.jpg".into(),
                    },
                },
            ]),
            model: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["input"][0]["type"], "text");
        assert_eq!(j["input"][1]["type"], "image_url");
    }

    #[test]
    fn moderation_categories_slash_field_names() {
        let cats = ModerationCategories {
            hate: false,
            hate_threatening: true,
            harassment: false,
            harassment_threatening: false,
            illicit: Some(false),
            illicit_violent: Some(false),
            self_harm: false,
            self_harm_intent: false,
            self_harm_instructions: false,
            sexual: false,
            sexual_minors: false,
            violence: false,
            violence_graphic: false,
        };
        let j = serde_json::to_value(&cats).unwrap();
        // Fields with slashes must round-trip correctly under their JSON names
        assert_eq!(j["hate/threatening"], true);
        assert_eq!(j["harassment/threatening"], false);
        assert_eq!(j["self-harm"], false);
        assert_eq!(j["self-harm/intent"], false);
        assert_eq!(j["sexual/minors"], false);
        assert_eq!(j["violence/graphic"], false);

        let back: ModerationCategories = serde_json::from_value(j).unwrap();
        assert!(back.hate_threatening);
    }

    #[test]
    fn create_moderation_response_roundtrip() {
        let v = CreateModerationResponse {
            id: "modr-abc".into(),
            model: "omni-moderation-latest".into(),
            results: vec![ModerationResult {
                flagged: true,
                categories: ModerationCategories {
                    hate: true,
                    hate_threatening: false,
                    harassment: false,
                    harassment_threatening: false,
                    illicit: None,
                    illicit_violent: None,
                    self_harm: false,
                    self_harm_intent: false,
                    self_harm_instructions: false,
                    sexual: false,
                    sexual_minors: false,
                    violence: false,
                    violence_graphic: false,
                },
                category_scores: ModerationCategoryScores {
                    hate: 0.9,
                    hate_threatening: 0.01,
                    harassment: 0.05,
                    harassment_threatening: 0.01,
                    illicit: 0.0,
                    illicit_violent: 0.0,
                    self_harm: 0.0,
                    self_harm_intent: 0.0,
                    self_harm_instructions: 0.0,
                    sexual: 0.0,
                    sexual_minors: 0.0,
                    violence: 0.0,
                    violence_graphic: 0.0,
                },
                category_applied_input_types: None,
            }],
        };
        roundtrip(&v);
    }

    // -----------------------------------------------------------------------
    // Audio
    // -----------------------------------------------------------------------

    #[test]
    fn audio_response_format_serializes() {
        assert_json(&AudioResponseFormat::Json, json!("json"));
        assert_json(&AudioResponseFormat::VerboseJson, json!("verbose_json"));
        assert_json(&AudioResponseFormat::DiarizedJson, json!("diarized_json"));
    }

    #[test]
    fn speech_response_format_serializes() {
        assert_json(&SpeechResponseFormat::Mp3, json!("mp3"));
        assert_json(&SpeechResponseFormat::Pcm, json!("pcm"));
    }

    #[test]
    fn voice_ids_or_custom_voice_builtin_roundtrip() {
        let v = VoiceIdsOrCustomVoice::BuiltIn("alloy".into());
        assert_json(&v, json!("alloy"));
    }

    #[test]
    fn voice_ids_or_custom_voice_custom_roundtrip() {
        let v = VoiceIdsOrCustomVoice::Custom {
            id: "voice_1234".into(),
        };
        roundtrip(&v);
        assert_json(&v, json!({"id": "voice_1234"}));
    }

    #[test]
    fn create_speech_request_roundtrip() {
        let v = CreateSpeechRequest {
            model: "tts-1".into(),
            input: "Hello, world!".into(),
            voice: VoiceIdsOrCustomVoice::BuiltIn("nova".into()),
            instructions: None,
            response_format: Some(SpeechResponseFormat::Mp3),
            speed: Some(1.0),
            stream_format: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["voice"], "nova");
        assert_eq!(j["response_format"], "mp3");
        assert!(j.get("stream_format").is_none());
    }

    #[test]
    fn vad_config_roundtrip() {
        let v = VadConfig {
            kind: "server_vad".into(),
            prefix_padding_ms: Some(300),
            silence_duration_ms: Some(200),
            threshold: Some(0.5),
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["type"], "server_vad");
    }

    #[test]
    fn transcription_chunking_strategy_auto_roundtrip() {
        let v = TranscriptionChunkingStrategy::Auto("auto".into());
        assert_json(&v, json!("auto"));
    }

    #[test]
    fn transcription_chunking_strategy_vad_roundtrip() {
        let v = TranscriptionChunkingStrategy::Vad(VadConfig {
            kind: "server_vad".into(),
            prefix_padding_ms: None,
            silence_duration_ms: None,
            threshold: None,
        });
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["type"], "server_vad");
    }

    #[test]
    fn create_transcription_request_roundtrip() {
        let v = CreateTranscriptionRequest {
            file: "base64audiodata".into(),
            model: "gpt-4o-transcribe".into(),
            language: Some("en".into()),
            prompt: None,
            response_format: Some(AudioResponseFormat::Json),
            temperature: Some(0.0),
            include: Some(vec!["logprobs".into()]),
            timestamp_granularities: Some(vec!["word".into(), "segment".into()]),
            stream: None,
            chunking_strategy: None,
            known_speaker_names: None,
            known_speaker_references: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["model"], "gpt-4o-transcribe");
        assert_eq!(j["language"], "en");
        assert_eq!(j["response_format"], "json");
    }

    #[test]
    fn create_transcription_request_with_diarization_roundtrip() {
        let v = CreateTranscriptionRequest {
            file: "base64audiodata".into(),
            model: "gpt-4o-transcribe-diarize".into(),
            language: None,
            prompt: None,
            response_format: Some(AudioResponseFormat::DiarizedJson),
            temperature: None,
            include: None,
            timestamp_granularities: None,
            stream: None,
            chunking_strategy: Some(TranscriptionChunkingStrategy::Auto("auto".into())),
            known_speaker_names: Some(vec!["agent".into(), "customer".into()]),
            known_speaker_references: Some(vec!["ref1base64".into()]),
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["response_format"], "diarized_json");
        assert_eq!(j["known_speaker_names"][0], "agent");
    }

    #[test]
    fn transcript_text_usage_tokens_roundtrip() {
        let v = TranscriptTextUsageTokens {
            kind: "tokens".into(),
            input_tokens: 14,
            input_token_details: Some(TranscriptUsageInputTokenDetails {
                text_tokens: Some(10),
                audio_tokens: Some(4),
            }),
            output_tokens: 101,
            total_tokens: 115,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["type"], "tokens");
        assert_eq!(j["total_tokens"], 115);
    }

    #[test]
    fn transcript_text_usage_duration_roundtrip() {
        let v = TranscriptTextUsageDuration {
            kind: "duration".into(),
            seconds: 9.0,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["type"], "duration");
        assert_eq!(j["seconds"], 9.0);
    }

    #[test]
    fn transcript_text_usage_union_discriminates() {
        let tokens_json = json!({"type": "tokens", "input_tokens": 14, "output_tokens": 101, "total_tokens": 115});
        let u: TranscriptTextUsage = serde_json::from_value(tokens_json).unwrap();
        assert!(matches!(u, TranscriptTextUsage::Tokens(_)));

        let dur_json = json!({"type": "duration", "seconds": 9});
        let u2: TranscriptTextUsage = serde_json::from_value(dur_json).unwrap();
        assert!(matches!(u2, TranscriptTextUsage::Duration(_)));
    }

    #[test]
    fn create_transcription_response_json_roundtrip() {
        let v = CreateTranscriptionResponseJson {
            text: "Hello world".into(),
            logprobs: Some(vec![TranscriptionTokenLogprob {
                token: "Hello".into(),
                logprob: -0.05,
                bytes: Some(vec![72.0, 101.0]),
            }]),
            usage: Some(TranscriptTextUsage::Duration(TranscriptTextUsageDuration {
                kind: "duration".into(),
                seconds: 1.5,
            })),
        };
        roundtrip(&v);
    }

    #[test]
    fn transcription_segment_roundtrip() {
        let v = TranscriptionSegment {
            id: 0,
            seek: 0,
            start: 0.0,
            end: 3.32,
            text: " The beach was a popular spot.".into(),
            tokens: vec![50364, 440],
            temperature: 0.0,
            avg_logprob: -0.286,
            compression_ratio: 1.236,
            no_speech_prob: 0.0099,
        };
        roundtrip(&v);
    }

    #[test]
    fn transcription_diarized_segment_roundtrip() {
        let v = TranscriptionDiarizedSegment {
            kind: "transcript.text.segment".into(),
            id: "seg_001".into(),
            start: 0.0,
            end: 5.2,
            text: "Thanks for calling.".into(),
            speaker: "agent".into(),
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["type"], "transcript.text.segment");
        assert_eq!(j["speaker"], "agent");
    }

    #[test]
    fn create_transcription_response_diarized_roundtrip() {
        let v = CreateTranscriptionResponseDiarizedJson {
            task: "transcribe".into(),
            duration: 42.7,
            text: "Agent: Hello. Customer: Hi.".into(),
            segments: vec![TranscriptionDiarizedSegment {
                kind: "transcript.text.segment".into(),
                id: "seg_001".into(),
                start: 0.0,
                end: 5.2,
                text: "Hello.".into(),
                speaker: "agent".into(),
            }],
            usage: Some(TranscriptTextUsage::Duration(TranscriptTextUsageDuration {
                kind: "duration".into(),
                seconds: 43.0,
            })),
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["task"], "transcribe");
    }

    #[test]
    fn create_translation_request_roundtrip() {
        let v = CreateTranslationRequest {
            file: "audiodata".into(),
            model: "whisper-1".into(),
            prompt: Some("This is English".into()),
            response_format: Some("json".into()),
            temperature: Some(0.0),
        };
        roundtrip(&v);
    }

    #[test]
    fn create_translation_response_verbose_json_roundtrip() {
        let v = CreateTranslationResponseVerboseJson {
            language: "english".into(),
            duration: 8.47,
            text: "The beach was popular.".into(),
            segments: None,
        };
        roundtrip(&v);
    }

    // -----------------------------------------------------------------------
    // Batches
    // -----------------------------------------------------------------------

    #[test]
    fn batch_status_serializes() {
        assert_json(&BatchStatus::InProgress, json!("in_progress"));
        assert_json(&BatchStatus::Cancelling, json!("cancelling"));
        assert_json(&BatchStatus::Completed, json!("completed"));
    }

    #[test]
    fn batch_roundtrip() {
        let v = Batch {
            id: "batch_abc123".into(),
            object: "batch".into(),
            endpoint: "/v1/chat/completions".into(),
            model: Some("gpt-4o-mini".into()),
            errors: None,
            input_file_id: "file-abc123".into(),
            completion_window: "24h".into(),
            status: BatchStatus::Completed,
            output_file_id: Some("file-out".into()),
            error_file_id: None,
            created_at: 1_711_471_533,
            in_progress_at: Some(1_711_471_538),
            expires_at: Some(1_711_557_933),
            finalizing_at: Some(1_711_493_133),
            completed_at: Some(1_711_493_163),
            failed_at: None,
            expired_at: None,
            cancelling_at: None,
            cancelled_at: None,
            request_counts: Some(BatchRequestCounts {
                total: 100,
                completed: 95,
                failed: 5,
            }),
            usage: Some(BatchUsage {
                input_tokens: 1500,
                input_tokens_details: BatchUsageInputDetails {
                    cached_tokens: 1024,
                },
                output_tokens: 500,
                output_tokens_details: BatchUsageOutputDetails {
                    reasoning_tokens: 300,
                },
                total_tokens: 2000,
            }),
            metadata: Some({
                let mut m = HashMap::new();
                m.insert("customer_id".to_string(), "user_123".to_string());
                m
            }),
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["status"], "completed");
        assert_eq!(j["request_counts"]["total"], 100);
        assert_eq!(j["usage"]["input_tokens_details"]["cached_tokens"], 1024);
        assert!(j.get("failed_at").is_none());
    }

    #[test]
    fn batch_errors_roundtrip() {
        let v = Batch {
            id: "batch_err".into(),
            object: "batch".into(),
            endpoint: "/v1/completions".into(),
            model: None,
            errors: Some(BatchErrors {
                object: Some("list".into()),
                data: Some(vec![BatchError {
                    code: Some("invalid_json_line".into()),
                    message: Some("Line 3 is not valid JSON.".into()),
                    param: None,
                    line: Some(3),
                }]),
            }),
            input_file_id: "file-1".into(),
            completion_window: "24h".into(),
            status: BatchStatus::Failed,
            output_file_id: None,
            error_file_id: Some("file-err".into()),
            created_at: 1_711_471_533,
            in_progress_at: None,
            expires_at: None,
            finalizing_at: None,
            completed_at: None,
            failed_at: Some(1_711_472_000),
            expired_at: None,
            cancelling_at: None,
            cancelled_at: None,
            request_counts: None,
            usage: None,
            metadata: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["errors"]["data"][0]["line"], 3);
    }

    #[test]
    fn list_batches_response_roundtrip() {
        let v = ListBatchesResponse {
            object: "list".into(),
            data: vec![],
            first_id: Some("batch_abc123".into()),
            last_id: Some("batch_abc456".into()),
            has_more: false,
        };
        roundtrip(&v);
    }

    // -----------------------------------------------------------------------
    // Fine-Tuning
    // -----------------------------------------------------------------------

    #[test]
    fn auto_or_value_auto_roundtrip() {
        let v = AutoOrValue::Auto("auto".into());
        assert_json(&v, json!("auto"));
    }

    #[test]
    fn auto_or_value_integer_roundtrip() {
        let v = AutoOrValue::Integer(4);
        assert_json(&v, json!(4));
    }

    #[test]
    fn auto_or_value_number_roundtrip() {
        let j = json!(0.0001_f64);
        let v: AutoOrValue = serde_json::from_value(j.clone()).unwrap();
        assert!(matches!(v, AutoOrValue::Number(_)));
    }

    #[test]
    fn fine_tune_method_type_serializes() {
        assert_json(&FineTuneMethodType::Supervised, json!("supervised"));
        assert_json(&FineTuneMethodType::Dpo, json!("dpo"));
        assert_json(&FineTuneMethodType::Reinforcement, json!("reinforcement"));
    }

    #[test]
    fn fine_tune_method_supervised_roundtrip() {
        let v = FineTuneMethod {
            kind: FineTuneMethodType::Supervised,
            supervised: Some(FineTuneSupervisedMethod {
                hyperparameters: Some(FineTuneSupervisedHyperparameters {
                    batch_size: Some(AutoOrValue::Auto("auto".into())),
                    learning_rate_multiplier: Some(AutoOrValue::Auto("auto".into())),
                    n_epochs: Some(AutoOrValue::Integer(4)),
                }),
            }),
            dpo: None,
            reinforcement: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["type"], "supervised");
        assert_eq!(j["supervised"]["hyperparameters"]["n_epochs"], 4);
    }

    #[test]
    fn fine_tune_method_dpo_roundtrip() {
        let v = FineTuneMethod {
            kind: FineTuneMethodType::Dpo,
            supervised: None,
            dpo: Some(FineTuneDPOMethod {
                hyperparameters: Some(FineTuneDPOHyperparameters {
                    beta: Some(AutoOrValue::Number(0.1)),
                    batch_size: Some(AutoOrValue::Auto("auto".into())),
                    learning_rate_multiplier: None,
                    n_epochs: None,
                }),
            }),
            reinforcement: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["type"], "dpo");
    }

    #[test]
    fn wandb_config_roundtrip() {
        let v = WandbConfig {
            project: "my-project".into(),
            name: Some("run-1".into()),
            entity: None,
            tags: Some(vec!["openai/finetune".into()]),
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["project"], "my-project");
        assert!(j.get("entity").is_none());
    }

    #[test]
    fn fine_tuning_integration_roundtrip() {
        let v = FineTuningIntegration {
            kind: "wandb".into(),
            wandb: WandbConfig {
                project: "my-wandb-project".into(),
                name: None,
                entity: None,
                tags: None,
            },
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["type"], "wandb");
        assert_eq!(j["wandb"]["project"], "my-wandb-project");
    }

    #[test]
    fn create_fine_tuning_job_request_roundtrip() {
        let v = CreateFineTuningJobRequest {
            model: "gpt-4o-mini".into(),
            training_file: "file-abc123".into(),
            hyperparameters: None,
            suffix: Some("custom-model".into()),
            validation_file: None,
            integrations: Some(vec![FineTuningIntegration {
                kind: "wandb".into(),
                wandb: WandbConfig {
                    project: "proj".into(),
                    name: None,
                    entity: None,
                    tags: None,
                },
            }]),
            seed: Some(42),
            method: Some(FineTuneMethod {
                kind: FineTuneMethodType::Supervised,
                supervised: Some(FineTuneSupervisedMethod {
                    hyperparameters: Some(FineTuneSupervisedHyperparameters {
                        batch_size: Some(AutoOrValue::Auto("auto".into())),
                        learning_rate_multiplier: Some(AutoOrValue::Auto("auto".into())),
                        n_epochs: Some(AutoOrValue::Auto("auto".into())),
                    }),
                }),
                dpo: None,
                reinforcement: None,
            }),
            metadata: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["model"], "gpt-4o-mini");
        assert_eq!(j["seed"], 42);
        assert!(j.get("hyperparameters").is_none());
    }

    #[test]
    fn fine_tuning_job_status_serializes() {
        assert_json(
            &FineTuningJobStatus::ValidatingFiles,
            json!("validating_files"),
        );
        assert_json(&FineTuningJobStatus::Succeeded, json!("succeeded"));
    }

    #[test]
    fn fine_tuning_job_roundtrip() {
        let v = FineTuningJob {
            id: "ftjob-abc123".into(),
            object: "fine_tuning.job".into(),
            created_at: 1_692_661_014,
            error: None,
            fine_tuned_model: Some("ft:gpt-4o-mini:org:custom:7q8mpxmy".into()),
            finished_at: Some(1_692_661_190),
            hyperparameters: FineTuningJobHyperparameters {
                batch_size: Some(AutoOrValue::Integer(1)),
                learning_rate_multiplier: Some(AutoOrValue::Number(1.0)),
                n_epochs: Some(AutoOrValue::Integer(4)),
            },
            model: "gpt-4o-mini".into(),
            organization_id: "org-123".into(),
            result_files: vec!["file-abc123".into()],
            status: FineTuningJobStatus::Succeeded,
            trained_tokens: Some(5768),
            training_file: "file-abc123".into(),
            validation_file: None,
            integrations: Some(vec![]),
            seed: 0,
            estimated_finish: None,
            method: None,
            metadata: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["object"], "fine_tuning.job");
        assert_eq!(j["status"], "succeeded");
        assert!(j["validation_file"].is_null());
    }

    #[test]
    fn fine_tuning_job_checkpoint_roundtrip() {
        let v = FineTuningJobCheckpoint {
            id: "ftckpt_abc".into(),
            object: "fine_tuning.job.checkpoint".into(),
            created_at: 1_712_211_699,
            fine_tuned_model_checkpoint: "ft:gpt-4o-mini:org:custom:9AB:ckpt-step-88".into(),
            step_number: 88,
            metrics: FineTuningJobCheckpointMetrics {
                step: Some(88.0),
                train_loss: Some(0.478),
                train_mean_token_accuracy: Some(0.924),
                valid_loss: Some(10.112),
                valid_mean_token_accuracy: Some(0.145),
                full_valid_loss: Some(0.567),
                full_valid_mean_token_accuracy: Some(0.944),
            },
            fine_tuning_job_id: "ftjob-abc".into(),
        };
        roundtrip(&v);
    }

    #[test]
    fn fine_tuning_job_event_roundtrip() {
        let v = FineTuningJobEvent {
            id: "ftevent-abc123".into(),
            object: "fine_tuning.job.event".into(),
            created_at: 1_677_610_602,
            level: FineTuningJobEventLevel::Info,
            message: "Created fine-tuning job".into(),
            kind: Some(FineTuningJobEventKind::Message),
            data: Some(json!({})),
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["level"], "info");
        assert_eq!(j["type"], "message");
    }

    #[test]
    fn fine_tuning_job_event_no_type_roundtrip() {
        let v = FineTuningJobEvent {
            id: "ftevent-xyz".into(),
            object: "fine_tuning.job.event".into(),
            created_at: 1_677_610_700,
            level: FineTuningJobEventLevel::Warn,
            message: "Step metrics".into(),
            kind: None,
            data: None,
        };
        roundtrip(&v);
        let j = serde_json::to_value(&v).unwrap();
        // absent optional fields must not appear
        assert!(j.get("type").is_none());
        assert!(j.get("data").is_none());
    }

    #[test]
    fn fine_tuning_job_event_level_serializes() {
        assert_json(&FineTuningJobEventLevel::Warn, json!("warn"));
        assert_json(&FineTuningJobEventLevel::Error, json!("error"));
    }

    #[test]
    fn list_paginated_fine_tuning_jobs_response_roundtrip() {
        let v = ListPaginatedFineTuningJobsResponse {
            object: "list".into(),
            data: vec![],
            has_more: true,
        };
        roundtrip(&v);
    }

    #[test]
    fn list_fine_tuning_job_events_response_roundtrip() {
        let v = ListFineTuningJobEventsResponse {
            object: "list".into(),
            data: vec![],
            has_more: false,
        };
        roundtrip(&v);
    }

    // -----------------------------------------------------------------------
    // Deserialize from real-world-shaped JSON blobs
    // -----------------------------------------------------------------------

    #[test]
    fn deserialize_chat_completion_from_json() {
        let raw = r#"{
            "id": "chatcmpl-abc",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "Hello!"
                },
                "logprobs": null
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15
            }
        }"#;
        let v: CreateChatCompletionResponse = serde_json::from_str(raw).unwrap();
        assert_eq!(v.id, "chatcmpl-abc");
        assert_eq!(v.choices[0].finish_reason, FinishReason::Stop);
        assert_eq!(v.choices[0].message.content.as_deref(), Some("Hello!"));
    }

    #[test]
    fn deserialize_stream_chunk_from_json() {
        let raw = r#"{
            "id": "chatcmpl-stream",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": "Hi"},
                "finish_reason": null
            }]
        }"#;
        let v: CreateChatCompletionStreamResponse = serde_json::from_str(raw).unwrap();
        assert_eq!(v.choices[0].delta.content.as_deref(), Some("Hi"));
    }

    #[test]
    fn deserialize_embeddings_response_from_json() {
        let raw = r#"{
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [{"index": 0, "object": "embedding", "embedding": [0.1, 0.2, 0.3]}],
            "usage": {"prompt_tokens": 8, "total_tokens": 8}
        }"#;
        let v: CreateEmbeddingResponse = serde_json::from_str(raw).unwrap();
        assert_eq!(v.data[0].embedding.len(), 3);
    }

    #[test]
    fn deserialize_fine_tuning_job_from_json() {
        let raw = r#"{
            "id": "ftjob-abc123",
            "object": "fine_tuning.job",
            "model": "gpt-4o-mini",
            "created_at": 1692661014,
            "finished_at": 1692661190,
            "fine_tuned_model": "ft:gpt-4o-mini:org:suf:abc",
            "error": null,
            "organization_id": "org-123",
            "result_files": ["file-abc123"],
            "status": "succeeded",
            "validation_file": null,
            "training_file": "file-abc123",
            "hyperparameters": {"n_epochs": 4, "batch_size": 1, "learning_rate_multiplier": 1.0},
            "trained_tokens": 5768,
            "seed": 0
        }"#;
        let v: FineTuningJob = serde_json::from_str(raw).unwrap();
        assert_eq!(v.status, FineTuningJobStatus::Succeeded);
        assert_eq!(v.trained_tokens, Some(5768));
    }

    #[test]
    fn deserialize_batch_from_json() {
        let raw = r#"{
            "id": "batch_abc123",
            "object": "batch",
            "endpoint": "/v1/completions",
            "input_file_id": "file-abc123",
            "completion_window": "24h",
            "status": "completed",
            "created_at": 1711471533,
            "request_counts": {"total": 100, "completed": 95, "failed": 5}
        }"#;
        let v: Batch = serde_json::from_str(raw).unwrap();
        assert_eq!(v.status, BatchStatus::Completed);
        assert_eq!(v.request_counts.as_ref().unwrap().total, 100);
    }

    #[test]
    fn deserialize_moderation_response_from_json() {
        let raw = r#"{
            "id": "modr-abc",
            "model": "text-moderation-stable",
            "results": [{
                "flagged": true,
                "categories": {
                    "hate": true, "hate/threatening": false,
                    "harassment": false, "harassment/threatening": false,
                    "illicit": false, "illicit/violent": false,
                    "self-harm": false, "self-harm/intent": false, "self-harm/instructions": false,
                    "sexual": false, "sexual/minors": false,
                    "violence": false, "violence/graphic": false
                },
                "category_scores": {
                    "hate": 0.9, "hate/threatening": 0.01,
                    "harassment": 0.05, "harassment/threatening": 0.01,
                    "illicit": 0.0, "illicit/violent": 0.0,
                    "self-harm": 0.0, "self-harm/intent": 0.0, "self-harm/instructions": 0.0,
                    "sexual": 0.0, "sexual/minors": 0.0,
                    "violence": 0.0, "violence/graphic": 0.0
                }
            }]
        }"#;
        let v: CreateModerationResponse = serde_json::from_str(raw).unwrap();
        assert!(v.results[0].flagged);
        assert!(v.results[0].categories.hate);
        assert_eq!(v.results[0].category_scores.hate, 0.9);
    }

    #[test]
    fn deserialize_file_object_from_json() {
        let raw = r#"{
            "id": "file-abc123",
            "object": "file",
            "bytes": 120000,
            "created_at": 1677610602,
            "filename": "salesOverview.pdf",
            "purpose": "assistants",
            "status": "processed"
        }"#;
        let v: OpenAIFile = serde_json::from_str(raw).unwrap();
        assert_eq!(v.purpose, FilePurpose::Assistants);
        assert_eq!(v.status, FileStatus::Processed);
    }
}
