//! Translates between the OpenAI Chat Completions API and the Anthropic
//! Messages API, and exposes an [`AnthropicProxy`] that combines translation
//! with the typed Anthropic client from [`crate::operations::anthropic`].
//!
//! # Structure
//!
//! - **[`ToAnthropic`]** — convert an OpenAI type into its Anthropic equivalent.
//! - **[`ToOpenAI`]** — convert an Anthropic type back into its OpenAI equivalent.
//! - **[`WithModel`]** — bundle a value with a model-name string for conversions
//!   that need the original model identifier (e.g. `ant::Message → oai::…`).
//! - **[`AnthropicProxy`]** — wraps `AnthropicClient` and exposes one async
//!   method per proxied OpenAI operation, handling translation in both directions.
//! - Legacy free functions (`translate_request`, `translate_response`, …) are
//!   kept for backward compatibility; they delegate to the trait impls.

use std::collections::HashMap;

use serde_json::{Value, json};

use crate::config::BackendConfig;
use crate::models::anthropic as ant;
use crate::models::openai as oai;
use crate::operations::anthropic::{AnthropicClient, AnthropicError};
use crate::operations::AnthropicOperations;

// ============================================================
// Errors
// ============================================================

/// Errors that can occur while translating between OpenAI and Anthropic schemas.
#[derive(Debug, PartialEq)]
pub enum TranslationError {
    /// A feature present in the OpenAI request has no Anthropic equivalent.
    UnsupportedFeature(String),
    /// A `data:` URI in an image URL could not be parsed.
    InvalidDataUri(String),
}

impl std::fmt::Display for TranslationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TranslationError::UnsupportedFeature(msg) => write!(f, "unsupported feature: {msg}"),
            TranslationError::InvalidDataUri(msg) => write!(f, "invalid data URI: {msg}"),
        }
    }
}

impl std::error::Error for TranslationError {}

/// Errors that can occur inside [`AnthropicProxy`] methods.
#[derive(Debug)]
pub enum AnthropicProxyError {
    Translation(TranslationError),
    Api(AnthropicError),
}

impl std::fmt::Display for AnthropicProxyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AnthropicProxyError::Translation(e) => write!(f, "translation error: {e}"),
            AnthropicProxyError::Api(e) => write!(f, "anthropic api error: {e}"),
        }
    }
}

impl std::error::Error for AnthropicProxyError {}

impl From<TranslationError> for AnthropicProxyError {
    fn from(e: TranslationError) -> Self { Self::Translation(e) }
}

impl From<AnthropicError> for AnthropicProxyError {
    fn from(e: AnthropicError) -> Self { Self::Api(e) }
}

// ============================================================
// Translation traits
// ============================================================

/// Convert an OpenAI type into the equivalent Anthropic type.
///
/// Conversions that are always safe return `Ok(_)`.  Those that can fail for
/// unsupported features propagate a [`TranslationError`].
pub trait ToAnthropic {
    type Anthropic;
    fn to_anthropic(self) -> Result<Self::Anthropic, TranslationError>;
}

/// Convert an Anthropic type back into the equivalent OpenAI type.
///
/// The Anthropic → OpenAI direction is always representable (we drop fields
/// that OpenAI does not model), so this trait is infallible.
pub trait ToOpenAI {
    type OpenAI;
    fn to_openai(self) -> Self::OpenAI;
}

/// Attach an associated `model` name to a value for conversions that need it.
///
/// Some conversions (e.g. `ant::Message → oai::CreateChatCompletionResponse`)
/// require the original model identifier that the client sent.  Wrap the value
/// with `WithModel::new(value, model_name)` before calling `.to_openai()`.
pub struct WithModel<T> {
    pub inner: T,
    pub model: String,
}

impl<T> WithModel<T> {
    pub fn new(inner: T, model: impl Into<String>) -> Self {
        Self { inner, model: model.into() }
    }
}

// ============================================================
// ToAnthropic implementations
// ============================================================

impl ToAnthropic for oai::StopConfiguration {
    type Anthropic = Vec<String>;

    fn to_anthropic(self) -> Result<Vec<String>, TranslationError> {
        Ok(match self {
            oai::StopConfiguration::Single(s) => vec![s],
            oai::StopConfiguration::Multiple(v) => v,
        })
    }
}

impl ToAnthropic for oai::ServiceTier {
    type Anthropic = String;

    fn to_anthropic(self) -> Result<String, TranslationError> {
        Ok(match self {
            oai::ServiceTier::Auto => "auto",
            oai::ServiceTier::Default => "default",
            oai::ServiceTier::Flex => "flex",
            oai::ServiceTier::Scale => "scale",
            oai::ServiceTier::Priority => "priority",
        }
        .to_string())
    }
}

impl ToAnthropic for oai::ChatCompletionTool {
    type Anthropic = ant::AnyTool;

    fn to_anthropic(self) -> Result<ant::AnyTool, TranslationError> {
        let f = self.function;
        let input_schema = if let Some(ref params) = f.parameters {
            json!({
                "type": params.get("type").and_then(|v| v.as_str()).unwrap_or("object"),
                "properties": params.get("properties"),
                "required": params.get("required"),
            })
        } else {
            json!({ "type": "object" })
        };

        let mut tool = json!({ "name": f.name, "input_schema": input_schema });
        if let Some(desc) = f.description {
            tool["description"] = json!(desc);
        }
        if let Some(strict) = f.strict {
            tool["strict"] = json!(strict);
        }
        Ok(tool)
    }
}

impl ToAnthropic for oai::ResponseFormat {
    type Anthropic = Option<ant::OutputConfig>;

    fn to_anthropic(self) -> Result<Option<ant::OutputConfig>, TranslationError> {
        Ok(match self {
            oai::ResponseFormat::Text | oai::ResponseFormat::JsonObject => None,
            oai::ResponseFormat::JsonSchema { json_schema } => {
                let schema = json_schema.schema.unwrap_or_else(|| json!({}));
                Some(ant::OutputConfig {
                    effort: None,
                    format: Some(ant::JsonOutputFormat {
                        r#type: "json_schema".to_string(),
                        schema,
                    }),
                })
            }
        })
    }
}

impl ToAnthropic for oai::UserContentPart {
    type Anthropic = ant::InputContentBlock;

    fn to_anthropic(self) -> Result<ant::InputContentBlock, TranslationError> {
        match self {
            oai::UserContentPart::Text { text } => Ok(ant::InputContentBlock::Text {
                text,
                cache_control: None,
                citations: None,
            }),
            oai::UserContentPart::Image { image_url } => {
                let source = if image_url.url.starts_with("data:") {
                    let (media_type, data) = parse_data_uri(&image_url.url)
                        .ok_or_else(|| TranslationError::InvalidDataUri(image_url.url.clone()))?;
                    ant::ImageSource::Base64 { data, media_type }
                } else {
                    ant::ImageSource::Url { url: image_url.url }
                };
                Ok(ant::InputContentBlock::Image { source, cache_control: None })
            }
            oai::UserContentPart::Audio { .. } => Err(TranslationError::UnsupportedFeature(
                "audio input is not supported by the Anthropic Messages API".to_string(),
            )),
            oai::UserContentPart::File { file } => {
                let data = file.file_data.ok_or_else(|| {
                    TranslationError::UnsupportedFeature(
                        "file upload by file_id is not supported; provide file_data instead"
                            .to_string(),
                    )
                })?;
                Ok(ant::InputContentBlock::Document {
                    source: ant::PdfSource::Base64 {
                        data,
                        media_type: "application/pdf".to_string(),
                    },
                    cache_control: None,
                    title: file.filename,
                    context: None,
                    citations: None,
                })
            }
        }
    }
}

impl ToAnthropic for oai::CreateChatCompletionRequest {
    type Anthropic = ant::CreateMessageParams;

    fn to_anthropic(self) -> Result<ant::CreateMessageParams, TranslationError> {
        let model = translate_model_name(&self.model);

        let user_id = self.user.or_else(|| {
            self.metadata
                .as_ref()
                .and_then(|m| m.get("user_id"))
                .cloned()
        });
        let metadata = user_id.map(|uid| ant::Metadata { user_id: Some(uid) });

        let (system, messages) = translate_messages(self.messages)?;

        let max_tokens = self
            .max_completion_tokens
            .or(self.max_tokens)
            .map(|n| n as i64)
            .unwrap_or(4096);

        let stop_sequences = self.stop.map(|s| s.to_anthropic()).transpose()?;

        let tools = self
            .tools
            .map(|tools| {
                tools.into_iter().map(|t| t.to_anthropic()).collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;

        let disable_parallel = self.parallel_tool_calls.map(|p| !p);
        let tool_choice = match self.tool_choice {
            Some(tc) => Some(tool_choice_to_anthropic(tc, disable_parallel)),
            None => {
                if disable_parallel == Some(true) {
                    Some(ant::ToolChoice::Auto { disable_parallel_tool_use: Some(true) })
                } else {
                    None
                }
            }
        };

        let thinking = self
            .reasoning_effort
            .as_deref()
            .map(translate_reasoning_effort);

        let json_object_mode =
            matches!(self.response_format, Some(oai::ResponseFormat::JsonObject));
        let output_config =
            self.response_format.map(|rf| rf.to_anthropic()).transpose()?.flatten();

        let system = if json_object_mode {
            const JSON_INSTRUCTION: &str =
                "Respond with valid JSON only. Do not wrap the response in a markdown code block.";
            Some(match system {
                Some(ant::SystemPrompt::Text(existing)) => {
                    ant::SystemPrompt::Text(format!("{existing}\n{JSON_INSTRUCTION}"))
                }
                Some(ant::SystemPrompt::Blocks(mut blocks)) => {
                    blocks.push(json!({ "type": "text", "text": JSON_INSTRUCTION }));
                    ant::SystemPrompt::Blocks(blocks)
                }
                None => ant::SystemPrompt::Text(JSON_INSTRUCTION.to_string()),
            })
        } else {
            system
        };

        let service_tier =
            self.service_tier.map(|st| st.to_anthropic()).transpose()?;

        Ok(ant::CreateMessageParams {
            model,
            messages,
            max_tokens,
            system,
            metadata,
            stop_sequences,
            stream: self.stream,
            temperature: self.temperature,
            top_k: None,
            top_p: self.top_p,
            thinking,
            tools,
            tool_choice,
            output_config,
            service_tier,
            container: None,
            inference_geo: None,
            cache_control: None,
        })
    }
}

// ============================================================
// ToOpenAI implementations
// ============================================================

impl ToOpenAI for ant::StopReason {
    type OpenAI = oai::FinishReason;

    fn to_openai(self) -> oai::FinishReason {
        match self {
            ant::StopReason::EndTurn | ant::StopReason::StopSequence | ant::StopReason::PauseTurn => {
                oai::FinishReason::Stop
            }
            ant::StopReason::MaxTokens => oai::FinishReason::Length,
            ant::StopReason::ToolUse => oai::FinishReason::ToolCalls,
            ant::StopReason::Refusal => oai::FinishReason::ContentFilter,
        }
    }
}

impl ToOpenAI for Option<ant::StopReason> {
    type OpenAI = oai::FinishReason;

    fn to_openai(self) -> oai::FinishReason {
        self.map(|r| r.to_openai()).unwrap_or(oai::FinishReason::Stop)
    }
}

impl ToOpenAI for ant::Usage {
    type OpenAI = oai::CompletionUsage;

    fn to_openai(self) -> oai::CompletionUsage {
        let prompt_tokens = self.input_tokens as u32;
        let completion_tokens = self.output_tokens as u32;
        let cached = self.cache_read_input_tokens.unwrap_or(0) as u32;

        oai::CompletionUsage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            completion_tokens_details: None,
            prompt_tokens_details: if cached > 0 {
                Some(oai::PromptTokensDetails { audio_tokens: 0, cached_tokens: cached })
            } else {
                None
            },
        }
    }
}

impl ToOpenAI for ant::ErrorResponse {
    type OpenAI = oai::ErrorResponse;

    fn to_openai(self) -> oai::ErrorResponse {
        let (kind, message) = match self.error {
            ant::ErrorDetail::InvalidRequest { message } => {
                ("invalid_request_error".to_string(), message)
            }
            ant::ErrorDetail::Authentication { message } => {
                ("invalid_api_key".to_string(), message)
            }
            ant::ErrorDetail::Billing { message } => ("billing_error".to_string(), message),
            ant::ErrorDetail::Permission { message } => {
                ("insufficient_quota".to_string(), message)
            }
            ant::ErrorDetail::NotFound { message } => ("model_not_found".to_string(), message),
            ant::ErrorDetail::RateLimit { message } => ("rate_limit_error".to_string(), message),
            ant::ErrorDetail::GatewayTimeout { message } => ("timeout".to_string(), message),
            ant::ErrorDetail::Api { message } => ("api_error".to_string(), message),
            ant::ErrorDetail::Overloaded { message } => ("server_error".to_string(), message),
        };
        oai::ErrorResponse {
            error: oai::ErrorDetail { code: None, message, param: None, kind },
        }
    }
}

impl ToOpenAI for ant::ModelInfo {
    type OpenAI = oai::Model;

    fn to_openai(self) -> oai::Model {
        oai::Model {
            id: self.id,
            created: parse_iso8601_to_unix(&self.created_at),
            object: "model".to_string(),
            owned_by: "anthropic".to_string(),
        }
    }
}

impl ToOpenAI for ant::ListModelsResponse {
    type OpenAI = oai::ListModelsResponse;

    fn to_openai(self) -> oai::ListModelsResponse {
        oai::ListModelsResponse {
            object: "list".to_string(),
            data: self.data.into_iter().map(|m| m.to_openai()).collect(),
        }
    }
}

/// Translates a non-streaming Anthropic `Message` into an OpenAI chat
/// completion response, preserving the original model identifier.
impl ToOpenAI for WithModel<ant::Message> {
    type OpenAI = oai::CreateChatCompletionResponse;

    fn to_openai(self) -> oai::CreateChatCompletionResponse {
        let finish_reason = self.inner.stop_reason.to_openai();
        let (content, tool_calls) = extract_response_content(self.inner.content);

        let message = oai::ChatCompletionResponseMessage {
            role: "assistant".to_string(),
            content: if content.is_empty() { None } else { Some(content) },
            refusal: None,
            tool_calls: if tool_calls.is_empty() { None } else { Some(tool_calls) },
            annotations: None,
            function_call: None,
            audio: None,
        };

        oai::CreateChatCompletionResponse {
            id: self.inner.id,
            object: "chat.completion".to_string(),
            created: unix_now(),
            model: self.model,
            choices: vec![oai::ChatCompletionChoice {
                index: 0,
                finish_reason,
                message,
                logprobs: None,
            }],
            usage: Some(self.inner.usage.to_openai()),
            service_tier: None,
            system_fingerprint: None,
        }
    }
}

// ============================================================
// Model name translation
// ============================================================

/// Maps well-known OpenAI model identifiers to Anthropic equivalents.
/// Unrecognised identifiers are passed through unchanged.
pub fn translate_model_name(openai_model: &str) -> String {
    match openai_model {
        "gpt-4o" | "gpt-4-turbo" | "gpt-4-turbo-preview" | "gpt-4" => {
            "claude-opus-4-6".to_string()
        }
        "gpt-4o-mini" | "gpt-3.5-turbo" | "gpt-3.5-turbo-16k" => {
            "claude-haiku-4-5-20251001".to_string()
        }
        other => other.to_string(),
    }
}

// ============================================================
// Private message-building helpers
// ============================================================

/// Splits the OpenAI message list into a system prompt and conversation turns.
fn translate_messages(
    messages: Vec<oai::ChatCompletionRequestMessage>,
) -> Result<(Option<ant::SystemPrompt>, Vec<ant::InputMessage>), TranslationError> {
    let mut system_parts: Vec<String> = Vec::new();
    let mut result: Vec<ant::InputMessage> = Vec::new();
    let mut pending_tool_results: Vec<ant::InputContentBlock> = Vec::new();

    for message in messages {
        match message {
            oai::ChatCompletionRequestMessage::System(fields) => {
                flush_tool_results(&mut pending_tool_results, &mut result);
                system_parts.push(extract_text_from_user_content(fields.content));
            }
            oai::ChatCompletionRequestMessage::Developer(fields) => {
                flush_tool_results(&mut pending_tool_results, &mut result);
                system_parts.push(extract_text_from_value_parts(fields.content));
            }
            oai::ChatCompletionRequestMessage::User(fields) => {
                flush_tool_results(&mut pending_tool_results, &mut result);
                let content = translate_user_content(fields.content)?;
                result.push(ant::InputMessage { role: ant::MessageRole::User, content });
            }
            oai::ChatCompletionRequestMessage::Assistant(fields) => {
                flush_tool_results(&mut pending_tool_results, &mut result);
                let content = translate_assistant_message(fields)?;
                result.push(ant::InputMessage { role: ant::MessageRole::Assistant, content });
            }
            oai::ChatCompletionRequestMessage::Tool(fields) => {
                pending_tool_results.push(translate_tool_result(fields));
            }
            oai::ChatCompletionRequestMessage::Function(fields) => {
                pending_tool_results.push(ant::InputContentBlock::ToolResult {
                    tool_use_id: fields.name,
                    content: fields.content.map(|c| json!(c)),
                    is_error: None,
                    cache_control: None,
                });
            }
        }
    }
    flush_tool_results(&mut pending_tool_results, &mut result);

    let system = if system_parts.is_empty() {
        None
    } else {
        Some(ant::SystemPrompt::Text(system_parts.join("\n")))
    };
    Ok((system, result))
}

fn flush_tool_results(
    pending: &mut Vec<ant::InputContentBlock>,
    result: &mut Vec<ant::InputMessage>,
) {
    if pending.is_empty() {
        return;
    }
    result.push(ant::InputMessage {
        role: ant::MessageRole::User,
        content: ant::MessageContent::Blocks(std::mem::take(pending)),
    });
}

fn extract_text_from_user_content(content: oai::UserMessageContent) -> String {
    match content {
        oai::StringOrParts::Text(s) => s,
        oai::StringOrParts::Parts(parts) => parts
            .into_iter()
            .filter_map(|p| match p {
                oai::UserContentPart::Text { text } => Some(text),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(""),
    }
}

fn extract_text_from_value_parts(content: oai::StringOrParts<Value>) -> String {
    match content {
        oai::StringOrParts::Text(s) => s,
        oai::StringOrParts::Parts(parts) => parts
            .into_iter()
            .filter_map(|p| p.get("text").and_then(|v| v.as_str()).map(String::from))
            .collect::<Vec<_>>()
            .join(""),
    }
}

fn translate_user_content(
    content: oai::UserMessageContent,
) -> Result<ant::MessageContent, TranslationError> {
    match content {
        oai::StringOrParts::Text(s) => Ok(ant::MessageContent::Text(s)),
        oai::StringOrParts::Parts(parts) => {
            let blocks = parts
                .into_iter()
                .map(|p| p.to_anthropic())
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ant::MessageContent::Blocks(blocks))
        }
    }
}

fn translate_assistant_message(
    fields: oai::AssistantMessageFields,
) -> Result<ant::MessageContent, TranslationError> {
    let mut blocks: Vec<ant::InputContentBlock> = Vec::new();

    if let Some(content) = fields.content {
        match content {
            oai::StringOrParts::Text(s) if !s.is_empty() => {
                blocks.push(ant::InputContentBlock::Text {
                    text: s,
                    cache_control: None,
                    citations: None,
                });
            }
            oai::StringOrParts::Parts(parts) => {
                for part in parts {
                    let text = match part {
                        oai::AssistantContentPart::Text { text } => text,
                        oai::AssistantContentPart::Refusal { refusal } => refusal,
                    };
                    blocks.push(ant::InputContentBlock::Text {
                        text,
                        cache_control: None,
                        citations: None,
                    });
                }
            }
            _ => {}
        }
    } else if let Some(refusal) = fields.refusal {
        blocks.push(ant::InputContentBlock::Text {
            text: refusal,
            cache_control: None,
            citations: None,
        });
    }

    if let Some(tool_calls) = fields.tool_calls {
        for tc in tool_calls {
            let input: Value =
                serde_json::from_str(&tc.function.arguments).unwrap_or(Value::Null);
            blocks.push(ant::InputContentBlock::ToolUse {
                id: tc.id,
                name: tc.function.name,
                input,
                cache_control: None,
                caller: None,
            });
        }
    }

    Ok(match blocks.len() {
        0 => ant::MessageContent::Text(String::new()),
        1 => {
            if let ant::InputContentBlock::Text { text, .. } = &blocks[0] {
                ant::MessageContent::Text(text.clone())
            } else {
                ant::MessageContent::Blocks(blocks)
            }
        }
        _ => ant::MessageContent::Blocks(blocks),
    })
}

fn translate_tool_result(fields: oai::ToolMessageFields) -> ant::InputContentBlock {
    let content = match fields.content {
        oai::StringOrParts::Text(s) => Some(json!(s)),
        oai::StringOrParts::Parts(parts) => {
            let text_blocks: Vec<Value> = parts
                .into_iter()
                .filter_map(|p| match p {
                    oai::UserContentPart::Text { text } => {
                        Some(json!({ "type": "text", "text": text }))
                    }
                    _ => None,
                })
                .collect();
            if text_blocks.is_empty() { None } else { Some(json!(text_blocks)) }
        }
    };
    ant::InputContentBlock::ToolResult {
        tool_use_id: fields.tool_call_id,
        content,
        is_error: None,
        cache_control: None,
    }
}

fn extract_response_content(blocks: Vec<ant::ContentBlock>) -> (String, Vec<oai::ToolCall>) {
    let mut text_parts: Vec<String> = Vec::new();
    let mut tool_calls: Vec<oai::ToolCall> = Vec::new();

    for block in blocks {
        match block {
            ant::ContentBlock::Text { text, .. } => text_parts.push(text),
            ant::ContentBlock::ToolUse { id, name, input, .. } => {
                tool_calls.push(oai::ToolCall {
                    id,
                    kind: "function".to_string(),
                    function: oai::ToolCallFunction { name, arguments: input.to_string() },
                });
            }
            _ => {}
        }
    }
    (text_parts.join(""), tool_calls)
}

/// Tool-choice needs the `disable_parallel` flag that lives on the surrounding
/// request, so it cannot be a plain `ToAnthropic` impl — kept as a private fn.
fn tool_choice_to_anthropic(
    tc: oai::ToolChoiceOption,
    disable_parallel: Option<bool>,
) -> ant::ToolChoice {
    match tc {
        oai::ToolChoiceOption::Mode(oai::ToolChoiceMode::None) => ant::ToolChoice::None,
        oai::ToolChoiceOption::Mode(oai::ToolChoiceMode::Auto) => {
            ant::ToolChoice::Auto { disable_parallel_tool_use: disable_parallel }
        }
        oai::ToolChoiceOption::Mode(oai::ToolChoiceMode::Required) => {
            ant::ToolChoice::Any { disable_parallel_tool_use: disable_parallel }
        }
        oai::ToolChoiceOption::Named(named) => ant::ToolChoice::Tool {
            name: named.function.name,
            disable_parallel_tool_use: disable_parallel,
        },
    }
}

fn translate_reasoning_effort(effort: &str) -> ant::ThinkingConfig {
    match effort {
        "low" => ant::ThinkingConfig::Enabled { budget_tokens: 1_024, display: None },
        "medium" => ant::ThinkingConfig::Enabled { budget_tokens: 8_000, display: None },
        "high" => ant::ThinkingConfig::Enabled { budget_tokens: 32_000, display: None },
        _ => ant::ThinkingConfig::Disabled,
    }
}

// ============================================================
// Data URI parsing
// ============================================================

/// Parses `data:<media_type>[;base64],<data>` into `(media_type, data)`.
fn parse_data_uri(url: &str) -> Option<(String, String)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let media_type = meta.strip_suffix(";base64").unwrap_or(meta).to_string();
    Some((media_type, data.to_string()))
}

// ============================================================
// Timestamp helpers
// ============================================================

/// Parses an ISO 8601 string to a Unix timestamp (seconds); returns 0 on error.
pub fn parse_iso8601_to_unix(s: &str) -> i64 {
    s.parse::<chrono::DateTime<chrono::Utc>>()
        .map(|dt| dt.timestamp())
        .unwrap_or(0)
}

fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

// ============================================================
// AnthropicProxy
// ============================================================

/// Combines the typed Anthropic API client with request/response translation.
///
/// Each method accepts an OpenAI request type, converts it with [`ToAnthropic`],
/// calls the Anthropic backend via [`AnthropicOperations<Anthropic>`], and
/// converts the result back with [`ToOpenAI`].
pub struct AnthropicProxy {
    client: AnthropicClient,
}

impl AnthropicProxy {
    pub fn new(http: reqwest::Client, cfg: &BackendConfig) -> Self {
        Self { client: AnthropicClient::new(http, cfg) }
    }

    /// Handle a full chat-completion round-trip against the Anthropic backend,
    /// returning an axum [`Response`] directly.
    ///
    /// Both streaming (`stream: true`) and non-streaming requests are handled:
    /// the caller does not need to inspect `req.stream`.
    pub async fn chat_completion_response(
        &self,
        req: oai::CreateChatCompletionRequest,
    ) -> Result<axum::response::Response, AnthropicProxyError> {
        use axum::{Json, response::IntoResponse};
        let stream = req.stream.unwrap_or(false);
        let (http_resp, original_model) = self.chat_completion(req).await?;
        if stream {
            Ok(Self::sse_stream(http_resp, original_model))
        } else {
            let ant_msg: ant::Message = http_resp
                .json()
                .await
                .map_err(AnthropicError::Http)
                .map_err(AnthropicProxyError::Api)?;
            Ok(Json(WithModel::new(ant_msg, original_model).to_openai()).into_response())
        }
    }

    /// Convert a raw Anthropic SSE response into an axum SSE response carrying
    /// OpenAI-format `chat.completion.chunk` events.
    ///
    /// Spawns a tokio task that reads Anthropic SSE frames, translates each
    /// event with [`StreamTranslator`], and forwards the results over a channel.
    pub fn sse_stream(
        http_resp: reqwest::Response,
        original_model: String,
    ) -> axum::response::Response {
        use axum::response::{IntoResponse, sse::{Event, Sse}};
        use futures_util::StreamExt;
        use tokio::sync::mpsc;
        use tokio_stream::wrappers::ReceiverStream;
        use tracing::{error, warn};

        let (tx, rx) = mpsc::channel::<Result<Event, std::convert::Infallible>>(64);

        tokio::spawn(async move {
            let mut byte_buf = String::new();
            let id = format!(
                "chatcmpl-{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            );
            let mut translator = StreamTranslator::new(id, original_model);
            let mut byte_stream = http_resp.bytes_stream();

            while let Some(chunk) = byte_stream.next().await {
                let bytes = match chunk {
                    Ok(b) => b,
                    Err(e) => {
                        error!("anthropic stream read error: {e}");
                        break;
                    }
                };
                byte_buf.push_str(&String::from_utf8_lossy(&bytes));

                loop {
                    let Some(sep) = byte_buf.find("\n\n") else { break };
                    let raw = byte_buf[..sep].to_string();
                    byte_buf = byte_buf[sep + 2..].to_string();

                    let data = raw
                        .lines()
                        .find_map(|l| l.strip_prefix("data: "))
                        .unwrap_or("");

                    if data.is_empty() || data == "[DONE]" {
                        continue;
                    }

                    let value: serde_json::Value = match serde_json::from_str(data) {
                        Ok(v) => v,
                        Err(e) => {
                            warn!("failed to parse SSE data as JSON: {e}");
                            continue;
                        }
                    };

                    let event: ant::MessageStreamEvent =
                        match serde_json::from_value(value) {
                            Ok(e) => e,
                            Err(_) => continue,
                        };

                    let serialized: Vec<String> =
                        match translator.translate_event(event) {
                            StreamChunks::None => vec![],
                            StreamChunks::One(c) => {
                                serde_json::to_string(&c).ok().into_iter().collect()
                            }
                            StreamChunks::Two(a, b) => [
                                serde_json::to_string(&a).ok(),
                                serde_json::to_string(&b).ok(),
                            ]
                            .into_iter()
                            .flatten()
                            .collect(),
                        };

                    for data in serialized {
                        if tx.send(Ok(Event::default().data(data))).await.is_err() {
                            return; // client disconnected
                        }
                    }
                }
            }

            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
        });

        Sse::new(ReceiverStream::new(rx)).into_response()
    }

    /// Translate and forward a chat completion request to Anthropic.
    ///
    /// Returns the raw Anthropic response (which may be a streaming SSE body)
    /// together with the original OpenAI model string so callers can echo it
    /// back.
    pub async fn chat_completion(
        &self,
        req: oai::CreateChatCompletionRequest,
    ) -> Result<(reqwest::Response, String), AnthropicProxyError> {
        let original_model = req.model.clone();
        let ant_req = req.to_anthropic()?;
        let resp = self.client.create_message(&ant_req).await?;
        Ok((resp, original_model))
    }

    /// Count the input tokens for an OpenAI-style chat request against Anthropic.
    pub async fn count_tokens(
        &self,
        req: &oai::CreateChatCompletionRequest,
    ) -> Result<ant::CountMessageTokensResponse, AnthropicProxyError> {
        // Build a minimal count-tokens request from the chat completion fields.
        let model = translate_model_name(&req.model);
        let (system, messages) = translate_messages(req.messages.clone())?;
        let tools = req
            .tools
            .as_ref()
            .map(|tools| {
                tools.iter().cloned().map(|t| t.to_anthropic()).collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        let thinking =
            req.reasoning_effort.as_deref().map(translate_reasoning_effort);

        let count_req = ant::CountMessageTokensParams {
            model,
            messages,
            system,
            thinking,
            tools,
            tool_choice: None,
            output_config: None,
            cache_control: None,
        };
        Ok(self.client.count_message_tokens(&count_req).await?)
    }

    /// List Anthropic models and return them in OpenAI format.
    pub async fn list_models(&self) -> Result<oai::ListModelsResponse, AnthropicProxyError> {
        let resp = self.client.list_models(&[]).await?;
        Ok(resp.to_openai())
    }

    // ── Message batch pass-throughs ────────────────────────────────────────
    //
    // These accept / return native Anthropic types because the batch endpoints
    // have no direct OpenAI equivalent — proxy.rs handles the OpenAI↔Anthropic
    // mapping at the batch level (input file, output file, status fields).

    /// Create a message batch on Anthropic.
    pub async fn create_message_batch(
        &self,
        params: &ant::CreateMessageBatchParams,
    ) -> Result<ant::MessageBatch, AnthropicProxyError> {
        Ok(self.client.create_message_batch(params).await?)
    }

    /// Retrieve a message batch by ID.
    pub async fn retrieve_message_batch(
        &self,
        batch_id: &str,
    ) -> Result<ant::MessageBatch, AnthropicProxyError> {
        Ok(self.client.retrieve_message_batch(batch_id).await?)
    }

    /// Cancel a message batch.
    pub async fn cancel_message_batch(
        &self,
        batch_id: &str,
    ) -> Result<ant::MessageBatch, AnthropicProxyError> {
        Ok(self.client.cancel_message_batch(batch_id).await?)
    }

    /// Stream the NDJSON results of a completed message batch.
    pub async fn get_message_batch_results(
        &self,
        batch_id: &str,
    ) -> Result<reqwest::Response, AnthropicProxyError> {
        Ok(self.client.get_message_batch_results(batch_id).await?)
    }

    /// List all message batches.
    pub async fn list_message_batches(
        &self,
        query: &[(&str, &str)],
    ) -> Result<ant::ListMessageBatchesResponse, AnthropicProxyError> {
        Ok(self.client.list_message_batches(query).await?)
    }

    /// Delete a message batch.
    pub async fn delete_message_batch(
        &self,
        batch_id: &str,
    ) -> Result<ant::DeleteMessageBatchResponse, AnthropicProxyError> {
        Ok(self.client.delete_message_batch(batch_id).await?)
    }
}

// ============================================================
// Backward-compatible free functions
// ============================================================
// These delegate to trait impls so that callers compiled against the old API
// continue to work without modification.
#[allow(dead_code)]

/// See [`ToAnthropic`] impl on [`oai::CreateChatCompletionRequest`].
pub fn translate_request(
    req: oai::CreateChatCompletionRequest,
) -> Result<ant::CreateMessageParams, TranslationError> {
    req.to_anthropic()
}

/// See [`ToOpenAI`] impl on [`WithModel<ant::Message>`].
pub fn translate_response(
    resp: ant::Message,
    original_model: &str,
) -> oai::CreateChatCompletionResponse {
    WithModel::new(resp, original_model).to_openai()
}

/// See [`ToOpenAI`] impl on [`ant::ErrorResponse`].
pub fn translate_error(err: ant::ErrorResponse) -> oai::ErrorResponse {
    err.to_openai()
}

/// See [`ToOpenAI`] impl on [`ant::ListModelsResponse`].
pub fn translate_models_list(resp: ant::ListModelsResponse) -> oai::ListModelsResponse {
    resp.to_openai()
}

// ============================================================
// Streaming translation
// ============================================================

/// Produced by [`StreamTranslator::translate_event`].
pub enum StreamChunks {
    None,
    One(oai::CreateChatCompletionStreamResponse),
    Two(
        oai::CreateChatCompletionStreamResponse,
        oai::CreateChatCompletionStreamResponse,
    ),
}

/// Stateful translator for a single Anthropic streaming response.
pub struct StreamTranslator {
    id: String,
    model: String,
    created: i64,
    block_to_tool_index: HashMap<i64, u32>,
    next_tool_index: u32,
}

impl StreamTranslator {
    pub fn new(id: String, model: String) -> Self {
        Self {
            id,
            model,
            created: unix_now(),
            block_to_tool_index: HashMap::new(),
            next_tool_index: 0,
        }
    }

    fn make_chunk(
        &self,
        delta: oai::ChatCompletionStreamResponseDelta,
        finish_reason: Option<oai::FinishReason>,
    ) -> oai::CreateChatCompletionStreamResponse {
        oai::CreateChatCompletionStreamResponse {
            id: self.id.clone(),
            object: "chat.completion.chunk".to_string(),
            created: self.created,
            model: self.model.clone(),
            choices: vec![oai::ChatCompletionStreamChoice {
                index: 0,
                delta,
                finish_reason,
                logprobs: None,
            }],
            usage: None,
            service_tier: None,
            system_fingerprint: None,
        }
    }

    fn empty_delta() -> oai::ChatCompletionStreamResponseDelta {
        oai::ChatCompletionStreamResponseDelta {
            role: None,
            content: None,
            refusal: None,
            tool_calls: None,
            function_call: None,
        }
    }

    /// Translate one Anthropic stream event into zero, one, or two OpenAI chunks.
    pub fn translate_event(&mut self, event: ant::MessageStreamEvent) -> StreamChunks {
        match event {
            ant::MessageStreamEvent::MessageStart { .. } => StreamChunks::One(self.make_chunk(
                oai::ChatCompletionStreamResponseDelta {
                    role: Some("assistant".to_string()),
                    ..Self::empty_delta()
                },
                None,
            )),

            ant::MessageStreamEvent::ContentBlockStart { index, content_block } => {
                match content_block {
                    ant::ContentBlock::Text { .. } => StreamChunks::One(self.make_chunk(
                        oai::ChatCompletionStreamResponseDelta {
                            content: Some(String::new()),
                            ..Self::empty_delta()
                        },
                        None,
                    )),
                    ant::ContentBlock::ToolUse { id, name, .. } => {
                        let tool_index = self.next_tool_index;
                        self.block_to_tool_index.insert(index, tool_index);
                        self.next_tool_index += 1;

                        StreamChunks::One(self.make_chunk(
                            oai::ChatCompletionStreamResponseDelta {
                                tool_calls: Some(vec![oai::ToolCallChunk {
                                    index: tool_index,
                                    id: Some(id),
                                    kind: Some("function".to_string()),
                                    function: Some(oai::ToolCallChunkFunction {
                                        name: Some(name),
                                        arguments: Some(String::new()),
                                    }),
                                }]),
                                ..Self::empty_delta()
                            },
                            None,
                        ))
                    }
                    _ => StreamChunks::None,
                }
            }

            ant::MessageStreamEvent::ContentBlockDelta { index, delta } => match delta {
                ant::ContentBlockDelta::Text { text } => StreamChunks::One(self.make_chunk(
                    oai::ChatCompletionStreamResponseDelta {
                        content: Some(text),
                        ..Self::empty_delta()
                    },
                    None,
                )),
                ant::ContentBlockDelta::InputJson { partial_json } => {
                    if let Some(&tool_index) = self.block_to_tool_index.get(&index) {
                        StreamChunks::One(self.make_chunk(
                            oai::ChatCompletionStreamResponseDelta {
                                tool_calls: Some(vec![oai::ToolCallChunk {
                                    index: tool_index,
                                    id: None,
                                    kind: None,
                                    function: Some(oai::ToolCallChunkFunction {
                                        name: None,
                                        arguments: Some(partial_json),
                                    }),
                                }]),
                                ..Self::empty_delta()
                            },
                            None,
                        ))
                    } else {
                        StreamChunks::None
                    }
                }
                _ => StreamChunks::None,
            },

            ant::MessageStreamEvent::ContentBlockStop { .. } => StreamChunks::None,

            ant::MessageStreamEvent::MessageDelta { delta, usage } => {
                let finish_reason = delta.stop_reason.to_openai();
                let finish_chunk = self.make_chunk(Self::empty_delta(), Some(finish_reason));

                let mut usage_chunk = self.make_chunk(Self::empty_delta(), None);
                usage_chunk.choices.clear();
                usage_chunk.usage = Some(oai::CompletionUsage {
                    prompt_tokens: usage.input_tokens.unwrap_or(0) as u32,
                    completion_tokens: usage.output_tokens as u32,
                    total_tokens: (usage.input_tokens.unwrap_or(0) + usage.output_tokens) as u32,
                    completion_tokens_details: None,
                    prompt_tokens_details: None,
                });

                StreamChunks::Two(finish_chunk, usage_chunk)
            }

            ant::MessageStreamEvent::MessageStop => StreamChunks::None,
        }
    }
}

// ============================================================
// Batch translation
// ============================================================

/// Wire format for a single line in an OpenAI batch input JSONL file.
#[derive(serde::Deserialize)]
struct BatchInputItem {
    custom_id: String,
    url: String,
    body: oai::CreateChatCompletionRequest,
}

/// Parses an OpenAI batch input JSONL file and translates each request into
/// an Anthropic `CreateMessageBatchParams`.
pub fn translate_batch_input(
    file_content: &[u8],
    endpoint: &str,
) -> Result<ant::CreateMessageBatchParams, TranslationError> {
    if endpoint != "/v1/chat/completions" {
        return Err(TranslationError::UnsupportedFeature(format!(
            "batch endpoint '{endpoint}' is not supported; only /v1/chat/completions is accepted"
        )));
    }

    let text = std::str::from_utf8(file_content).map_err(|_| {
        TranslationError::UnsupportedFeature("batch input file is not valid UTF-8".to_string())
    })?;

    let mut requests = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let item: BatchInputItem = serde_json::from_str(line).map_err(|e| {
            TranslationError::UnsupportedFeature(format!(
                "batch input line {}: invalid JSON: {e}",
                i + 1
            ))
        })?;
        if item.url.trim_end_matches('/') != "/v1/chat/completions" {
            return Err(TranslationError::UnsupportedFeature(format!(
                "batch input line {}: unsupported URL '{}'; only /v1/chat/completions is accepted",
                i + 1,
                item.url
            )));
        }
        let params = item.body.to_anthropic()?;
        requests.push(ant::MessageBatchIndividualRequestParams {
            custom_id: item.custom_id,
            params,
        });
    }

    Ok(ant::CreateMessageBatchParams { requests })
}

fn determine_batch_status(
    processing_status: &str,
    counts: &ant::RequestCounts,
) -> oai::BatchStatus {
    match processing_status {
        "in_progress" => oai::BatchStatus::InProgress,
        "canceling" => oai::BatchStatus::Cancelling,
        "ended" => {
            if counts.expired > 0 {
                oai::BatchStatus::Expired
            } else if counts.canceled > 0 && counts.succeeded == 0 {
                oai::BatchStatus::Cancelled
            } else if counts.errored > 0 && counts.succeeded == 0 && counts.processing == 0 {
                oai::BatchStatus::Failed
            } else {
                oai::BatchStatus::Completed
            }
        }
        _ => oai::BatchStatus::InProgress,
    }
}

/// Translates an Anthropic `MessageBatch` into an OpenAI `Batch`.
pub fn translate_anthropic_batch(
    ant_batch: ant::MessageBatch,
    input_file_id: String,
    endpoint: String,
    completion_window: String,
    output_file_id: Option<String>,
    error_file_id: Option<String>,
) -> oai::Batch {
    let status = determine_batch_status(&ant_batch.processing_status, &ant_batch.request_counts);

    let created_at = parse_iso8601_to_unix(&ant_batch.created_at);
    let expires_at = Some(parse_iso8601_to_unix(&ant_batch.expires_at));
    let ended_at = ant_batch.ended_at.as_deref().map(parse_iso8601_to_unix);
    let cancelling_at = ant_batch.cancel_initiated_at.as_deref().map(parse_iso8601_to_unix);

    let (completed_at, failed_at, expired_at, cancelled_at) = match &status {
        oai::BatchStatus::Completed => (ended_at, None, None, None),
        oai::BatchStatus::Failed => (None, ended_at, None, None),
        oai::BatchStatus::Expired => (None, None, ended_at, None),
        oai::BatchStatus::Cancelled => (None, None, None, ended_at),
        _ => (None, None, None, None),
    };

    let total = ant_batch.request_counts.canceled
        + ant_batch.request_counts.errored
        + ant_batch.request_counts.expired
        + ant_batch.request_counts.processing
        + ant_batch.request_counts.succeeded;

    oai::Batch {
        id: ant_batch.id,
        object: "batch".to_string(),
        endpoint,
        model: None,
        errors: None,
        input_file_id,
        completion_window,
        status,
        output_file_id,
        error_file_id,
        created_at,
        in_progress_at: None,
        expires_at,
        finalizing_at: None,
        completed_at,
        failed_at,
        expired_at,
        cancelling_at,
        cancelled_at,
        request_counts: Some(oai::BatchRequestCounts {
            total: total as u32,
            completed: ant_batch.request_counts.succeeded as u32,
            failed: ant_batch.request_counts.errored as u32,
        }),
        usage: None,
        metadata: None,
    }
}

/// Translates one Anthropic batch result line into an OpenAI-compatible JSONL string.
pub fn translate_batch_result_line(resp: ant::MessageBatchIndividualResponse) -> String {
    let id = format!("batch_result_{}", resp.custom_id);
    let v = match resp.result {
        ant::BatchResult::Succeeded { message } => {
            let model = message.model.clone();
            let oai_resp = WithModel::new(*message, model).to_openai();
            json!({
                "id": id,
                "custom_id": resp.custom_id,
                "response": {
                    "status_code": 200,
                    "request_id": oai_resp.id,
                    "body": oai_resp,
                },
                "error": null,
            })
        }
        ant::BatchResult::Errored { error } => {
            let oai_err = error.to_openai();
            json!({
                "id": id,
                "custom_id": resp.custom_id,
                "response": null,
                "error": { "code": oai_err.error.kind, "message": oai_err.error.message },
            })
        }
        ant::BatchResult::Canceled => json!({
            "id": id,
            "custom_id": resp.custom_id,
            "response": null,
            "error": { "code": "canceled", "message": "Request was canceled." },
        }),
        ant::BatchResult::Expired => json!({
            "id": id,
            "custom_id": resp.custom_id,
            "response": null,
            "error": { "code": "expired", "message": "Request expired." },
        }),
    };
    v.to_string()
}

// ============================================================
// Tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::anthropic as ant;
    use crate::models::openai as oai;
    use serde_json::json;

    fn minimal_usage() -> ant::Usage {
        ant::Usage {
            input_tokens: 10,
            output_tokens: 20,
            cache_creation_input_tokens: None,
            cache_read_input_tokens: None,
            cache_creation: None,
            server_tool_use: None,
            service_tier: None,
            inference_geo: None,
        }
    }

    fn minimal_message(content: Vec<ant::ContentBlock>) -> ant::Message {
        ant::Message {
            id: "msg_test".to_string(),
            r#type: "message".to_string(),
            role: "assistant".to_string(),
            content,
            model: "claude-opus-4-6".to_string(),
            stop_reason: Some(ant::StopReason::EndTurn),
            stop_sequence: None,
            usage: minimal_usage(),
            stop_details: None,
            container: None,
        }
    }

    // ── ToAnthropic: StopConfiguration ──────────────────────────────────────

    #[test]
    fn stop_single_to_anthropic() {
        let v = oai::StopConfiguration::Single("STOP".into());
        assert_eq!(v.to_anthropic().unwrap(), vec!["STOP".to_string()]);
    }

    #[test]
    fn stop_multiple_to_anthropic() {
        let v = oai::StopConfiguration::Multiple(vec!["A".into(), "B".into()]);
        assert_eq!(v.to_anthropic().unwrap(), vec!["A".to_string(), "B".to_string()]);
    }

    // ── ToAnthropic: ServiceTier ─────────────────────────────────────────────

    #[test]
    fn service_tier_auto_to_anthropic() {
        assert_eq!(oai::ServiceTier::Auto.to_anthropic().unwrap(), "auto");
    }

    #[test]
    fn service_tier_flex_to_anthropic() {
        assert_eq!(oai::ServiceTier::Flex.to_anthropic().unwrap(), "flex");
    }

    // ── ToAnthropic: ChatCompletionTool ──────────────────────────────────────

    #[test]
    fn chat_completion_tool_to_anthropic() {
        let tool = oai::ChatCompletionTool {
            kind: "function".into(),
            function: oai::FunctionObject {
                name: "get_weather".into(),
                description: Some("Get weather".into()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                })),
                strict: None,
            },
        };
        let ant_tool = tool.to_anthropic().unwrap();
        assert_eq!(ant_tool["name"], "get_weather");
        assert_eq!(ant_tool["description"], "Get weather");
        assert_eq!(ant_tool["input_schema"]["type"], "object");
    }

    // ── ToAnthropic: ResponseFormat ──────────────────────────────────────────

    #[test]
    fn response_format_text_to_anthropic() {
        assert!(oai::ResponseFormat::Text.to_anthropic().unwrap().is_none());
    }

    #[test]
    fn response_format_json_object_to_anthropic() {
        assert!(oai::ResponseFormat::JsonObject.to_anthropic().unwrap().is_none());
    }

    #[test]
    fn response_format_json_schema_to_anthropic() {
        let rf = oai::ResponseFormat::JsonSchema {
            json_schema: oai::JsonSchemaConfig {
                name: "schema".into(),
                description: None,
                schema: Some(json!({ "type": "object" })),
                strict: None,
            },
        };
        let config = rf.to_anthropic().unwrap().unwrap();
        assert!(config.format.is_some());
        assert_eq!(config.format.unwrap().r#type, "json_schema");
    }

    // ── ToAnthropic: UserContentPart ─────────────────────────────────────────

    #[test]
    fn user_content_text_to_anthropic() {
        let part = oai::UserContentPart::Text { text: "hello".into() };
        let block = part.to_anthropic().unwrap();
        assert!(matches!(block, ant::InputContentBlock::Text { text, .. } if text == "hello"));
    }

    #[test]
    fn user_content_image_url_to_anthropic() {
        let part = oai::UserContentPart::Image {
            image_url: oai::ImageUrl { url: "https://example.com/img.png".into(), detail: None },
        };
        let block = part.to_anthropic().unwrap();
        assert!(matches!(
            block,
            ant::InputContentBlock::Image {
                source: ant::ImageSource::Url { .. },
                ..
            }
        ));
    }

    #[test]
    fn user_content_data_uri_image_to_anthropic() {
        let part = oai::UserContentPart::Image {
            image_url: oai::ImageUrl {
                url: "data:image/png;base64,abc123".into(),
                detail: None,
            },
        };
        let block = part.to_anthropic().unwrap();
        assert!(matches!(
            block,
            ant::InputContentBlock::Image {
                source: ant::ImageSource::Base64 { .. },
                ..
            }
        ));
    }

    #[test]
    fn user_content_audio_to_anthropic_fails() {
        let part = oai::UserContentPart::Audio {
            input_audio: oai::InputAudio { data: "x".into(), format: oai::InputAudioFormat::Wav },
        };
        assert!(matches!(
            part.to_anthropic(),
            Err(TranslationError::UnsupportedFeature(_))
        ));
    }

    // ── ToOpenAI: StopReason ─────────────────────────────────────────────────

    #[test]
    fn stop_reason_end_turn_to_openai() {
        assert_eq!(ant::StopReason::EndTurn.to_openai(), oai::FinishReason::Stop);
    }

    #[test]
    fn stop_reason_max_tokens_to_openai() {
        assert_eq!(ant::StopReason::MaxTokens.to_openai(), oai::FinishReason::Length);
    }

    #[test]
    fn stop_reason_tool_use_to_openai() {
        assert_eq!(ant::StopReason::ToolUse.to_openai(), oai::FinishReason::ToolCalls);
    }

    #[test]
    fn stop_reason_none_to_openai() {
        assert_eq!(None::<ant::StopReason>.to_openai(), oai::FinishReason::Stop);
    }

    // ── ToOpenAI: Usage ──────────────────────────────────────────────────────

    #[test]
    fn usage_to_openai() {
        let usage = minimal_usage();
        let oai_usage = usage.to_openai();
        assert_eq!(oai_usage.prompt_tokens, 10);
        assert_eq!(oai_usage.completion_tokens, 20);
        assert_eq!(oai_usage.total_tokens, 30);
        assert!(oai_usage.prompt_tokens_details.is_none());
    }

    #[test]
    fn usage_with_cache_to_openai() {
        let usage = ant::Usage {
            input_tokens: 100,
            output_tokens: 50,
            cache_read_input_tokens: Some(30),
            cache_creation_input_tokens: None,
            cache_creation: None,
            server_tool_use: None,
            service_tier: None,
            inference_geo: None,
        };
        let oai_usage = usage.to_openai();
        assert_eq!(oai_usage.prompt_tokens_details.unwrap().cached_tokens, 30);
    }

    // ── ToOpenAI: ErrorResponse ──────────────────────────────────────────────

    #[test]
    fn error_invalid_request_to_openai() {
        let err = ant::ErrorResponse {
            error: ant::ErrorDetail::InvalidRequest { message: "bad param".into() },
            request_id: None,
            r#type: None,
        };
        let oai_err = err.to_openai();
        assert_eq!(oai_err.error.kind, "invalid_request_error");
        assert_eq!(oai_err.error.message, "bad param");
    }

    #[test]
    fn error_overloaded_to_openai() {
        let err = ant::ErrorResponse {
            error: ant::ErrorDetail::Overloaded { message: "overloaded".into() },
            request_id: None,
            r#type: None,
        };
        let oai_err = err.to_openai();
        assert_eq!(oai_err.error.kind, "server_error");
    }

    // ── ToOpenAI: ModelInfo ──────────────────────────────────────────────────

    #[test]
    fn model_info_to_openai() {
        let info = ant::ModelInfo {
            id: "claude-opus-4-6".into(),
            display_name: "Claude Opus".into(),
            created_at: "2024-01-01T00:00:00Z".into(),
            r#type: "model".into(),
            capabilities: None,
            max_input_tokens: None,
            max_tokens: None,
        };
        let model = info.to_openai();
        assert_eq!(model.id, "claude-opus-4-6");
        assert_eq!(model.owned_by, "anthropic");
    }

    // ── ToOpenAI: ListModelsResponse ─────────────────────────────────────────

    #[test]
    fn list_models_response_to_openai() {
        let resp = ant::ListModelsResponse {
            data: vec![ant::ModelInfo {
                id: "claude-haiku-4-5-20251001".into(),
                display_name: "Claude Haiku".into(),
                created_at: "2024-06-01T00:00:00Z".into(),
                r#type: "model".into(),
                capabilities: None,
                max_input_tokens: None,
                max_tokens: None,
            }],
            first_id: None,
            last_id: None,
            has_more: false,
        };
        let oai_resp = resp.to_openai();
        assert_eq!(oai_resp.object, "list");
        assert_eq!(oai_resp.data.len(), 1);
        assert_eq!(oai_resp.data[0].id, "claude-haiku-4-5-20251001");
    }

    // ── ToOpenAI: WithModel<ant::Message> ────────────────────────────────────

    #[test]
    fn message_text_to_openai() {
        let msg = minimal_message(vec![ant::ContentBlock::Text {
            text: "Hello!".into(),
            citations: None,
        }]);
        let resp = WithModel::new(msg, "gpt-4o").to_openai();
        assert_eq!(resp.model, "gpt-4o");
        assert_eq!(resp.choices[0].message.content.as_deref(), Some("Hello!"));
        assert_eq!(resp.choices[0].finish_reason, oai::FinishReason::Stop);
    }

    #[test]
    fn message_tool_use_to_openai() {
        let msg = minimal_message(vec![ant::ContentBlock::ToolUse {
            id: "call_1".into(),
            name: "search".into(),
            input: json!({ "q": "rust" }),
            caller: ant::Caller::Direct,
        }]);
        let resp = WithModel::new(msg, "gpt-4o").to_openai();
        let tool_calls = resp.choices[0].message.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "search");
    }

    // ── ToAnthropic: CreateChatCompletionRequest ──────────────────────────────

    #[test]
    fn chat_completion_request_to_anthropic_basic() {
        let req = oai::CreateChatCompletionRequest {
            model: "gpt-4o".into(),
            messages: vec![oai::ChatCompletionRequestMessage::User(
                oai::UserMessageFields {
                    content: oai::StringOrParts::Text("hi".into()),
                    name: None,
                },
            )],
            max_completion_tokens: Some(100),
            temperature: Some(0.7),
            stream: None,
            top_p: None,
            n: None,
            stop: None,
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
            stream_options: None,
        };
        let ant_req = req.to_anthropic().unwrap();
        assert_eq!(ant_req.model, "claude-opus-4-6");
        assert_eq!(ant_req.max_tokens, 100);
        assert_eq!(ant_req.temperature, Some(0.7));
        assert_eq!(ant_req.messages.len(), 1);
    }

    #[test]
    fn chat_completion_with_stop_to_anthropic() {
        let req = oai::CreateChatCompletionRequest {
            model: "gpt-4o-mini".into(),
            messages: vec![oai::ChatCompletionRequestMessage::User(
                oai::UserMessageFields {
                    content: oai::StringOrParts::Text("hi".into()),
                    name: None,
                },
            )],
            stop: Some(oai::StopConfiguration::Multiple(vec!["END".into()])),
            max_completion_tokens: None,
            temperature: None,
            stream: None,
            top_p: None,
            n: None,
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
            stream_options: None,
        };
        let ant_req = req.to_anthropic().unwrap();
        assert_eq!(ant_req.model, "claude-haiku-4-5-20251001");
        assert_eq!(ant_req.stop_sequences, Some(vec!["END".to_string()]));
    }

    // ── Legacy free-function wrappers ────────────────────────────────────────

    #[test]
    fn translate_error_wrapper() {
        let err = ant::ErrorResponse {
            error: ant::ErrorDetail::RateLimit { message: "slow down".into() },
            request_id: None,
            r#type: None,
        };
        let oai_err = translate_error(err);
        assert_eq!(oai_err.error.kind, "rate_limit_error");
    }

    #[test]
    fn translate_models_list_wrapper() {
        let resp = ant::ListModelsResponse {
            data: vec![],
            first_id: None,
            last_id: None,
            has_more: false,
        };
        let oai = translate_models_list(resp);
        assert_eq!(oai.object, "list");
        assert!(oai.data.is_empty());
    }

    #[test]
    fn translate_response_wrapper() {
        let msg = minimal_message(vec![ant::ContentBlock::Text {
            text: "pong".into(),
            citations: None,
        }]);
        let resp = translate_response(msg, "gpt-4o");
        assert_eq!(resp.model, "gpt-4o");
        assert_eq!(resp.choices[0].message.content.as_deref(), Some("pong"));
    }

    // ── Data URI ─────────────────────────────────────────────────────────────

    #[test]
    fn parse_data_uri_valid() {
        let (mt, data) = parse_data_uri("data:image/png;base64,abc123").unwrap();
        assert_eq!(mt, "image/png");
        assert_eq!(data, "abc123");
    }

    #[test]
    fn parse_data_uri_no_base64_suffix() {
        let (mt, data) = parse_data_uri("data:text/plain,hello").unwrap();
        assert_eq!(mt, "text/plain");
        assert_eq!(data, "hello");
    }

    #[test]
    fn parse_data_uri_invalid() {
        assert!(parse_data_uri("https://example.com").is_none());
    }

    // ── Model name translation ───────────────────────────────────────────────

    #[test]
    fn translate_model_gpt4o() {
        assert_eq!(translate_model_name("gpt-4o"), "claude-opus-4-6");
    }

    #[test]
    fn translate_model_gpt4o_mini() {
        assert_eq!(translate_model_name("gpt-4o-mini"), "claude-haiku-4-5-20251001");
    }

    #[test]
    fn translate_model_passthrough() {
        assert_eq!(translate_model_name("claude-sonnet-4-6"), "claude-sonnet-4-6");
    }

    // ── Batch status ─────────────────────────────────────────────────────────

    #[test]
    fn batch_status_in_progress() {
        let counts = ant::RequestCounts {
            canceled: 0,
            errored: 0,
            expired: 0,
            processing: 5,
            succeeded: 0,
        };
        assert_eq!(
            determine_batch_status("in_progress", &counts),
            oai::BatchStatus::InProgress
        );
    }

    #[test]
    fn batch_status_completed() {
        let counts = ant::RequestCounts {
            canceled: 0,
            errored: 0,
            expired: 0,
            processing: 0,
            succeeded: 10,
        };
        assert_eq!(
            determine_batch_status("ended", &counts),
            oai::BatchStatus::Completed
        );
    }

    #[test]
    fn batch_status_expired() {
        let counts = ant::RequestCounts {
            canceled: 0,
            errored: 0,
            expired: 3,
            processing: 0,
            succeeded: 0,
        };
        assert_eq!(
            determine_batch_status("ended", &counts),
            oai::BatchStatus::Expired
        );
    }
}
