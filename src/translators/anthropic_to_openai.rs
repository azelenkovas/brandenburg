#![allow(dead_code)]
//! Translates between the Anthropic Messages API and the OpenAI Chat Completions API
//! (Anthropic-client-facing direction) and exposes an [`OpenAIProxy`] that combines
//! translation with the typed OpenAI client from [`crate::operations::openai`].
//!
//! # Structure
//!
//! - **`translate_ant_params`** — convert an Anthropic [`ant::CreateMessageParams`] into
//!   an OpenAI [`oai::CreateChatCompletionRequest`].
//! - **`translate_oai_response`** — convert an OpenAI [`oai::CreateChatCompletionResponse`]
//!   back into an Anthropic [`ant::Message`].
//! - **`translate_oai_models`** — convert an OpenAI [`oai::ListModelsResponse`] into an
//!   Anthropic [`ant::ListModelsResponse`].
//! - **[`OaiToAntStreamTranslator`]** — stateful translator for OpenAI SSE → Anthropic SSE.
//! - **[`OpenAIProxy`]** — wraps [`OpenAiClient`] and exposes one async method per proxied
//!   Anthropic operation, handling translation in both directions.

use serde_json::{Value, json};
use tracing::warn;

use crate::config::BackendConfig;
use crate::models::anthropic as ant;
use crate::models::openai as oai;
use crate::operations::openai::{OpenAiClient, OpenAiError};
use crate::operations::Operations;
use crate::translators::openai_to_anthropic::TranslationError;

// ============================================================
// Errors
// ============================================================

#[derive(Debug)]
pub enum OpenAIProxyError {
    Translation(TranslationError),
    Api(OpenAiError),
}

impl std::fmt::Display for OpenAIProxyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpenAIProxyError::Translation(e) => write!(f, "translation error: {e}"),
            OpenAIProxyError::Api(e) => write!(f, "openai api error: {e}"),
        }
    }
}

impl std::error::Error for OpenAIProxyError {}

impl From<TranslationError> for OpenAIProxyError {
    fn from(e: TranslationError) -> Self { Self::Translation(e) }
}

impl From<OpenAiError> for OpenAIProxyError {
    fn from(e: OpenAiError) -> Self { Self::Api(e) }
}

// ============================================================
// Model name translation
// ============================================================

/// Maps well-known Anthropic model identifiers to OpenAI equivalents.
/// Unrecognised identifiers are passed through unchanged (they may already be
/// OpenAI model names).
pub fn translate_model_to_openai(ant_model: &str) -> String {
    match ant_model {
        "claude-opus-4-6" | "claude-opus-4-7" => "gpt-4o".to_string(),
        "claude-sonnet-4-6" => "gpt-4o".to_string(),
        "claude-haiku-4-5-20251001" | "claude-haiku-4-5" => "gpt-4o-mini".to_string(),
        other => other.to_string(),
    }
}

/// Infer the preferred backend from a model name.
///
/// Returns `Some("anthropic")` for `claude-*` models, `Some("openai")` for
/// `gpt-*` / `o1*` / `o3*` / `o4*`, and `None` when the name is ambiguous.
pub fn backend_from_model(model: &str) -> Option<&'static str> {
    if model.starts_with("claude") {
        Some("anthropic")
    } else if model.starts_with("gpt-")
        || model.starts_with("o1")
        || model.starts_with("o3")
        || model.starts_with("o4")
    {
        Some("openai")
    } else {
        None
    }
}

// ============================================================
// ant::CreateMessageParams → oai::CreateChatCompletionRequest
// ============================================================

/// Translate an Anthropic [`ant::CreateMessageParams`] into an OpenAI
/// [`oai::CreateChatCompletionRequest`].
pub fn translate_ant_params(
    params: ant::CreateMessageParams,
) -> Result<oai::CreateChatCompletionRequest, TranslationError> {
    let model = translate_model_to_openai(&params.model);

    let mut messages: Vec<oai::ChatCompletionRequestMessage> = Vec::new();

    // System prompt → OpenAI system message
    if let Some(system) = params.system {
        let text = match system {
            ant::SystemPrompt::Text(s) => s,
            ant::SystemPrompt::Blocks(blocks) => blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(|v| v.as_str()).map(String::from))
                .collect::<Vec<_>>()
                .join("\n"),
        };
        messages.push(oai::ChatCompletionRequestMessage::System(oai::SystemMessageFields {
            content: oai::StringOrParts::Text(text),
            name: None,
        }));
    }

    for msg in params.messages {
        translate_input_message(msg, &mut messages);
    }

    // stop_sequences → stop
    let stop = params.stop_sequences.map(|seqs| {
        if seqs.len() == 1 {
            oai::StopConfiguration::Single(seqs.into_iter().next().unwrap())
        } else {
            oai::StopConfiguration::Multiple(seqs)
        }
    });

    // tools: Anthropic AnyTool (Value) → oai::ChatCompletionTool
    let tools = params
        .tools
        .map(|tools| tools.into_iter().map(ant_tool_to_oai).collect::<Result<Vec<_>, _>>())
        .transpose()?;

    let tool_choice = params.tool_choice.map(ant_tool_choice_to_oai);

    // thinking → reasoning_effort
    let reasoning_effort = params.thinking.map(|t| {
        match t {
            ant::ThinkingConfig::Enabled { budget_tokens, .. } => {
                if budget_tokens <= 2_048 {
                    "low"
                } else if budget_tokens <= 16_000 {
                    "medium"
                } else {
                    "high"
                }
            }
            ant::ThinkingConfig::Disabled | ant::ThinkingConfig::Adaptive { .. } => "none",
        }
        .to_string()
    });

    let service_tier = params.service_tier.as_deref().and_then(|st| match st {
        "auto" => Some(oai::ServiceTier::Auto),
        "default" | "standard" => Some(oai::ServiceTier::Default),
        "flex" => Some(oai::ServiceTier::Flex),
        "scale" => Some(oai::ServiceTier::Scale),
        "priority" => Some(oai::ServiceTier::Priority),
        _ => None,
    });

    Ok(oai::CreateChatCompletionRequest {
        model,
        messages,
        max_completion_tokens: Some(params.max_tokens as u32),
        max_tokens: None,
        temperature: params.temperature,
        top_p: params.top_p,
        stream: params.stream,
        stop,
        tools,
        tool_choice,
        parallel_tool_calls: None,
        reasoning_effort,
        service_tier,
        user: params.metadata.and_then(|m| m.user_id),
        n: None,
        presence_penalty: None,
        frequency_penalty: None,
        logit_bias: None,
        logprobs: None,
        top_logprobs: None,
        seed: None,
        response_format: None,
        modalities: None,
        audio: None,
        store: None,
        metadata: None,
        prediction: None,
        function_call: None,
        functions: None,
        stream_options: None,
    })
}

/// Convert a single [`ant::InputMessage`] into one or more OpenAI messages,
/// appending them to `out`.
///
/// One Anthropic user message may expand into multiple OpenAI messages when it
/// contains both `tool_result` blocks and regular content — OpenAI models
/// expect tool results as separate `tool`-role messages.
fn translate_input_message(
    msg: ant::InputMessage,
    out: &mut Vec<oai::ChatCompletionRequestMessage>,
) {
    match msg.role {
        ant::MessageRole::User => match msg.content {
            ant::MessageContent::Text(s) => {
                out.push(oai::ChatCompletionRequestMessage::User(oai::UserMessageFields {
                    content: oai::StringOrParts::Text(s),
                    name: None,
                }));
            }
            ant::MessageContent::Blocks(blocks) => {
                let mut tool_results: Vec<(String, String, bool)> = Vec::new();
                let mut content_parts: Vec<oai::UserContentPart> = Vec::new();

                for block in blocks {
                    match block {
                        ant::InputContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            is_error,
                            ..
                        } => {
                            let text = match content {
                                Some(Value::String(s)) => s,
                                Some(v) => v.to_string(),
                                None => String::new(),
                            };
                            tool_results.push((tool_use_id, text, is_error.unwrap_or(false)));
                        }
                        ant::InputContentBlock::Text { text, .. } => {
                            content_parts.push(oai::UserContentPart::Text { text });
                        }
                        ant::InputContentBlock::Image { source, .. } => {
                            let url = match source {
                                ant::ImageSource::Url { url } => url,
                                ant::ImageSource::Base64 { data, media_type } => {
                                    format!("data:{media_type};base64,{data}")
                                }
                            };
                            content_parts.push(oai::UserContentPart::Image {
                                image_url: oai::ImageUrl { url, detail: None },
                            });
                        }
                        _ => {}
                    }
                }

                // Emit one OpenAI tool message per tool result
                for (id, text, is_error) in tool_results {
                    let text = if is_error { format!("[Error] {text}") } else { text };
                    out.push(oai::ChatCompletionRequestMessage::Tool(oai::ToolMessageFields {
                        tool_call_id: id,
                        content: oai::StringOrParts::Text(text),
                    }));
                }

                if !content_parts.is_empty() {
                    out.push(oai::ChatCompletionRequestMessage::User(oai::UserMessageFields {
                        content: oai::StringOrParts::Parts(content_parts),
                        name: None,
                    }));
                }
            }
        },
        ant::MessageRole::Assistant => {
            let (texts, tool_calls) = match msg.content {
                ant::MessageContent::Text(s) => (vec![s], vec![]),
                ant::MessageContent::Blocks(blocks) => {
                    let mut ts = Vec::new();
                    let mut tcs = Vec::new();
                    for block in blocks {
                        match block {
                            ant::InputContentBlock::Text { text, .. } => ts.push(text),
                            ant::InputContentBlock::ToolUse { id, name, input, .. } => {
                                tcs.push(oai::ToolCall {
                                    id,
                                    kind: "function".to_string(),
                                    function: oai::ToolCallFunction {
                                        name,
                                        arguments: input.to_string(),
                                    },
                                });
                            }
                            _ => {}
                        }
                    }
                    (ts, tcs)
                }
            };

            let content = if texts.is_empty() || texts.iter().all(|s| s.is_empty()) {
                None
            } else {
                Some(oai::StringOrParts::Text(texts.join("")))
            };

            out.push(oai::ChatCompletionRequestMessage::Assistant(oai::AssistantMessageFields {
                content,
                refusal: None,
                name: None,
                audio: None,
                tool_calls: if tool_calls.is_empty() { None } else { Some(tool_calls) },
                function_call: None,
            }));
        }
    }
}

fn ant_tool_to_oai(tool: ant::AnyTool) -> Result<oai::ChatCompletionTool, TranslationError> {
    let name = tool
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            TranslationError::UnsupportedFeature("tool missing 'name' field".to_string())
        })?
        .to_string();
    let description = tool.get("description").and_then(|v| v.as_str()).map(String::from);
    let parameters = tool.get("input_schema").cloned();
    Ok(oai::ChatCompletionTool {
        kind: "function".to_string(),
        function: oai::FunctionObject { name, description, parameters, strict: None },
    })
}

fn ant_tool_choice_to_oai(tc: ant::ToolChoice) -> oai::ToolChoiceOption {
    match tc {
        ant::ToolChoice::None => oai::ToolChoiceOption::Mode(oai::ToolChoiceMode::None),
        ant::ToolChoice::Auto { .. } => oai::ToolChoiceOption::Mode(oai::ToolChoiceMode::Auto),
        ant::ToolChoice::Any { .. } => oai::ToolChoiceOption::Mode(oai::ToolChoiceMode::Required),
        ant::ToolChoice::Tool { name, .. } => {
            oai::ToolChoiceOption::Named(oai::NamedToolChoice {
                kind: "function".to_string(),
                function: oai::NamedToolChoiceFunction { name },
            })
        }
    }
}

// ============================================================
// oai::CreateChatCompletionResponse → ant::Message
// ============================================================

/// Translate an OpenAI non-streaming response into an Anthropic [`ant::Message`].
pub fn translate_oai_response(
    resp: oai::CreateChatCompletionResponse,
    original_model: String,
) -> ant::Message {
    let choice = resp.choices.into_iter().next();

    let stop_reason = choice.as_ref().map(|c| match c.finish_reason {
        oai::FinishReason::Stop => ant::StopReason::EndTurn,
        oai::FinishReason::Length => ant::StopReason::MaxTokens,
        oai::FinishReason::ToolCalls | oai::FinishReason::FunctionCall => ant::StopReason::ToolUse,
        oai::FinishReason::ContentFilter => ant::StopReason::Refusal,
    });

    let mut content: Vec<ant::ContentBlock> = Vec::new();

    if let Some(choice) = choice {
        if let Some(text) = choice.message.content {
            if !text.is_empty() {
                content.push(ant::ContentBlock::Text { text, citations: None });
            }
        }
        if let Some(tool_calls) = choice.message.tool_calls {
            for tc in tool_calls {
                let input: Value =
                    serde_json::from_str(&tc.function.arguments).unwrap_or(Value::Null);
                content.push(ant::ContentBlock::ToolUse {
                    id: tc.id,
                    name: tc.function.name,
                    input,
                    caller: ant::Caller::Direct,
                });
            }
        }
    }

    let usage = resp
        .usage
        .map(|u| ant::Usage {
            input_tokens: u.prompt_tokens as i64,
            output_tokens: u.completion_tokens as i64,
            cache_creation_input_tokens: None,
            cache_read_input_tokens: u
                .prompt_tokens_details
                .map(|d| d.cached_tokens as i64)
                .filter(|&n| n > 0),
            cache_creation: None,
            server_tool_use: None,
            service_tier: None,
            inference_geo: None,
        })
        .unwrap_or(ant::Usage {
            input_tokens: 0,
            output_tokens: 0,
            cache_creation_input_tokens: None,
            cache_read_input_tokens: None,
            cache_creation: None,
            server_tool_use: None,
            service_tier: None,
            inference_geo: None,
        });

    ant::Message {
        id: resp.id,
        r#type: "message".to_string(),
        role: "assistant".to_string(),
        content,
        model: original_model,
        stop_reason,
        stop_sequence: None,
        usage,
        stop_details: None,
        container: None,
    }
}

// ============================================================
// oai::ListModelsResponse → ant::ListModelsResponse
// ============================================================

/// Convert an OpenAI model listing into Anthropic format.
pub fn translate_oai_models(resp: oai::ListModelsResponse) -> ant::ListModelsResponse {
    let data = resp
        .data
        .into_iter()
        .map(|m| {
            let created_at = {
                let dt = std::time::UNIX_EPOCH
                    + std::time::Duration::from_secs(m.created.max(0) as u64);
                chrono::DateTime::<chrono::Utc>::from(dt).to_rfc3339()
            };
            ant::ModelInfo {
                id: m.id,
                display_name: String::new(),
                created_at,
                r#type: "model".to_string(),
                capabilities: None,
                max_input_tokens: None,
                max_tokens: None,
            }
        })
        .collect::<Vec<_>>();

    ant::ListModelsResponse { data, first_id: None, last_id: None, has_more: false }
}

// ============================================================
// Streaming translation: OpenAI SSE chunks → Anthropic SSE events
// ============================================================

/// Stateful translator for a single OpenAI streaming response → Anthropic SSE.
pub struct OaiToAntStreamTranslator {
    msg_id: String,
    model: String,
    /// Whether `message_start` has been emitted.
    started: bool,
    /// Whether the first `content_block_start` (text) has been emitted.
    text_block_open: bool,
    /// Tool-call blocks that have been started (keyed by OpenAI chunk index).
    tool_blocks_open: std::collections::HashSet<u32>,
    output_tokens: u32,
}

impl OaiToAntStreamTranslator {
    pub fn new(msg_id: String, model: String) -> Self {
        Self {
            msg_id,
            model,
            started: false,
            text_block_open: false,
            tool_blocks_open: std::collections::HashSet::new(),
            output_tokens: 0,
        }
    }

    /// Translate one OpenAI SSE chunk into zero or more Anthropic SSE event strings.
    ///
    /// Each returned string has the form `"event: <type>\ndata: <json>"`.
    pub fn translate_chunk(
        &mut self,
        chunk: &oai::CreateChatCompletionStreamResponse,
    ) -> Vec<String> {
        let mut events: Vec<String> = Vec::new();

        for choice in &chunk.choices {
            // Emit message_start + ping on the very first meaningful chunk
            if !self.started
                && (choice.delta.role.is_some()
                    || choice.delta.content.is_some()
                    || choice.delta.tool_calls.is_some()
                    || choice.finish_reason.is_some())
            {
                self.started = true;
                let msg_start = json!({
                    "type": "message_start",
                    "message": {
                        "id": self.msg_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": self.model,
                        "stop_reason": null,
                        "stop_sequence": null,
                        "usage": { "input_tokens": 0, "output_tokens": 1 }
                    }
                });
                events.push(format!("event: message_start\ndata: {msg_start}"));
                events.push(format!("event: ping\ndata: {}", json!({ "type": "ping" })));
            }

            // Text content delta
            if let Some(ref text) = choice.delta.content {
                if !self.text_block_open {
                    self.text_block_open = true;
                    let block_start = json!({
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": { "type": "text", "text": "" }
                    });
                    events.push(format!("event: content_block_start\ndata: {block_start}"));
                }
                if !text.is_empty() {
                    self.output_tokens += 1;
                    let delta = json!({
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": { "type": "text_delta", "text": text }
                    });
                    events.push(format!("event: content_block_delta\ndata: {delta}"));
                }
            }

            // Tool call deltas — each OpenAI tool_call chunk index maps to an
            // Anthropic content block at (index + 1) to leave room for a text block.
            if let Some(ref tool_calls) = choice.delta.tool_calls {
                for tc in tool_calls {
                    let ant_index = tc.index + 1; // offset past potential text block at 0

                    if !self.tool_blocks_open.contains(&tc.index) {
                        self.tool_blocks_open.insert(tc.index);
                        let block_start = json!({
                            "type": "content_block_start",
                            "index": ant_index,
                            "content_block": {
                                "type": "tool_use",
                                "id": tc.id.as_deref().unwrap_or(""),
                                "name": tc.function.as_ref()
                                    .and_then(|f| f.name.as_deref())
                                    .unwrap_or(""),
                                "input": {}
                            }
                        });
                        events.push(format!("event: content_block_start\ndata: {block_start}"));
                    }

                    if let Some(ref args) =
                        tc.function.as_ref().and_then(|f| f.arguments.as_ref())
                    {
                        if !args.is_empty() {
                            let delta = json!({
                                "type": "content_block_delta",
                                "index": ant_index,
                                "delta": { "type": "input_json_delta", "partial_json": args }
                            });
                            events.push(format!("event: content_block_delta\ndata: {delta}"));
                        }
                    }
                }
            }

            // Finish reason → close blocks + message_delta + message_stop
            if let Some(ref finish) = choice.finish_reason {
                if self.text_block_open {
                    let block_stop =
                        json!({ "type": "content_block_stop", "index": 0 });
                    events.push(format!("event: content_block_stop\ndata: {block_stop}"));
                }
                let mut sorted_tool: Vec<u32> =
                    self.tool_blocks_open.iter().copied().collect();
                sorted_tool.sort_unstable();
                for idx in sorted_tool {
                    let block_stop =
                        json!({ "type": "content_block_stop", "index": idx + 1 });
                    events.push(format!("event: content_block_stop\ndata: {block_stop}"));
                }

                let stop_reason = match finish {
                    oai::FinishReason::Stop => "end_turn",
                    oai::FinishReason::Length => "max_tokens",
                    oai::FinishReason::ToolCalls
                    | oai::FinishReason::FunctionCall => "tool_use",
                    oai::FinishReason::ContentFilter => "refusal",
                };

                let out_tokens =
                    chunk.usage.as_ref().map(|u| u.completion_tokens).unwrap_or(self.output_tokens);

                let msg_delta = json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": stop_reason, "stop_sequence": null },
                    "usage": { "output_tokens": out_tokens }
                });
                events.push(format!("event: message_delta\ndata: {msg_delta}"));
                events.push(format!(
                    "event: message_stop\ndata: {}",
                    json!({ "type": "message_stop" })
                ));
            }
        }

        // Usage-only trailing chunk (choices is empty, usage present)
        if chunk.choices.is_empty() {
            if let Some(ref u) = chunk.usage {
                self.output_tokens = u.completion_tokens;
            }
        }

        events
    }
}

// ============================================================
// OpenAIProxy
// ============================================================

/// Wraps [`OpenAiClient`] and exposes Anthropic-protocol methods, translating
/// requests to OpenAI format before sending and translating responses back.
pub struct OpenAIProxy {
    client: OpenAiClient,
}

impl OpenAIProxy {
    pub fn new(http: reqwest::Client, cfg: &BackendConfig) -> Self {
        Self { client: OpenAiClient::new(http, cfg) }
    }

    /// Translate an Anthropic `CreateMessageParams` and forward it to the OpenAI
    /// backend, returning an axum [`Response`] in Anthropic wire format.
    ///
    /// Both streaming (`stream: true`) and non-streaming requests are handled.
    pub async fn create_message_response(
        &self,
        params: ant::CreateMessageParams,
    ) -> Result<axum::response::Response, OpenAIProxyError> {
        use axum::{Json, response::IntoResponse};
        let stream = params.stream.unwrap_or(false);
        let original_model = params.model.clone();
        let oai_req = translate_ant_params(params)?;
        let http_resp = self.client.create_chat_completion(&oai_req).await?;

        if stream {
            Ok(Self::sse_stream(http_resp, original_model))
        } else {
            let oai_resp: oai::CreateChatCompletionResponse =
                http_resp.json().await.map_err(OpenAiError::Http)?;
            Ok(Json(translate_oai_response(oai_resp, original_model)).into_response())
        }
    }

    /// Translate an OpenAI SSE response into an Anthropic-format SSE response.
    pub fn sse_stream(
        http_resp: reqwest::Response,
        original_model: String,
    ) -> axum::response::Response {
        use axum::response::{IntoResponse, sse::{Event, Sse}};
        use futures_util::StreamExt;
        use tokio::sync::mpsc;
        use tokio_stream::wrappers::ReceiverStream;

        let (tx, rx) = mpsc::channel::<Result<Event, std::convert::Infallible>>(64);

        tokio::spawn(async move {
            let msg_id = format!(
                "msg_{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            );
            let mut translator = OaiToAntStreamTranslator::new(msg_id, original_model);
            let mut byte_buf = String::new();
            let mut byte_stream = http_resp.bytes_stream();

            while let Some(chunk) = byte_stream.next().await {
                let bytes = match chunk {
                    Ok(b) => b,
                    Err(e) => {
                        warn!("openai→anthropic stream read error: {e}");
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

                    let oai_chunk: oai::CreateChatCompletionStreamResponse =
                        match serde_json::from_str(data) {
                            Ok(c) => c,
                            Err(e) => {
                                warn!("failed to parse OpenAI SSE chunk: {e}");
                                continue;
                            }
                        };

                    for event_str in translator.translate_chunk(&oai_chunk) {
                        // event_str format: "event: <type>\ndata: <json>"
                        let mut lines = event_str.splitn(2, '\n');
                        let event_type =
                            lines.next().and_then(|l| l.strip_prefix("event: ")).unwrap_or("ping");
                        let data_str = lines
                            .next()
                            .and_then(|l| l.strip_prefix("data: "))
                            .unwrap_or("{}");

                        let event = Event::default().event(event_type).data(data_str);
                        if tx.send(Ok(event)).await.is_err() {
                            return;
                        }
                    }
                }
            }
        });

        Sse::new(ReceiverStream::new(rx)).into_response()
    }

    /// List OpenAI models and return them in Anthropic format.
    pub async fn list_models(&self) -> Result<ant::ListModelsResponse, OpenAIProxyError> {
        let resp = self.client.list_models().await?;
        Ok(translate_oai_models(resp))
    }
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

    fn minimal_oai_response(text: &str) -> oai::CreateChatCompletionResponse {
        oai::CreateChatCompletionResponse {
            id: "chatcmpl-test".to_string(),
            object: "chat.completion".to_string(),
            created: 0,
            model: "gpt-4o".to_string(),
            choices: vec![oai::ChatCompletionChoice {
                index: 0,
                finish_reason: oai::FinishReason::Stop,
                message: oai::ChatCompletionResponseMessage {
                    role: "assistant".to_string(),
                    content: Some(text.to_string()),
                    refusal: None,
                    tool_calls: None,
                    annotations: None,
                    function_call: None,
                    audio: None,
                },
                logprobs: None,
            }],
            usage: Some(oai::CompletionUsage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                completion_tokens_details: None,
                prompt_tokens_details: None,
            }),
            service_tier: None,
            system_fingerprint: None,
        }
    }

    fn minimal_ant_params(model: &str, text: &str) -> ant::CreateMessageParams {
        ant::CreateMessageParams {
            model: model.to_string(),
            messages: vec![ant::InputMessage {
                role: ant::MessageRole::User,
                content: ant::MessageContent::Text(text.to_string()),
            }],
            max_tokens: 1024,
            system: None,
            metadata: None,
            stop_sequences: None,
            stream: None,
            temperature: None,
            top_k: None,
            top_p: None,
            thinking: None,
            tools: None,
            tool_choice: None,
            output_config: None,
            service_tier: None,
            container: None,
            inference_geo: None,
            cache_control: None,
        }
    }

    // ── backend_from_model ───────────────────────────────────────────────────

    #[test]
    fn backend_from_claude_model() {
        assert_eq!(backend_from_model("claude-opus-4-6"), Some("anthropic"));
        assert_eq!(backend_from_model("claude-haiku-4-5-20251001"), Some("anthropic"));
    }

    #[test]
    fn backend_from_openai_model() {
        assert_eq!(backend_from_model("gpt-4o"), Some("openai"));
        assert_eq!(backend_from_model("o1-preview"), Some("openai"));
    }

    #[test]
    fn backend_from_unknown_model() {
        assert_eq!(backend_from_model("llama-3"), None);
    }

    // ── translate_model_to_openai ────────────────────────────────────────────

    #[test]
    fn model_translation_opus() {
        assert_eq!(translate_model_to_openai("claude-opus-4-6"), "gpt-4o");
    }

    #[test]
    fn model_translation_passthrough() {
        assert_eq!(translate_model_to_openai("gpt-4o-mini"), "gpt-4o-mini");
    }

    // ── translate_ant_params ─────────────────────────────────────────────────

    #[test]
    fn params_basic_translation() {
        let params = minimal_ant_params("claude-opus-4-6", "hello");
        let oai_req = translate_ant_params(params).unwrap();
        assert_eq!(oai_req.model, "gpt-4o");
        assert_eq!(oai_req.max_completion_tokens, Some(1024));
        assert_eq!(oai_req.messages.len(), 1);
    }

    #[test]
    fn params_system_prompt_becomes_system_message() {
        let mut params = minimal_ant_params("claude-opus-4-6", "hi");
        params.system = Some(ant::SystemPrompt::Text("Be helpful.".to_string()));
        let oai_req = translate_ant_params(params).unwrap();
        assert_eq!(oai_req.messages.len(), 2);
        assert!(matches!(
            &oai_req.messages[0],
            oai::ChatCompletionRequestMessage::System(_)
        ));
    }

    #[test]
    fn params_stop_sequences() {
        let mut params = minimal_ant_params("claude-opus-4-6", "hi");
        params.stop_sequences = Some(vec!["STOP".to_string()]);
        let oai_req = translate_ant_params(params).unwrap();
        assert!(matches!(
            oai_req.stop,
            Some(oai::StopConfiguration::Single(ref s)) if s == "STOP"
        ));
    }

    #[test]
    fn params_tool_result_expands_to_tool_message() {
        let params = ant::CreateMessageParams {
            messages: vec![ant::InputMessage {
                role: ant::MessageRole::User,
                content: ant::MessageContent::Blocks(vec![
                    ant::InputContentBlock::ToolResult {
                        tool_use_id: "call_1".to_string(),
                        content: Some(json!("weather is sunny")),
                        is_error: None,
                        cache_control: None,
                    },
                ]),
            }],
            ..minimal_ant_params("claude-opus-4-6", "")
        };
        let oai_req = translate_ant_params(params).unwrap();
        assert!(oai_req.messages.iter().any(|m| matches!(
            m,
            oai::ChatCompletionRequestMessage::Tool(_)
        )));
    }

    #[test]
    fn params_tool_missing_name_errors() {
        let mut params = minimal_ant_params("claude-opus-4-6", "hi");
        params.tools = Some(vec![json!({ "input_schema": {} })]);
        assert!(translate_ant_params(params).is_err());
    }

    // ── translate_oai_response ───────────────────────────────────────────────

    #[test]
    fn response_text_translation() {
        let resp = minimal_oai_response("Hello!");
        let ant_msg = translate_oai_response(resp, "claude-opus-4-6".to_string());
        assert_eq!(ant_msg.model, "claude-opus-4-6");
        assert_eq!(ant_msg.stop_reason, Some(ant::StopReason::EndTurn));
        let text = ant_msg.content.iter().find_map(|b| {
            if let ant::ContentBlock::Text { text, .. } = b { Some(text.as_str()) } else { None }
        });
        assert_eq!(text, Some("Hello!"));
    }

    #[test]
    fn response_tool_call_translation() {
        let mut resp = minimal_oai_response("");
        resp.choices[0].finish_reason = oai::FinishReason::ToolCalls;
        resp.choices[0].message.content = None;
        resp.choices[0].message.tool_calls = Some(vec![oai::ToolCall {
            id: "call_1".to_string(),
            kind: "function".to_string(),
            function: oai::ToolCallFunction {
                name: "get_weather".to_string(),
                arguments: r#"{"city":"London"}"#.to_string(),
            },
        }]);
        let ant_msg = translate_oai_response(resp, "gpt-4o".to_string());
        assert_eq!(ant_msg.stop_reason, Some(ant::StopReason::ToolUse));
        assert!(ant_msg.content.iter().any(|b| matches!(b, ant::ContentBlock::ToolUse { .. })));
    }

    #[test]
    fn response_usage_translation() {
        let resp = minimal_oai_response("hi");
        let ant_msg = translate_oai_response(resp, "gpt-4o".to_string());
        assert_eq!(ant_msg.usage.input_tokens, 10);
        assert_eq!(ant_msg.usage.output_tokens, 5);
    }

    // ── translate_oai_models ─────────────────────────────────────────────────

    #[test]
    fn models_translation() {
        let resp = oai::ListModelsResponse {
            object: "list".to_string(),
            data: vec![oai::Model {
                id: "gpt-4o".to_string(),
                created: 1_700_000_000,
                object: "model".to_string(),
                owned_by: "openai".to_string(),
            }],
        };
        let ant_resp = translate_oai_models(resp);
        assert_eq!(ant_resp.data.len(), 1);
        assert_eq!(ant_resp.data[0].id, "gpt-4o");
        assert!(!ant_resp.data[0].created_at.is_empty());
    }
}
