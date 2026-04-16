//! Translates OpenAI Chat Completions API structures into Anthropic Messages API
//! structures, and translates Anthropic responses back into OpenAI-compatible
//! responses.
//!
//! See `docs/openai-to-anthropic-mapping.md` for the full field-level mapping.

use std::collections::HashMap;

use serde_json::{Value, json};

use crate::models::anthropic as ant;
use crate::models::openai as oai;

// ============================================================
// Error
// ============================================================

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

// ============================================================
// Model name translation
// ============================================================

/// Maps well-known OpenAI model identifiers to Anthropic equivalents.
/// Unrecognised identifiers are passed through unchanged so that callers can
/// supply Anthropic model names directly.
pub fn translate_model_name(openai_model: &str) -> String {
    match openai_model {
        "gpt-4o" | "gpt-4-turbo" | "gpt-4-turbo-preview" | "gpt-4" => "claude-opus-4-6".to_string(),
        "gpt-4o-mini" | "gpt-3.5-turbo" | "gpt-3.5-turbo-16k" => {
            "claude-haiku-4-5-20251001".to_string()
        }
        other => other.to_string(),
    }
}

// ============================================================
// Request translation
// ============================================================

/// Translates an OpenAI `CreateChatCompletionRequest` into an Anthropic
/// `CreateMessageParams`.
///
/// Returns `Err` only for features that Anthropic cannot represent at all
/// (e.g. audio input content parts).
pub fn translate_request(
    req: oai::CreateChatCompletionRequest,
) -> Result<ant::CreateMessageParams, TranslationError> {
    let model = translate_model_name(&req.model);

    // `user` field takes precedence over `metadata["user_id"]`.
    let user_id = req.user.or_else(|| {
        req.metadata
            .as_ref()
            .and_then(|m| m.get("user_id"))
            .cloned()
    });
    let metadata = user_id.map(|uid| ant::Metadata { user_id: Some(uid) });

    let (system, messages) = translate_messages(req.messages)?;

    // Anthropic requires max_tokens; default to 4096 if neither field is set.
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .map(|n| n as i64)
        .unwrap_or(4096);

    let stop_sequences = req.stop.map(|s| match s {
        oai::StopConfiguration::Single(s) => vec![s],
        oai::StopConfiguration::Multiple(v) => v,
    });

    let tools = req
        .tools
        .map(|tools| tools.into_iter().map(translate_tool_definition).collect());

    // parallel_tool_calls=false → disable_parallel_tool_use=true on the
    // ToolChoice variant.  If no explicit tool_choice is set but parallelism
    // was disabled, inject Auto so the flag can be carried.
    let disable_parallel = req.parallel_tool_calls.map(|p| !p);
    let tool_choice = match req.tool_choice {
        Some(tc) => Some(translate_tool_choice(tc, disable_parallel)),
        None => {
            if disable_parallel == Some(true) {
                Some(ant::ToolChoice::Auto {
                    disable_parallel_tool_use: Some(true),
                })
            } else {
                None
            }
        }
    };

    let thinking = req
        .reasoning_effort
        .as_deref()
        .map(translate_reasoning_effort);

    // Detect json_object mode before consuming response_format.
    let json_object_mode = matches!(req.response_format, Some(oai::ResponseFormat::JsonObject));
    let output_config = req.response_format.and_then(translate_response_format);

    // Anthropic has no native json_object mode equivalent: inject a system
    // instruction so Claude returns raw JSON without markdown code fences.
    let system = if json_object_mode {
        const JSON_INSTRUCTION: &str =
            "Respond with valid JSON only. Do not wrap the response in a markdown code block.";
        Some(match system {
            Some(ant::SystemPrompt::Text(existing)) => {
                ant::SystemPrompt::Text(format!("{existing}\n{JSON_INSTRUCTION}"))
            }
            Some(ant::SystemPrompt::Blocks(blocks)) => {
                // Append instruction as an additional text block.
                let mut blocks = blocks;
                blocks.push(json!({ "type": "text", "text": JSON_INSTRUCTION }));
                ant::SystemPrompt::Blocks(blocks)
            }
            None => ant::SystemPrompt::Text(JSON_INSTRUCTION.to_string()),
        })
    } else {
        system
    };

    let service_tier = req.service_tier.map(translate_service_tier);

    Ok(ant::CreateMessageParams {
        model,
        messages,
        max_tokens,
        system,
        metadata,
        stop_sequences,
        stream: req.stream,
        temperature: req.temperature,
        top_k: None,
        top_p: req.top_p,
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

// ============================================================
// Message conversion
// ============================================================

/// Splits the OpenAI message list into a system prompt and a list of
/// `user`/`assistant` turns.
///
/// Rules:
/// - `system` and `developer` messages → concatenated into `SystemPrompt::Text`.
/// - Consecutive `tool` messages → merged into a single `user` turn whose
///   content is a block array of `ToolResult` blocks.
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
                result.push(ant::InputMessage {
                    role: ant::MessageRole::User,
                    content,
                });
            }
            oai::ChatCompletionRequestMessage::Assistant(fields) => {
                flush_tool_results(&mut pending_tool_results, &mut result);
                let content = translate_assistant_message(fields)?;
                result.push(ant::InputMessage {
                    role: ant::MessageRole::Assistant,
                    content,
                });
            }
            oai::ChatCompletionRequestMessage::Tool(fields) => {
                pending_tool_results.push(translate_tool_result(fields));
            }
            oai::ChatCompletionRequestMessage::Function(fields) => {
                // Deprecated; `name` doubles as the tool-use ID in this path.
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

// ============================================================
// Content-part helpers
// ============================================================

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
                .map(translate_user_content_part)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ant::MessageContent::Blocks(blocks))
        }
    }
}

fn translate_user_content_part(
    part: oai::UserContentPart,
) -> Result<ant::InputContentBlock, TranslationError> {
    match part {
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
            Ok(ant::InputContentBlock::Image {
                source,
                cache_control: None,
            })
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

/// Converts an `AssistantMessageFields` (request history) into an Anthropic
/// `MessageContent`.  Text/refusal blocks come first, tool-use blocks follow.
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
                        // Anthropic has no separate refusal block in input; include as text.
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
            let input: Value = serde_json::from_str(&tc.function.arguments).unwrap_or(Value::Null);
            blocks.push(ant::InputContentBlock::ToolUse {
                id: tc.id,
                name: tc.function.name,
                input,
                cache_control: None,
                caller: None,
            });
        }
    }

    match blocks.len() {
        0 => Ok(ant::MessageContent::Text(String::new())),
        1 => {
            if let ant::InputContentBlock::Text { text, .. } = &blocks[0] {
                Ok(ant::MessageContent::Text(text.clone()))
            } else {
                Ok(ant::MessageContent::Blocks(blocks))
            }
        }
        _ => Ok(ant::MessageContent::Blocks(blocks)),
    }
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
            if text_blocks.is_empty() {
                None
            } else {
                Some(json!(text_blocks))
            }
        }
    };

    ant::InputContentBlock::ToolResult {
        tool_use_id: fields.tool_call_id,
        content,
        is_error: None,
        cache_control: None,
    }
}

// ============================================================
// Tool definition translation
// ============================================================

fn translate_tool_definition(tool: oai::ChatCompletionTool) -> ant::AnyTool {
    let f = tool.function;
    let input_schema = if let Some(ref params) = f.parameters {
        json!({
            "type": params.get("type").and_then(|v| v.as_str()).unwrap_or("object"),
            "properties": params.get("properties"),
            "required": params.get("required"),
        })
    } else {
        json!({ "type": "object" })
    };

    let mut tool_json = json!({
        "name": f.name,
        "input_schema": input_schema,
    });

    if let Some(desc) = f.description {
        tool_json["description"] = json!(desc);
    }
    if let Some(strict) = f.strict {
        tool_json["strict"] = json!(strict);
    }

    tool_json
}

// ============================================================
// Tool choice translation
// ============================================================

fn translate_tool_choice(
    tc: oai::ToolChoiceOption,
    disable_parallel: Option<bool>,
) -> ant::ToolChoice {
    match tc {
        oai::ToolChoiceOption::Mode(oai::ToolChoiceMode::None) => ant::ToolChoice::None,
        oai::ToolChoiceOption::Mode(oai::ToolChoiceMode::Auto) => ant::ToolChoice::Auto {
            disable_parallel_tool_use: disable_parallel,
        },
        oai::ToolChoiceOption::Mode(oai::ToolChoiceMode::Required) => ant::ToolChoice::Any {
            disable_parallel_tool_use: disable_parallel,
        },
        oai::ToolChoiceOption::Named(named) => ant::ToolChoice::Tool {
            name: named.function.name,
            disable_parallel_tool_use: disable_parallel,
        },
    }
}

// ============================================================
// Response format / output config translation
// ============================================================

fn translate_response_format(rf: oai::ResponseFormat) -> Option<ant::OutputConfig> {
    match rf {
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
    }
}

// ============================================================
// Reasoning effort → ThinkingConfig
// ============================================================

fn translate_reasoning_effort(effort: &str) -> ant::ThinkingConfig {
    match effort {
        "low" => ant::ThinkingConfig::Enabled {
            budget_tokens: 1_024,
            display: None,
        },
        "medium" => ant::ThinkingConfig::Enabled {
            budget_tokens: 8_000,
            display: None,
        },
        "high" => ant::ThinkingConfig::Enabled {
            budget_tokens: 32_000,
            display: None,
        },
        _ => ant::ThinkingConfig::Disabled,
    }
}

// ============================================================
// Service tier
// ============================================================

fn translate_service_tier(st: oai::ServiceTier) -> String {
    match st {
        oai::ServiceTier::Auto => "auto".to_string(),
        oai::ServiceTier::Default => "default".to_string(),
        oai::ServiceTier::Flex => "flex".to_string(),
        oai::ServiceTier::Scale => "scale".to_string(),
        oai::ServiceTier::Priority => "priority".to_string(),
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
// Response translation
// ============================================================

/// Translates an Anthropic `Message` into an OpenAI `CreateChatCompletionResponse`.
///
/// `original_model` is the model identifier that should appear in the response
/// (typically the OpenAI name the client sent, so the client sees what it
/// asked for).
pub fn translate_response(
    resp: ant::Message,
    original_model: &str,
) -> oai::CreateChatCompletionResponse {
    let finish_reason = translate_stop_reason(resp.stop_reason);
    let (content, tool_calls) = extract_response_content(resp.content);

    let message = oai::ChatCompletionResponseMessage {
        role: "assistant".to_string(),
        content: if content.is_empty() {
            None
        } else {
            Some(content)
        },
        refusal: None,
        tool_calls: if tool_calls.is_empty() {
            None
        } else {
            Some(tool_calls)
        },
        annotations: None,
        function_call: None,
        audio: None,
    };

    let choice = oai::ChatCompletionChoice {
        index: 0,
        finish_reason,
        message,
        logprobs: None,
    };

    oai::CreateChatCompletionResponse {
        id: resp.id,
        object: "chat.completion".to_string(),
        created: unix_now(),
        model: original_model.to_string(),
        choices: vec![choice],
        usage: Some(translate_usage(resp.usage)),
        service_tier: None,
        system_fingerprint: None,
    }
}

fn extract_response_content(blocks: Vec<ant::ContentBlock>) -> (String, Vec<oai::ToolCall>) {
    let mut text_parts: Vec<String> = Vec::new();
    let mut tool_calls: Vec<oai::ToolCall> = Vec::new();

    for block in blocks {
        match block {
            ant::ContentBlock::Text { text, .. } => text_parts.push(text),
            ant::ContentBlock::ToolUse {
                id, name, input, ..
            } => {
                tool_calls.push(oai::ToolCall {
                    id,
                    kind: "function".to_string(),
                    function: oai::ToolCallFunction {
                        name,
                        arguments: input.to_string(),
                    },
                });
            }
            // Thinking, server tool results, etc. have no OpenAI equivalent.
            _ => {}
        }
    }

    (text_parts.join(""), tool_calls)
}

fn translate_stop_reason(stop_reason: Option<ant::StopReason>) -> oai::FinishReason {
    match stop_reason {
        Some(ant::StopReason::EndTurn) | None => oai::FinishReason::Stop,
        Some(ant::StopReason::MaxTokens) => oai::FinishReason::Length,
        Some(ant::StopReason::StopSequence) => oai::FinishReason::Stop,
        Some(ant::StopReason::ToolUse) => oai::FinishReason::ToolCalls,
        Some(ant::StopReason::PauseTurn) => oai::FinishReason::Stop,
        Some(ant::StopReason::Refusal) => oai::FinishReason::ContentFilter,
    }
}

fn translate_usage(usage: ant::Usage) -> oai::CompletionUsage {
    let prompt_tokens = usage.input_tokens as u32;
    let completion_tokens = usage.output_tokens as u32;
    let cached = usage.cache_read_input_tokens.unwrap_or(0) as u32;

    oai::CompletionUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens + completion_tokens,
        completion_tokens_details: None,
        prompt_tokens_details: if cached > 0 {
            Some(oai::PromptTokensDetails {
                audio_tokens: 0,
                cached_tokens: cached,
            })
        } else {
            None
        },
    }
}

// ============================================================
// Streaming translation
// ============================================================

/// Produced by [`StreamTranslator::translate_event`].
pub enum StreamChunks {
    /// Event generates no OpenAI chunk (e.g. `ContentBlockStop`, `MessageStop`).
    None,
    /// Event maps to exactly one chunk.
    One(oai::CreateChatCompletionStreamResponse),
    /// Event maps to two chunks: the finish-reason chunk and a trailing
    /// usage-only chunk (mirrors the OpenAI `stream_options.include_usage`
    /// pattern).
    Two(
        oai::CreateChatCompletionStreamResponse,
        oai::CreateChatCompletionStreamResponse,
    ),
}

/// Stateful translator for a single Anthropic streaming response.
///
/// Create one per request and feed each `MessageStreamEvent` to
/// [`translate_event`]; the caller emits the resulting chunks as SSE data
/// frames, then emits `data: [DONE]` after receiving [`StreamChunks::None`]
/// for `MessageStop`.
pub struct StreamTranslator {
    id: String,
    model: String,
    created: i64,
    /// Maps Anthropic content-block index → OpenAI tool-call array index.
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

    /// Translate one Anthropic stream event into zero, one, or two OpenAI
    /// chunks.
    pub fn translate_event(&mut self, event: ant::MessageStreamEvent) -> StreamChunks {
        match event {
            // First event: establish the assistant role.
            ant::MessageStreamEvent::MessageStart { .. } => StreamChunks::One(self.make_chunk(
                oai::ChatCompletionStreamResponseDelta {
                    role: Some("assistant".to_string()),
                    ..Self::empty_delta()
                },
                None,
            )),

            ant::MessageStreamEvent::ContentBlockStart {
                index,
                content_block,
            } => match content_block {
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
                // Thinking blocks etc. have no OpenAI equivalent.
                _ => StreamChunks::None,
            },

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
                // Thinking deltas, signature deltas, citations deltas → drop.
                _ => StreamChunks::None,
            },

            // No OpenAI equivalent; block boundary is implicit in the chunks.
            ant::MessageStreamEvent::ContentBlockStop { .. } => StreamChunks::None,

            ant::MessageStreamEvent::MessageDelta { delta, usage } => {
                let finish_reason = translate_stop_reason(delta.stop_reason);

                let finish_chunk = self.make_chunk(Self::empty_delta(), Some(finish_reason));

                // Trailing usage chunk: empty choices array, usage populated.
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

            // Caller should emit `data: [DONE]` after this.
            ant::MessageStreamEvent::MessageStop => StreamChunks::None,
        }
    }
}

// ============================================================
// Error translation
// ============================================================

/// Translates an Anthropic `ErrorResponse` into an OpenAI `ErrorResponse`.
pub fn translate_error(err: ant::ErrorResponse) -> oai::ErrorResponse {
    let (kind, message) = match err.error {
        ant::ErrorDetail::InvalidRequest { message } => {
            ("invalid_request_error".to_string(), message)
        }
        ant::ErrorDetail::Authentication { message } => ("invalid_api_key".to_string(), message),
        ant::ErrorDetail::Billing { message } => ("billing_error".to_string(), message),
        ant::ErrorDetail::Permission { message } => ("insufficient_quota".to_string(), message),
        ant::ErrorDetail::NotFound { message } => ("model_not_found".to_string(), message),
        ant::ErrorDetail::RateLimit { message } => ("rate_limit_error".to_string(), message),
        ant::ErrorDetail::GatewayTimeout { message } => ("timeout".to_string(), message),
        ant::ErrorDetail::Api { message } => ("api_error".to_string(), message),
        ant::ErrorDetail::Overloaded { message } => ("server_error".to_string(), message),
    };

    oai::ErrorResponse {
        error: oai::ErrorDetail {
            code: None,
            message,
            param: None,
            kind,
        },
    }
}

// ============================================================
// Models list translation
// ============================================================

/// Translates an Anthropic `ListModelsResponse` into an OpenAI
/// `ListModelsResponse`.
pub fn translate_models_list(resp: ant::ListModelsResponse) -> oai::ListModelsResponse {
    let data = resp
        .data
        .into_iter()
        .map(|info| oai::Model {
            created: parse_iso8601_to_unix(&info.created_at),
            id: info.id,
            object: "model".to_string(),
            owned_by: "anthropic".to_string(),
        })
        .collect();

    oai::ListModelsResponse {
        object: "list".to_string(),
        data,
    }
}

// ============================================================
// ISO 8601 → Unix timestamp
// ============================================================

/// Parses an ISO 8601 timestamp string into a Unix timestamp (seconds).
/// Returns `0` on any parse error.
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
///
/// Returns `Err` if `endpoint` is not `/v1/chat/completions`, if any line
/// contains an unsupported URL, or if any individual request fails translation.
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
        let params = translate_request(item.body)?;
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
///
/// `input_file_id`, `endpoint`, and `completion_window` are stored at create
/// time and echoed back. `output_file_id` / `error_file_id` are set lazily
/// by the proxy once results have been fetched.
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
    let cancelling_at = ant_batch
        .cancel_initiated_at
        .as_deref()
        .map(parse_iso8601_to_unix);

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

/// Translates one Anthropic batch result line into an OpenAI-compatible JSONL
/// string (no trailing newline).
pub fn translate_batch_result_line(resp: ant::MessageBatchIndividualResponse) -> String {
    let id = format!("batch_result_{}", resp.custom_id);
    let v = match resp.result {
        ant::BatchResult::Succeeded { message } => {
            let model = message.model.clone();
            let oai_resp = translate_response(*message, &model);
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
            let oai_err = translate_error(error);
            json!({
                "id": id,
                "custom_id": resp.custom_id,
                "response": null,
                "error": {
                    "code": oai_err.error.kind,
                    "message": oai_err.error.message,
                },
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

    // ----------------------------------------------------------
    // Helpers: minimal valid Anthropic Message
    // ----------------------------------------------------------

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
            id: "msg_abc".to_string(),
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

    // ----------------------------------------------------------
    // Model name translation
    // ----------------------------------------------------------

    #[test]
    fn model_gpt4o_maps_to_opus() {
        assert_eq!(translate_model_name("gpt-4o"), "claude-opus-4-6");
    }

    #[test]
    fn model_gpt4_maps_to_opus() {
        assert_eq!(translate_model_name("gpt-4"), "claude-opus-4-6");
    }

    #[test]
    fn model_gpt35_maps_to_haiku() {
        assert_eq!(
            translate_model_name("gpt-3.5-turbo"),
            "claude-haiku-4-5-20251001"
        );
    }

    #[test]
    fn model_gpt4o_mini_maps_to_haiku() {
        assert_eq!(
            translate_model_name("gpt-4o-mini"),
            "claude-haiku-4-5-20251001"
        );
    }

    #[test]
    fn model_unknown_passes_through() {
        assert_eq!(
            translate_model_name("claude-sonnet-4-6"),
            "claude-sonnet-4-6"
        );
    }

    // ----------------------------------------------------------
    // Request: simple text message
    // ----------------------------------------------------------

    fn simple_user_req(text: &str) -> oai::CreateChatCompletionRequest {
        oai::CreateChatCompletionRequest {
            model: "gpt-4o".to_string(),
            messages: vec![oai::ChatCompletionRequestMessage::User(
                oai::UserMessageFields {
                    content: oai::StringOrParts::Text(text.to_string()),
                    name: None,
                },
            )],
            temperature: None,
            top_p: None,
            n: None,
            stream: None,
            stream_options: None,
            stop: None,
            max_completion_tokens: Some(256),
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
        }
    }

    #[test]
    fn request_model_is_translated() {
        let params = translate_request(simple_user_req("hi")).unwrap();
        assert_eq!(params.model, "claude-opus-4-6");
    }

    #[test]
    fn request_max_tokens_from_max_completion_tokens() {
        let params = translate_request(simple_user_req("hi")).unwrap();
        assert_eq!(params.max_tokens, 256);
    }

    #[test]
    fn request_max_tokens_fallback_to_max_tokens_field() {
        let mut req = simple_user_req("hi");
        req.max_completion_tokens = None;
        req.max_tokens = Some(128);
        let params = translate_request(req).unwrap();
        assert_eq!(params.max_tokens, 128);
    }

    #[test]
    fn request_max_tokens_default_when_absent() {
        let mut req = simple_user_req("hi");
        req.max_completion_tokens = None;
        req.max_tokens = None;
        let params = translate_request(req).unwrap();
        assert_eq!(params.max_tokens, 4096);
    }

    #[test]
    fn request_simple_user_message() {
        let params = translate_request(simple_user_req("Hello")).unwrap();
        assert_eq!(params.messages.len(), 1);
        assert_eq!(params.messages[0].role, ant::MessageRole::User);
        assert_eq!(
            params.messages[0].content,
            ant::MessageContent::Text("Hello".to_string())
        );
    }

    #[test]
    fn request_no_system_when_absent() {
        let params = translate_request(simple_user_req("hi")).unwrap();
        assert!(params.system.is_none());
    }

    // ----------------------------------------------------------
    // Request: system message extraction
    // ----------------------------------------------------------

    #[test]
    fn request_system_message_extracted() {
        let req = oai::CreateChatCompletionRequest {
            messages: vec![
                oai::ChatCompletionRequestMessage::System(oai::SystemMessageFields {
                    content: oai::StringOrParts::Text("You are helpful.".to_string()),
                    name: None,
                }),
                oai::ChatCompletionRequestMessage::User(oai::UserMessageFields {
                    content: oai::StringOrParts::Text("Hi".to_string()),
                    name: None,
                }),
            ],
            ..simple_user_req("ignored")
        };
        let params = translate_request(req).unwrap();
        assert_eq!(
            params.system,
            Some(ant::SystemPrompt::Text("You are helpful.".to_string()))
        );
        assert_eq!(params.messages.len(), 1);
    }

    #[test]
    fn request_developer_message_treated_as_system() {
        let req = oai::CreateChatCompletionRequest {
            messages: vec![
                oai::ChatCompletionRequestMessage::Developer(oai::DeveloperMessageFields {
                    content: oai::StringOrParts::Text("Dev instructions".to_string()),
                    name: None,
                }),
                oai::ChatCompletionRequestMessage::User(oai::UserMessageFields {
                    content: oai::StringOrParts::Text("Hello".to_string()),
                    name: None,
                }),
            ],
            ..simple_user_req("ignored")
        };
        let params = translate_request(req).unwrap();
        assert_eq!(
            params.system,
            Some(ant::SystemPrompt::Text("Dev instructions".to_string()))
        );
    }

    #[test]
    fn request_multiple_system_messages_concatenated() {
        let req = oai::CreateChatCompletionRequest {
            messages: vec![
                oai::ChatCompletionRequestMessage::System(oai::SystemMessageFields {
                    content: oai::StringOrParts::Text("Part 1.".to_string()),
                    name: None,
                }),
                oai::ChatCompletionRequestMessage::System(oai::SystemMessageFields {
                    content: oai::StringOrParts::Text("Part 2.".to_string()),
                    name: None,
                }),
                oai::ChatCompletionRequestMessage::User(oai::UserMessageFields {
                    content: oai::StringOrParts::Text("Q".to_string()),
                    name: None,
                }),
            ],
            ..simple_user_req("ignored")
        };
        let params = translate_request(req).unwrap();
        assert_eq!(
            params.system,
            Some(ant::SystemPrompt::Text("Part 1.\nPart 2.".to_string()))
        );
    }

    // ----------------------------------------------------------
    // Request: stop sequences
    // ----------------------------------------------------------

    #[test]
    fn request_stop_single_becomes_vec() {
        let mut req = simple_user_req("hi");
        req.stop = Some(oai::StopConfiguration::Single("STOP".to_string()));
        let params = translate_request(req).unwrap();
        assert_eq!(params.stop_sequences, Some(vec!["STOP".to_string()]));
    }

    #[test]
    fn request_stop_multiple_passes_through() {
        let mut req = simple_user_req("hi");
        req.stop = Some(oai::StopConfiguration::Multiple(vec![
            "A".to_string(),
            "B".to_string(),
        ]));
        let params = translate_request(req).unwrap();
        assert_eq!(
            params.stop_sequences,
            Some(vec!["A".to_string(), "B".to_string()])
        );
    }

    // ----------------------------------------------------------
    // Request: user / metadata → Anthropic metadata
    // ----------------------------------------------------------

    #[test]
    fn request_user_field_becomes_metadata_user_id() {
        let mut req = simple_user_req("hi");
        req.user = Some("u-123".to_string());
        let params = translate_request(req).unwrap();
        assert_eq!(
            params.metadata,
            Some(ant::Metadata {
                user_id: Some("u-123".to_string())
            })
        );
    }

    #[test]
    fn request_metadata_user_id_key_used_when_user_absent() {
        let mut req = simple_user_req("hi");
        let mut meta = std::collections::HashMap::new();
        meta.insert("user_id".to_string(), "u-456".to_string());
        req.metadata = Some(meta);
        let params = translate_request(req).unwrap();
        assert_eq!(
            params.metadata,
            Some(ant::Metadata {
                user_id: Some("u-456".to_string())
            })
        );
    }

    // ----------------------------------------------------------
    // Request: image content parts
    // ----------------------------------------------------------

    #[test]
    fn request_image_url_part_translates() {
        let req = oai::CreateChatCompletionRequest {
            messages: vec![oai::ChatCompletionRequestMessage::User(
                oai::UserMessageFields {
                    content: oai::StringOrParts::Parts(vec![oai::UserContentPart::Image {
                        image_url: oai::ImageUrl {
                            url: "https://example.com/pic.png".to_string(),
                            detail: None,
                        },
                    }]),
                    name: None,
                },
            )],
            ..simple_user_req("ignored")
        };
        let params = translate_request(req).unwrap();
        let ant::MessageContent::Blocks(blocks) = &params.messages[0].content else {
            panic!("expected blocks");
        };
        assert!(matches!(
            &blocks[0],
            ant::InputContentBlock::Image {
                source: ant::ImageSource::Url { url },
                ..
            } if url == "https://example.com/pic.png"
        ));
    }

    #[test]
    fn request_image_data_uri_part_translates_to_base64() {
        let data_uri = "data:image/png;base64,iVBORw0KGgo=";
        let req = oai::CreateChatCompletionRequest {
            messages: vec![oai::ChatCompletionRequestMessage::User(
                oai::UserMessageFields {
                    content: oai::StringOrParts::Parts(vec![oai::UserContentPart::Image {
                        image_url: oai::ImageUrl {
                            url: data_uri.to_string(),
                            detail: None,
                        },
                    }]),
                    name: None,
                },
            )],
            ..simple_user_req("ignored")
        };
        let params = translate_request(req).unwrap();
        let ant::MessageContent::Blocks(blocks) = &params.messages[0].content else {
            panic!("expected blocks");
        };
        assert!(matches!(
            &blocks[0],
            ant::InputContentBlock::Image {
                source: ant::ImageSource::Base64 { media_type, data },
                ..
            } if media_type == "image/png" && data == "iVBORw0KGgo="
        ));
    }

    #[test]
    fn request_audio_part_returns_error() {
        let req = oai::CreateChatCompletionRequest {
            messages: vec![oai::ChatCompletionRequestMessage::User(
                oai::UserMessageFields {
                    content: oai::StringOrParts::Parts(vec![oai::UserContentPart::Audio {
                        input_audio: oai::InputAudio {
                            data: "base64audio".to_string(),
                            format: oai::InputAudioFormat::Mp3,
                        },
                    }]),
                    name: None,
                },
            )],
            ..simple_user_req("ignored")
        };
        assert!(matches!(
            translate_request(req),
            Err(TranslationError::UnsupportedFeature(_))
        ));
    }

    // ----------------------------------------------------------
    // Request: tool definitions
    // ----------------------------------------------------------

    #[test]
    fn request_tool_definition_translates() {
        let mut req = simple_user_req("hi");
        req.tools = Some(vec![oai::ChatCompletionTool {
            kind: "function".to_string(),
            function: oai::FunctionObject {
                name: "get_weather".to_string(),
                description: Some("Get weather".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                })),
                strict: None,
            },
        }]);
        let params = translate_request(req).unwrap();
        let tools = params.tools.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["name"], "get_weather");
        assert_eq!(tools[0]["description"], "Get weather");
        assert_eq!(tools[0]["input_schema"]["type"], "object");
        assert_eq!(tools[0]["input_schema"]["required"], json!(["city"]));
    }

    // ----------------------------------------------------------
    // Request: tool choice
    // ----------------------------------------------------------

    #[test]
    fn request_tool_choice_none() {
        let mut req = simple_user_req("hi");
        req.tool_choice = Some(oai::ToolChoiceOption::Mode(oai::ToolChoiceMode::None));
        let params = translate_request(req).unwrap();
        assert_eq!(params.tool_choice, Some(ant::ToolChoice::None));
    }

    #[test]
    fn request_tool_choice_auto() {
        let mut req = simple_user_req("hi");
        req.tool_choice = Some(oai::ToolChoiceOption::Mode(oai::ToolChoiceMode::Auto));
        let params = translate_request(req).unwrap();
        assert_eq!(
            params.tool_choice,
            Some(ant::ToolChoice::Auto {
                disable_parallel_tool_use: None
            })
        );
    }

    #[test]
    fn request_tool_choice_required_maps_to_any() {
        let mut req = simple_user_req("hi");
        req.tool_choice = Some(oai::ToolChoiceOption::Mode(oai::ToolChoiceMode::Required));
        let params = translate_request(req).unwrap();
        assert_eq!(
            params.tool_choice,
            Some(ant::ToolChoice::Any {
                disable_parallel_tool_use: None
            })
        );
    }

    #[test]
    fn request_tool_choice_named() {
        let mut req = simple_user_req("hi");
        req.tool_choice = Some(oai::ToolChoiceOption::Named(oai::NamedToolChoice {
            kind: "function".to_string(),
            function: oai::NamedToolChoiceFunction {
                name: "search".to_string(),
            },
        }));
        let params = translate_request(req).unwrap();
        assert_eq!(
            params.tool_choice,
            Some(ant::ToolChoice::Tool {
                name: "search".to_string(),
                disable_parallel_tool_use: None
            })
        );
    }

    #[test]
    fn request_parallel_tool_calls_false_sets_flag() {
        let mut req = simple_user_req("hi");
        req.tool_choice = Some(oai::ToolChoiceOption::Mode(oai::ToolChoiceMode::Auto));
        req.parallel_tool_calls = Some(false);
        let params = translate_request(req).unwrap();
        assert_eq!(
            params.tool_choice,
            Some(ant::ToolChoice::Auto {
                disable_parallel_tool_use: Some(true)
            })
        );
    }

    #[test]
    fn request_parallel_tool_calls_false_without_choice_injects_auto() {
        let mut req = simple_user_req("hi");
        req.parallel_tool_calls = Some(false);
        let params = translate_request(req).unwrap();
        assert_eq!(
            params.tool_choice,
            Some(ant::ToolChoice::Auto {
                disable_parallel_tool_use: Some(true)
            })
        );
    }

    // ----------------------------------------------------------
    // Request: response format
    // ----------------------------------------------------------

    #[test]
    fn request_response_format_text_yields_no_output_config() {
        let mut req = simple_user_req("hi");
        req.response_format = Some(oai::ResponseFormat::Text);
        let params = translate_request(req).unwrap();
        assert!(params.output_config.is_none());
    }

    #[test]
    fn request_response_format_json_object_yields_no_output_config() {
        let mut req = simple_user_req("hi");
        req.response_format = Some(oai::ResponseFormat::JsonObject);
        let params = translate_request(req).unwrap();
        assert!(params.output_config.is_none());
    }

    #[test]
    fn request_response_format_json_object_injects_system_instruction() {
        let mut req = simple_user_req("hi");
        req.response_format = Some(oai::ResponseFormat::JsonObject);
        let params = translate_request(req).unwrap();
        let ant::SystemPrompt::Text(system) = params.system.unwrap() else {
            panic!("expected Text system prompt");
        };
        assert!(
            system.contains("valid JSON only"),
            "missing JSON instruction: {system}"
        );
        assert!(
            system.contains("markdown"),
            "missing markdown mention: {system}"
        );
    }

    #[test]
    fn request_response_format_json_object_appends_to_existing_system() {
        let req = oai::CreateChatCompletionRequest {
            messages: vec![
                oai::ChatCompletionRequestMessage::System(oai::SystemMessageFields {
                    content: oai::StringOrParts::Text("Be concise.".to_string()),
                    name: None,
                }),
                oai::ChatCompletionRequestMessage::User(oai::UserMessageFields {
                    content: oai::StringOrParts::Text("hi".to_string()),
                    name: None,
                }),
            ],
            response_format: Some(oai::ResponseFormat::JsonObject),
            ..simple_user_req("ignored")
        };
        let params = translate_request(req).unwrap();
        let ant::SystemPrompt::Text(system) = params.system.unwrap() else {
            panic!("expected Text system prompt");
        };
        assert!(
            system.starts_with("Be concise."),
            "original system lost: {system}"
        );
        assert!(
            system.contains("valid JSON only"),
            "JSON instruction missing: {system}"
        );
    }

    #[test]
    fn request_response_format_json_schema_translates() {
        let mut req = simple_user_req("hi");
        req.response_format = Some(oai::ResponseFormat::JsonSchema {
            json_schema: oai::JsonSchemaConfig {
                name: "my_schema".to_string(),
                description: None,
                schema: Some(json!({ "type": "object" })),
                strict: None,
            },
        });
        let params = translate_request(req).unwrap();
        let config = params.output_config.unwrap();
        let fmt = config.format.unwrap();
        assert_eq!(fmt.r#type, "json_schema");
        assert_eq!(fmt.schema, json!({ "type": "object" }));
    }

    // ----------------------------------------------------------
    // Request: reasoning effort → thinking
    // ----------------------------------------------------------

    #[test]
    fn request_reasoning_effort_low() {
        let mut req = simple_user_req("hi");
        req.reasoning_effort = Some("low".to_string());
        let params = translate_request(req).unwrap();
        assert!(matches!(
            params.thinking,
            Some(ant::ThinkingConfig::Enabled {
                budget_tokens: 1_024,
                ..
            })
        ));
    }

    #[test]
    fn request_reasoning_effort_medium() {
        let mut req = simple_user_req("hi");
        req.reasoning_effort = Some("medium".to_string());
        let params = translate_request(req).unwrap();
        assert!(matches!(
            params.thinking,
            Some(ant::ThinkingConfig::Enabled {
                budget_tokens: 8_000,
                ..
            })
        ));
    }

    #[test]
    fn request_reasoning_effort_high() {
        let mut req = simple_user_req("hi");
        req.reasoning_effort = Some("high".to_string());
        let params = translate_request(req).unwrap();
        assert!(matches!(
            params.thinking,
            Some(ant::ThinkingConfig::Enabled {
                budget_tokens: 32_000,
                ..
            })
        ));
    }

    // ----------------------------------------------------------
    // Request: multi-turn with tool calls
    // ----------------------------------------------------------

    #[test]
    fn request_assistant_tool_calls_become_tool_use_blocks() {
        let req = oai::CreateChatCompletionRequest {
            messages: vec![
                oai::ChatCompletionRequestMessage::User(oai::UserMessageFields {
                    content: oai::StringOrParts::Text("What is 2+2?".to_string()),
                    name: None,
                }),
                oai::ChatCompletionRequestMessage::Assistant(oai::AssistantMessageFields {
                    content: None,
                    refusal: None,
                    name: None,
                    audio: None,
                    tool_calls: Some(vec![oai::ToolCall {
                        id: "call_1".to_string(),
                        kind: "function".to_string(),
                        function: oai::ToolCallFunction {
                            name: "add".to_string(),
                            arguments: r#"{"a":2,"b":2}"#.to_string(),
                        },
                    }]),
                    function_call: None,
                }),
            ],
            ..simple_user_req("ignored")
        };

        let params = translate_request(req).unwrap();
        let ant::MessageContent::Blocks(blocks) = &params.messages[1].content else {
            panic!("expected blocks for assistant message");
        };
        assert_eq!(blocks.len(), 1);
        assert!(matches!(
            &blocks[0],
            ant::InputContentBlock::ToolUse { id, name, .. }
            if id == "call_1" && name == "add"
        ));
    }

    #[test]
    fn request_consecutive_tool_results_merged_into_one_user_turn() {
        let req = oai::CreateChatCompletionRequest {
            messages: vec![
                oai::ChatCompletionRequestMessage::User(oai::UserMessageFields {
                    content: oai::StringOrParts::Text("Use tools".to_string()),
                    name: None,
                }),
                oai::ChatCompletionRequestMessage::Assistant(oai::AssistantMessageFields {
                    content: None,
                    refusal: None,
                    name: None,
                    audio: None,
                    tool_calls: Some(vec![
                        oai::ToolCall {
                            id: "c1".to_string(),
                            kind: "function".to_string(),
                            function: oai::ToolCallFunction {
                                name: "f1".to_string(),
                                arguments: "{}".to_string(),
                            },
                        },
                        oai::ToolCall {
                            id: "c2".to_string(),
                            kind: "function".to_string(),
                            function: oai::ToolCallFunction {
                                name: "f2".to_string(),
                                arguments: "{}".to_string(),
                            },
                        },
                    ]),
                    function_call: None,
                }),
                oai::ChatCompletionRequestMessage::Tool(oai::ToolMessageFields {
                    tool_call_id: "c1".to_string(),
                    content: oai::StringOrParts::Text("result1".to_string()),
                }),
                oai::ChatCompletionRequestMessage::Tool(oai::ToolMessageFields {
                    tool_call_id: "c2".to_string(),
                    content: oai::StringOrParts::Text("result2".to_string()),
                }),
            ],
            ..simple_user_req("ignored")
        };

        let params = translate_request(req).unwrap();
        // Messages: user, assistant, user(merged tool results)
        assert_eq!(params.messages.len(), 3);
        assert_eq!(params.messages[2].role, ant::MessageRole::User);
        let ant::MessageContent::Blocks(blocks) = &params.messages[2].content else {
            panic!("expected blocks");
        };
        assert_eq!(blocks.len(), 2);
        assert!(
            matches!(&blocks[0], ant::InputContentBlock::ToolResult { tool_use_id, .. } if tool_use_id == "c1")
        );
        assert!(
            matches!(&blocks[1], ant::InputContentBlock::ToolResult { tool_use_id, .. } if tool_use_id == "c2")
        );
    }

    // ----------------------------------------------------------
    // Response: text content
    // ----------------------------------------------------------

    #[test]
    fn response_text_content_maps_to_message_content() {
        let msg = minimal_message(vec![ant::ContentBlock::Text {
            text: "Hello there!".to_string(),
            citations: None,
        }]);
        let resp = translate_response(msg, "gpt-4o");
        assert_eq!(resp.object, "chat.completion");
        assert_eq!(resp.model, "gpt-4o");
        assert_eq!(
            resp.choices[0].message.content,
            Some("Hello there!".to_string())
        );
        assert!(resp.choices[0].message.tool_calls.is_none());
    }

    #[test]
    fn response_multiple_text_blocks_are_joined() {
        let msg = minimal_message(vec![
            ant::ContentBlock::Text {
                text: "Part 1".to_string(),
                citations: None,
            },
            ant::ContentBlock::Text {
                text: " Part 2".to_string(),
                citations: None,
            },
        ]);
        let resp = translate_response(msg, "gpt-4o");
        assert_eq!(
            resp.choices[0].message.content,
            Some("Part 1 Part 2".to_string())
        );
    }

    #[test]
    fn response_thinking_block_is_dropped() {
        let msg = minimal_message(vec![
            ant::ContentBlock::Thinking {
                thinking: "internal reasoning".to_string(),
                signature: "sig".to_string(),
            },
            ant::ContentBlock::Text {
                text: "Answer".to_string(),
                citations: None,
            },
        ]);
        let resp = translate_response(msg, "gpt-4o");
        assert_eq!(resp.choices[0].message.content, Some("Answer".to_string()));
    }

    // ----------------------------------------------------------
    // Response: tool use
    // ----------------------------------------------------------

    #[test]
    fn response_tool_use_block_becomes_tool_call() {
        let msg = minimal_message(vec![ant::ContentBlock::ToolUse {
            id: "toolu_01".to_string(),
            name: "get_weather".to_string(),
            input: json!({ "city": "London" }),
            caller: ant::Caller::Direct,
        }]);
        let resp = translate_response(msg, "gpt-4o");
        let tool_calls = resp.choices[0].message.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].id, "toolu_01");
        assert_eq!(tool_calls[0].kind, "function");
        assert_eq!(tool_calls[0].function.name, "get_weather");
        // Arguments must be JSON-serialised.
        let args: Value = serde_json::from_str(&tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["city"], "London");
    }

    #[test]
    fn response_mixed_text_and_tool_use() {
        let msg = minimal_message(vec![
            ant::ContentBlock::Text {
                text: "Calling tool...".to_string(),
                citations: None,
            },
            ant::ContentBlock::ToolUse {
                id: "toolu_02".to_string(),
                name: "search".to_string(),
                input: json!({ "q": "rust" }),
                caller: ant::Caller::Direct,
            },
        ]);
        let resp = translate_response(msg, "gpt-4o");
        assert_eq!(
            resp.choices[0].message.content,
            Some("Calling tool...".to_string())
        );
        let calls = resp.choices[0].message.tool_calls.as_ref().unwrap();
        assert_eq!(calls[0].function.name, "search");
    }

    // ----------------------------------------------------------
    // Response: stop reason
    // ----------------------------------------------------------

    #[test]
    fn response_stop_reason_end_turn_maps_to_stop() {
        let mut msg = minimal_message(vec![]);
        msg.stop_reason = Some(ant::StopReason::EndTurn);
        let resp = translate_response(msg, "gpt-4o");
        assert_eq!(resp.choices[0].finish_reason, oai::FinishReason::Stop);
    }

    #[test]
    fn response_stop_reason_max_tokens_maps_to_length() {
        let mut msg = minimal_message(vec![]);
        msg.stop_reason = Some(ant::StopReason::MaxTokens);
        let resp = translate_response(msg, "gpt-4o");
        assert_eq!(resp.choices[0].finish_reason, oai::FinishReason::Length);
    }

    #[test]
    fn response_stop_reason_tool_use_maps_to_tool_calls() {
        let mut msg = minimal_message(vec![]);
        msg.stop_reason = Some(ant::StopReason::ToolUse);
        let resp = translate_response(msg, "gpt-4o");
        assert_eq!(resp.choices[0].finish_reason, oai::FinishReason::ToolCalls);
    }

    #[test]
    fn response_stop_reason_stop_sequence_maps_to_stop() {
        let mut msg = minimal_message(vec![]);
        msg.stop_reason = Some(ant::StopReason::StopSequence);
        let resp = translate_response(msg, "gpt-4o");
        assert_eq!(resp.choices[0].finish_reason, oai::FinishReason::Stop);
    }

    #[test]
    fn response_stop_reason_refusal_maps_to_content_filter() {
        let mut msg = minimal_message(vec![]);
        msg.stop_reason = Some(ant::StopReason::Refusal);
        let resp = translate_response(msg, "gpt-4o");
        assert_eq!(
            resp.choices[0].finish_reason,
            oai::FinishReason::ContentFilter
        );
    }

    #[test]
    fn response_stop_reason_none_maps_to_stop() {
        let mut msg = minimal_message(vec![]);
        msg.stop_reason = None;
        let resp = translate_response(msg, "gpt-4o");
        assert_eq!(resp.choices[0].finish_reason, oai::FinishReason::Stop);
    }

    // ----------------------------------------------------------
    // Response: usage
    // ----------------------------------------------------------

    #[test]
    fn response_usage_maps_correctly() {
        let mut msg = minimal_message(vec![]);
        msg.usage = ant::Usage {
            input_tokens: 50,
            output_tokens: 30,
            cache_read_input_tokens: Some(10),
            cache_creation_input_tokens: None,
            cache_creation: None,
            server_tool_use: None,
            service_tier: None,
            inference_geo: None,
        };
        let resp = translate_response(msg, "gpt-4o");
        let usage = resp.usage.unwrap();
        assert_eq!(usage.prompt_tokens, 50);
        assert_eq!(usage.completion_tokens, 30);
        assert_eq!(usage.total_tokens, 80);
        assert_eq!(usage.prompt_tokens_details.unwrap().cached_tokens, 10);
    }

    #[test]
    fn response_usage_no_cached_tokens_omits_details() {
        let resp = translate_response(minimal_message(vec![]), "gpt-4o");
        let usage = resp.usage.unwrap();
        assert!(usage.prompt_tokens_details.is_none());
    }

    // ----------------------------------------------------------
    // Streaming
    // ----------------------------------------------------------

    fn make_stream_translator() -> StreamTranslator {
        StreamTranslator::new("chatcmpl-stream".to_string(), "gpt-4o".to_string())
    }

    #[test]
    fn stream_message_start_emits_role_chunk() {
        let mut st = make_stream_translator();
        let event = ant::MessageStreamEvent::MessageStart {
            message: minimal_message(vec![]),
        };
        let StreamChunks::One(chunk) = st.translate_event(event) else {
            panic!("expected One chunk");
        };
        assert_eq!(chunk.choices[0].delta.role, Some("assistant".to_string()));
        assert!(chunk.choices[0].finish_reason.is_none());
    }

    #[test]
    fn stream_text_content_block_start_emits_empty_content() {
        let mut st = make_stream_translator();
        let event = ant::MessageStreamEvent::ContentBlockStart {
            index: 0,
            content_block: ant::ContentBlock::Text {
                text: String::new(),
                citations: None,
            },
        };
        let StreamChunks::One(chunk) = st.translate_event(event) else {
            panic!("expected One");
        };
        assert_eq!(chunk.choices[0].delta.content, Some(String::new()));
    }

    #[test]
    fn stream_text_delta_emits_content_chunk() {
        let mut st = make_stream_translator();
        let event = ant::MessageStreamEvent::ContentBlockDelta {
            index: 0,
            delta: ant::ContentBlockDelta::Text {
                text: "Hello".to_string(),
            },
        };
        let StreamChunks::One(chunk) = st.translate_event(event) else {
            panic!("expected One");
        };
        assert_eq!(chunk.choices[0].delta.content, Some("Hello".to_string()));
    }

    #[test]
    fn stream_tool_use_block_start_emits_tool_call_header() {
        let mut st = make_stream_translator();
        let event = ant::MessageStreamEvent::ContentBlockStart {
            index: 1,
            content_block: ant::ContentBlock::ToolUse {
                id: "toolu_x".to_string(),
                name: "search".to_string(),
                input: json!({}),
                caller: ant::Caller::Direct,
            },
        };
        let StreamChunks::One(chunk) = st.translate_event(event) else {
            panic!("expected One");
        };
        let tc = &chunk.choices[0].delta.tool_calls.as_ref().unwrap()[0];
        assert_eq!(tc.index, 0); // first tool call
        assert_eq!(tc.id, Some("toolu_x".to_string()));
        assert_eq!(tc.kind, Some("function".to_string()));
        assert_eq!(
            tc.function.as_ref().unwrap().name,
            Some("search".to_string())
        );
    }

    #[test]
    fn stream_tool_input_json_delta_emits_arguments_chunk() {
        let mut st = make_stream_translator();
        // Prime the block→tool index map.
        st.translate_event(ant::MessageStreamEvent::ContentBlockStart {
            index: 0,
            content_block: ant::ContentBlock::ToolUse {
                id: "t".to_string(),
                name: "f".to_string(),
                input: json!({}),
                caller: ant::Caller::Direct,
            },
        });

        let event = ant::MessageStreamEvent::ContentBlockDelta {
            index: 0,
            delta: ant::ContentBlockDelta::InputJson {
                partial_json: r#"{"q":"#.to_string(),
            },
        };
        let StreamChunks::One(chunk) = st.translate_event(event) else {
            panic!("expected One");
        };
        let tc = &chunk.choices[0].delta.tool_calls.as_ref().unwrap()[0];
        assert_eq!(tc.index, 0);
        assert!(tc.id.is_none()); // only present in the header chunk
        assert_eq!(
            tc.function.as_ref().unwrap().arguments,
            Some(r#"{"q":"#.to_string())
        );
    }

    #[test]
    fn stream_content_block_stop_emits_no_chunk() {
        let mut st = make_stream_translator();
        let event = ant::MessageStreamEvent::ContentBlockStop { index: 0 };
        assert!(matches!(st.translate_event(event), StreamChunks::None));
    }

    #[test]
    fn stream_message_delta_emits_finish_and_usage_chunks() {
        let mut st = make_stream_translator();
        let event = ant::MessageStreamEvent::MessageDelta {
            delta: ant::MessageDelta {
                stop_reason: Some(ant::StopReason::EndTurn),
                stop_sequence: None,
                stop_details: None,
                container: None,
            },
            usage: ant::MessageDeltaUsage {
                output_tokens: 42,
                input_tokens: Some(10),
                cache_creation_input_tokens: None,
                cache_read_input_tokens: None,
                server_tool_use: None,
            },
        };
        let StreamChunks::Two(finish, usage) = st.translate_event(event) else {
            panic!("expected Two chunks");
        };
        assert_eq!(
            finish.choices[0].finish_reason,
            Some(oai::FinishReason::Stop)
        );
        assert!(usage.choices.is_empty());
        let u = usage.usage.unwrap();
        assert_eq!(u.completion_tokens, 42);
        assert_eq!(u.total_tokens, 52);
    }

    #[test]
    fn stream_message_stop_emits_no_chunk() {
        let mut st = make_stream_translator();
        let event = ant::MessageStreamEvent::MessageStop;
        assert!(matches!(st.translate_event(event), StreamChunks::None));
    }

    #[test]
    fn stream_thinking_block_start_emits_no_chunk() {
        let mut st = make_stream_translator();
        let event = ant::MessageStreamEvent::ContentBlockStart {
            index: 0,
            content_block: ant::ContentBlock::Thinking {
                thinking: String::new(),
                signature: String::new(),
            },
        };
        assert!(matches!(st.translate_event(event), StreamChunks::None));
    }

    #[test]
    fn stream_thinking_delta_emits_no_chunk() {
        let mut st = make_stream_translator();
        let event = ant::MessageStreamEvent::ContentBlockDelta {
            index: 0,
            delta: ant::ContentBlockDelta::Thinking {
                thinking: "reasoning...".to_string(),
            },
        };
        assert!(matches!(st.translate_event(event), StreamChunks::None));
    }

    // ----------------------------------------------------------
    // Error translation
    // ----------------------------------------------------------

    fn make_ant_error(detail: ant::ErrorDetail) -> ant::ErrorResponse {
        ant::ErrorResponse {
            error: detail,
            request_id: None,
            r#type: None,
        }
    }

    #[test]
    fn error_invalid_request() {
        let err = make_ant_error(ant::ErrorDetail::InvalidRequest {
            message: "bad input".to_string(),
        });
        let oai_err = translate_error(err);
        assert_eq!(oai_err.error.kind, "invalid_request_error");
        assert_eq!(oai_err.error.message, "bad input");
        assert!(oai_err.error.code.is_none());
    }

    #[test]
    fn error_authentication() {
        let oai_err = translate_error(make_ant_error(ant::ErrorDetail::Authentication {
            message: "bad key".to_string(),
        }));
        assert_eq!(oai_err.error.kind, "invalid_api_key");
    }

    #[test]
    fn error_billing() {
        let oai_err = translate_error(make_ant_error(ant::ErrorDetail::Billing {
            message: "no credits".to_string(),
        }));
        assert_eq!(oai_err.error.kind, "billing_error");
    }

    #[test]
    fn error_permission() {
        let oai_err = translate_error(make_ant_error(ant::ErrorDetail::Permission {
            message: "forbidden".to_string(),
        }));
        assert_eq!(oai_err.error.kind, "insufficient_quota");
    }

    #[test]
    fn error_not_found() {
        let oai_err = translate_error(make_ant_error(ant::ErrorDetail::NotFound {
            message: "no such model".to_string(),
        }));
        assert_eq!(oai_err.error.kind, "model_not_found");
    }

    #[test]
    fn error_rate_limit() {
        let oai_err = translate_error(make_ant_error(ant::ErrorDetail::RateLimit {
            message: "slow down".to_string(),
        }));
        assert_eq!(oai_err.error.kind, "rate_limit_error");
    }

    #[test]
    fn error_gateway_timeout() {
        let oai_err = translate_error(make_ant_error(ant::ErrorDetail::GatewayTimeout {
            message: "timeout".to_string(),
        }));
        assert_eq!(oai_err.error.kind, "timeout");
    }

    #[test]
    fn error_api() {
        let oai_err = translate_error(make_ant_error(ant::ErrorDetail::Api {
            message: "internal".to_string(),
        }));
        assert_eq!(oai_err.error.kind, "api_error");
    }

    #[test]
    fn error_overloaded() {
        let oai_err = translate_error(make_ant_error(ant::ErrorDetail::Overloaded {
            message: "busy".to_string(),
        }));
        assert_eq!(oai_err.error.kind, "server_error");
    }

    // ----------------------------------------------------------
    // Models list
    // ----------------------------------------------------------

    fn make_model_info(id: &str, created_at: &str) -> ant::ModelInfo {
        ant::ModelInfo {
            id: id.to_string(),
            display_name: id.to_string(),
            created_at: created_at.to_string(),
            r#type: "model".to_string(),
            capabilities: None,
            max_input_tokens: None,
            max_tokens: None,
        }
    }

    #[test]
    fn models_list_structure() {
        let ant_resp = ant::ListModelsResponse {
            data: vec![
                make_model_info("claude-opus-4-6", "2024-03-01T00:00:00Z"),
                make_model_info("claude-haiku-4-5-20251001", "2024-06-15T12:00:00Z"),
            ],
            first_id: None,
            last_id: None,
            has_more: false,
        };
        let oai_resp = translate_models_list(ant_resp);
        assert_eq!(oai_resp.object, "list");
        assert_eq!(oai_resp.data.len(), 2);
        assert_eq!(oai_resp.data[0].id, "claude-opus-4-6");
        assert_eq!(oai_resp.data[0].object, "model");
        assert_eq!(oai_resp.data[0].owned_by, "anthropic");
        assert_eq!(oai_resp.data[1].id, "claude-haiku-4-5-20251001");
    }

    #[test]
    fn models_list_timestamp_conversion() {
        let ant_resp = ant::ListModelsResponse {
            data: vec![make_model_info("m1", "1970-01-01T00:00:00Z")],
            first_id: None,
            last_id: None,
            has_more: false,
        };
        let oai_resp = translate_models_list(ant_resp);
        assert_eq!(oai_resp.data[0].created, 0); // Unix epoch
    }

    // ----------------------------------------------------------
    // ISO 8601 → Unix timestamp
    // ----------------------------------------------------------

    #[test]
    fn parse_unix_epoch() {
        assert_eq!(parse_iso8601_to_unix("1970-01-01T00:00:00Z"), 0);
    }

    #[test]
    fn parse_known_timestamp() {
        // 2024-01-01T00:00:00Z
        // Days from 1970 to 2024: count years
        let ts = parse_iso8601_to_unix("2024-01-01T00:00:00Z");
        assert!(ts > 0);
        // Sanity: 2024-01-01 should be around 1_704_067_200
        assert!((ts - 1_704_067_200).abs() < 86400);
    }

    #[test]
    fn parse_timestamp_with_time() {
        let base = parse_iso8601_to_unix("2024-01-01T00:00:00Z");
        let with_time = parse_iso8601_to_unix("2024-01-01T01:30:45Z");
        assert_eq!(with_time - base, 3600 + 30 * 60 + 45);
    }

    #[test]
    fn parse_invalid_returns_zero() {
        assert_eq!(parse_iso8601_to_unix("not-a-date"), 0);
    }

    // ----------------------------------------------------------
    // Batch input translation
    // ----------------------------------------------------------

    fn make_batch_jsonl(custom_id: &str, model: &str) -> String {
        let body = serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_completion_tokens": 64
        });
        serde_json::json!({
            "custom_id": custom_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": body
        })
        .to_string()
    }

    #[test]
    fn batch_input_translates_valid_jsonl() {
        let line = make_batch_jsonl("req-1", "gpt-4o");
        let params = translate_batch_input(line.as_bytes(), "/v1/chat/completions").unwrap();
        assert_eq!(params.requests.len(), 1);
        assert_eq!(params.requests[0].custom_id, "req-1");
        assert_eq!(params.requests[0].params.model, "claude-opus-4-6");
    }

    #[test]
    fn batch_input_rejects_unsupported_endpoint() {
        let line = make_batch_jsonl("req-1", "gpt-4o");
        let err = translate_batch_input(line.as_bytes(), "/v1/completions").unwrap_err();
        assert!(matches!(err, TranslationError::UnsupportedFeature(_)));
    }

    #[test]
    fn batch_input_rejects_unsupported_url_in_line() {
        let body = serde_json::json!({
            "custom_id": "req-1",
            "method": "POST",
            "url": "/v1/completions",
            "body": { "model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}] }
        })
        .to_string();
        let err = translate_batch_input(body.as_bytes(), "/v1/chat/completions").unwrap_err();
        assert!(matches!(err, TranslationError::UnsupportedFeature(_)));
    }

    #[test]
    fn batch_input_skips_empty_lines() {
        let jsonl = format!(
            "\n{}\n\n{}\n",
            make_batch_jsonl("r1", "gpt-4o"),
            make_batch_jsonl("r2", "gpt-4o-mini")
        );
        let params = translate_batch_input(jsonl.as_bytes(), "/v1/chat/completions").unwrap();
        assert_eq!(params.requests.len(), 2);
    }

    #[test]
    fn batch_input_rejects_invalid_json_line() {
        let err = translate_batch_input(b"not json", "/v1/chat/completions").unwrap_err();
        assert!(matches!(err, TranslationError::UnsupportedFeature(_)));
    }

    // ----------------------------------------------------------
    // Batch status determination
    // ----------------------------------------------------------

    fn counts(
        processing: i64,
        succeeded: i64,
        errored: i64,
        canceled: i64,
        expired: i64,
    ) -> ant::RequestCounts {
        ant::RequestCounts {
            processing,
            succeeded,
            errored,
            canceled,
            expired,
        }
    }

    #[test]
    fn status_in_progress() {
        let s = determine_batch_status("in_progress", &counts(5, 0, 0, 0, 0));
        assert_eq!(s, oai::BatchStatus::InProgress);
    }

    #[test]
    fn status_canceling() {
        let s = determine_batch_status("canceling", &counts(0, 3, 0, 2, 0));
        assert_eq!(s, oai::BatchStatus::Cancelling);
    }

    #[test]
    fn status_ended_all_succeeded_is_completed() {
        let s = determine_batch_status("ended", &counts(0, 10, 0, 0, 0));
        assert_eq!(s, oai::BatchStatus::Completed);
    }

    #[test]
    fn status_ended_all_errored_is_failed() {
        let s = determine_batch_status("ended", &counts(0, 0, 10, 0, 0));
        assert_eq!(s, oai::BatchStatus::Failed);
    }

    #[test]
    fn status_ended_all_canceled_is_cancelled() {
        let s = determine_batch_status("ended", &counts(0, 0, 0, 10, 0));
        assert_eq!(s, oai::BatchStatus::Cancelled);
    }

    #[test]
    fn status_ended_some_expired_is_expired() {
        let s = determine_batch_status("ended", &counts(0, 5, 0, 0, 3));
        assert_eq!(s, oai::BatchStatus::Expired);
    }

    #[test]
    fn status_ended_mixed_success_and_errors_is_completed() {
        let s = determine_batch_status("ended", &counts(0, 8, 2, 0, 0));
        assert_eq!(s, oai::BatchStatus::Completed);
    }

    // ----------------------------------------------------------
    // translate_anthropic_batch
    // ----------------------------------------------------------

    fn minimal_ant_batch(processing_status: &str) -> ant::MessageBatch {
        ant::MessageBatch {
            id: "msgbatch_test".to_string(),
            r#type: "message_batch".to_string(),
            processing_status: processing_status.to_string(),
            request_counts: counts(0, 5, 0, 0, 0),
            created_at: "2024-01-01T00:00:00Z".to_string(),
            expires_at: "2024-01-02T00:00:00Z".to_string(),
            archived_at: None,
            cancel_initiated_at: None,
            ended_at: None,
            results_url: None,
        }
    }

    #[test]
    fn translate_batch_in_progress() {
        let ant_batch = minimal_ant_batch("in_progress");
        let oai_batch = translate_anthropic_batch(
            ant_batch,
            "file-abc".to_string(),
            "/v1/chat/completions".to_string(),
            "24h".to_string(),
            None,
            None,
        );
        assert_eq!(oai_batch.id, "msgbatch_test");
        assert_eq!(oai_batch.status, oai::BatchStatus::InProgress);
        assert_eq!(oai_batch.input_file_id, "file-abc");
        assert_eq!(oai_batch.completion_window, "24h");
        assert_eq!(oai_batch.output_file_id, None);
    }

    #[test]
    fn translate_batch_ended_completed_sets_completed_at() {
        let mut ant_batch = minimal_ant_batch("ended");
        ant_batch.ended_at = Some("2024-01-01T12:00:00Z".to_string());
        let oai_batch = translate_anthropic_batch(
            ant_batch,
            "file-abc".to_string(),
            "/v1/chat/completions".to_string(),
            "24h".to_string(),
            Some("file-out".to_string()),
            None,
        );
        assert_eq!(oai_batch.status, oai::BatchStatus::Completed);
        assert!(oai_batch.completed_at.is_some());
        assert_eq!(oai_batch.failed_at, None);
        assert_eq!(oai_batch.output_file_id, Some("file-out".to_string()));
    }

    #[test]
    fn translate_batch_request_counts_summed() {
        let mut ant_batch = minimal_ant_batch("in_progress");
        ant_batch.request_counts = counts(3, 5, 2, 0, 0);
        let oai_batch = translate_anthropic_batch(
            ant_batch,
            "file-x".to_string(),
            "/v1/chat/completions".to_string(),
            "24h".to_string(),
            None,
            None,
        );
        let rc = oai_batch.request_counts.unwrap();
        assert_eq!(rc.total, 10);
        assert_eq!(rc.completed, 5);
        assert_eq!(rc.failed, 2);
    }

    // ----------------------------------------------------------
    // translate_batch_result_line
    // ----------------------------------------------------------

    #[test]
    fn batch_result_succeeded_produces_valid_json() {
        let resp = ant::MessageBatchIndividualResponse {
            custom_id: "req-1".to_string(),
            result: ant::BatchResult::Succeeded {
                message: Box::new(minimal_message(vec![ant::ContentBlock::Text {
                    text: "Hello".to_string(),
                    citations: None,
                }])),
            },
        };
        let line = translate_batch_result_line(resp);
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["custom_id"], "req-1");
        assert_eq!(v["response"]["status_code"], 200);
        assert!(v["error"].is_null());
    }

    #[test]
    fn batch_result_errored_produces_error_json() {
        let resp = ant::MessageBatchIndividualResponse {
            custom_id: "req-2".to_string(),
            result: ant::BatchResult::Errored {
                error: ant::ErrorResponse {
                    error: ant::ErrorDetail::RateLimit {
                        message: "Too many requests".to_string(),
                    },
                    request_id: None,
                    r#type: None,
                },
            },
        };
        let line = translate_batch_result_line(resp);
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["custom_id"], "req-2");
        assert!(v["response"].is_null());
        assert_eq!(v["error"]["code"], "rate_limit_error");
    }

    #[test]
    fn batch_result_canceled_produces_error_json() {
        let resp = ant::MessageBatchIndividualResponse {
            custom_id: "req-3".to_string(),
            result: ant::BatchResult::Canceled,
        };
        let line = translate_batch_result_line(resp);
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["error"]["code"], "canceled");
    }

    #[test]
    fn batch_result_expired_produces_error_json() {
        let resp = ant::MessageBatchIndividualResponse {
            custom_id: "req-4".to_string(),
            result: ant::BatchResult::Expired,
        };
        let line = translate_batch_result_line(resp);
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["error"]["code"], "expired");
    }
}
