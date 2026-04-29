#![allow(dead_code)]
// anthropic.rs — Anthropic API request/response types
//
// Covers the stable (non-beta) portion of the Anthropic Messages, Batches,
// Files, Models, Completions, and Skills APIs.
//
// Spec: https://github.com/davidmigloz/ai_clients_dart/blob/main/packages/anthropic_sdk_dart/specs/openapi.yaml
use serde::{Deserialize, Serialize};
use serde_json::Value;

// ============================================================
// Error Types
// ============================================================

/// Discriminated union of all Anthropic API error detail types.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum ErrorDetail {
    #[serde(rename = "invalid_request_error")]
    InvalidRequest { message: String },
    #[serde(rename = "authentication_error")]
    Authentication { message: String },
    #[serde(rename = "billing_error")]
    Billing { message: String },
    #[serde(rename = "permission_error")]
    Permission { message: String },
    #[serde(rename = "not_found_error")]
    NotFound { message: String },
    #[serde(rename = "rate_limit_error")]
    RateLimit { message: String },
    #[serde(rename = "timeout_error")]
    GatewayTimeout { message: String },
    #[serde(rename = "api_error")]
    Api { message: String },
    #[serde(rename = "overloaded_error")]
    Overloaded { message: String },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
}

/// All recognized error type strings.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
#[allow(clippy::enum_variant_names)]
pub enum ErrorType {
    InvalidRequestError,
    AuthenticationError,
    PermissionError,
    NotFoundError,
    RateLimitError,
    TimeoutError,
    OverloadedError,
    ApiError,
    BillingError,
}

// ============================================================
// Model
// ============================================================

/// Model identifier. Either a well-known name or an arbitrary string.
pub type Model = String;

/// Capability support indicator.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CapabilitySupport {
    pub supported: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EffortCapability {
    pub supported: bool,
    pub high: CapabilitySupport,
    pub low: CapabilitySupport,
    pub max: CapabilitySupport,
    pub medium: CapabilitySupport,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ThinkingTypes {
    pub adaptive: CapabilitySupport,
    pub enabled: CapabilitySupport,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ThinkingCapability {
    pub supported: bool,
    pub types: ThinkingTypes,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ContextManagementCapability {
    pub supported: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clear_thinking_20251015: Option<CapabilitySupport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clear_tool_uses_20250919: Option<CapabilitySupport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compact_20260112: Option<CapabilitySupport>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelCapabilities {
    pub batch: CapabilitySupport,
    pub citations: CapabilitySupport,
    pub code_execution: CapabilitySupport,
    pub context_management: ContextManagementCapability,
    pub effort: EffortCapability,
    pub image_input: CapabilitySupport,
    pub pdf_input: CapabilitySupport,
    pub structured_outputs: CapabilitySupport,
    pub thinking: ThinkingCapability,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    pub display_name: String,
    pub created_at: String,
    pub r#type: String,
    pub capabilities: Option<ModelCapabilities>,
    pub max_input_tokens: Option<i64>,
    pub max_tokens: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ListModelsResponse {
    pub data: Vec<ModelInfo>,
    pub first_id: Option<String>,
    pub last_id: Option<String>,
    pub has_more: bool,
}

// ============================================================
// Cache Control
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CacheControlEphemeral {
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CacheCreation {
    #[serde(default)]
    pub ephemeral_1h_input_tokens: i64,
    #[serde(default)]
    pub ephemeral_5m_input_tokens: i64,
}

// ============================================================
// Callers (tool invocation source)
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum Caller {
    #[serde(rename = "direct")]
    Direct,
    #[serde(rename = "code_execution_20250825")]
    CodeExecution20250825 { tool_id: String },
    #[serde(rename = "code_execution_20260120")]
    CodeExecution20260120 { tool_id: String },
}

// ============================================================
// Content Sources (for images, documents)
// ============================================================

/// Image source variants.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum ImageSource {
    #[serde(rename = "base64")]
    Base64 { data: String, media_type: String },
    #[serde(rename = "url")]
    Url { url: String },
}

/// PDF source variants.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum PdfSource {
    #[serde(rename = "base64")]
    Base64 { data: String, media_type: String },
    #[serde(rename = "url")]
    Url { url: String },
    #[serde(rename = "text")]
    PlainText { data: String, media_type: String },
    #[serde(rename = "content")]
    ContentBlock {
        /// Either a plain string or an array of content blocks.
        content: Value,
    },
}

// ============================================================
// Tool & Tool Choice
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InputSchema {
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub properties: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub required: Option<Vec<String>>,
}

/// Allowed callers for a tool.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum AllowedCaller {
    Direct,
    #[serde(rename = "code_execution_20250825")]
    CodeExecution20250825,
    #[serde(rename = "code_execution_20260120")]
    CodeExecution20260120,
}

/// Generic user-defined tool.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Tool {
    pub name: String,
    pub input_schema: InputSchema,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_callers: Option<Vec<AllowedCaller>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defer_loading: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eager_input_streaming: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_examples: Option<Vec<Value>>,
}

/// Shared fields present on all versioned built-in tools.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BuiltInToolBase {
    pub name: String,
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_callers: Option<Vec<AllowedCaller>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defer_loading: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_examples: Option<Vec<Value>>,
}

/// BashTool_20250124
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BashTool20250124 {
    pub name: String,
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_callers: Option<Vec<AllowedCaller>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defer_loading: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_examples: Option<Vec<Value>>,
}

/// CodeExecutionTool (all versions share the same field set)
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CodeExecutionTool {
    pub name: String,
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_callers: Option<Vec<AllowedCaller>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defer_loading: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

/// MemoryTool_20250818
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemoryTool20250818 {
    pub name: String,
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_callers: Option<Vec<AllowedCaller>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defer_loading: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_examples: Option<Vec<Value>>,
}

/// TextEditor (all versions; TextEditor_20250728 adds max_characters)
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TextEditorTool {
    pub name: String,
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_callers: Option<Vec<AllowedCaller>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defer_loading: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_examples: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_characters: Option<i64>,
}

/// UserLocation for web search tools.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserLocation {
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub city: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub country: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timezone: Option<String>,
}

/// WebSearchTool (all versions share the same field set)
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WebSearchTool {
    pub name: String,
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_callers: Option<Vec<AllowedCaller>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defer_loading: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_uses: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_domains: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_domains: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_location: Option<UserLocation>,
}

/// RequestCitationsConfig — controls whether document citations are enabled.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RequestCitationsConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
}

/// WebFetchTool (all versions share the same field set)
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WebFetchTool {
    pub name: String,
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_callers: Option<Vec<AllowedCaller>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defer_loading: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_uses: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_content_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_domains: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_domains: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub citations: Option<RequestCitationsConfig>,
    /// Only present on WebFetchTool_20260309.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub use_cache: Option<bool>,
}

/// ToolSearchTool (BM25 and Regex versions have identical fields)
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolSearchTool {
    pub name: String,
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_callers: Option<Vec<AllowedCaller>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defer_loading: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

/// Any tool that can appear in the `tools` array.
/// We use `Value` so the gateway can forward arbitrary tool JSON unchanged.
pub type AnyTool = Value;

/// How the model should select which tool to use.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum ToolChoice {
    #[serde(rename = "auto")]
    Auto {
        #[serde(skip_serializing_if = "Option::is_none")]
        disable_parallel_tool_use: Option<bool>,
    },
    #[serde(rename = "any")]
    Any {
        #[serde(skip_serializing_if = "Option::is_none")]
        disable_parallel_tool_use: Option<bool>,
    },
    #[serde(rename = "none")]
    None,
    #[serde(rename = "tool")]
    Tool {
        name: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        disable_parallel_tool_use: Option<bool>,
    },
}

// ============================================================
// Thinking Config
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingDisplayMode {
    Summarized,
    Omitted,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum ThinkingConfig {
    #[serde(rename = "enabled")]
    Enabled {
        budget_tokens: i64,
        #[serde(skip_serializing_if = "Option::is_none")]
        display: Option<ThinkingDisplayMode>,
    },
    #[serde(rename = "disabled")]
    Disabled,
    #[serde(rename = "adaptive")]
    Adaptive {
        #[serde(skip_serializing_if = "Option::is_none")]
        display: Option<ThinkingDisplayMode>,
    },
}

// ============================================================
// Output Config
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum EffortLevel {
    Low,
    Medium,
    High,
    Max,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct JsonOutputFormat {
    pub r#type: String,
    pub schema: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OutputConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<EffortLevel>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<JsonOutputFormat>,
}

// ============================================================
// Citations (response)
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponseCitationsConfig {
    #[serde(default)]
    pub enabled: bool,
}

/// A citation pointing to a character range in a document.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CharLocationCitation {
    pub r#type: String,
    pub cited_text: String,
    pub document_index: i64,
    pub document_title: Option<String>,
    pub start_char_index: i64,
    pub end_char_index: i64,
    pub file_id: Option<String>,
}

/// A citation pointing to a page range in a document.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PageLocationCitation {
    pub r#type: String,
    pub cited_text: String,
    pub document_index: i64,
    pub document_title: Option<String>,
    pub start_page_number: i64,
    pub end_page_number: i64,
    pub file_id: Option<String>,
}

/// A citation pointing to content block range in a document.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ContentBlockLocationCitation {
    pub r#type: String,
    pub cited_text: String,
    pub document_index: i64,
    pub document_title: Option<String>,
    pub start_block_index: i64,
    pub end_block_index: i64,
    pub file_id: Option<String>,
}

/// A citation from a web search result.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WebSearchResultLocationCitation {
    pub r#type: String,
    pub cited_text: String,
    pub encrypted_index: String,
    pub title: Option<String>,
    pub url: String,
}

/// A citation from a search result block.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SearchResultLocationCitation {
    pub r#type: String,
    pub cited_text: String,
    pub search_result_index: i64,
    pub source: String,
    pub title: Option<String>,
    pub start_block_index: i64,
    pub end_block_index: i64,
}

/// Any response citation variant (untagged; discriminate by `type` field).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
#[allow(clippy::enum_variant_names)]
pub enum ResponseCitation {
    CharLocation(CharLocationCitation),
    PageLocation(PageLocationCitation),
    ContentBlockLocation(ContentBlockLocationCitation),
    WebSearchResultLocation(WebSearchResultLocationCitation),
    SearchResultLocation(SearchResultLocationCitation),
}

// ============================================================
// Stop Reason / Refusal
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    EndTurn,
    MaxTokens,
    StopSequence,
    ToolUse,
    PauseTurn,
    Refusal,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RefusalStopDetails {
    pub r#type: String,
    pub category: Option<String>,
    pub explanation: Option<String>,
}

// ============================================================
// Usage
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ServerToolUsage {
    #[serde(default)]
    pub web_search_requests: i64,
    #[serde(default)]
    pub web_fetch_requests: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Usage {
    pub input_tokens: i64,
    pub output_tokens: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read_input_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_creation: Option<CacheCreation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_tool_use: Option<ServerToolUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inference_geo: Option<String>,
}

// ============================================================
// Error codes for tool results
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum BashCodeExecutionErrorCode {
    InvalidToolInput,
    Unavailable,
    TooManyRequests,
    ExecutionTimeExceeded,
    OutputFileTooLarge,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum CodeExecutionErrorCode {
    InvalidToolInput,
    Unavailable,
    TooManyRequests,
    ExecutionTimeExceeded,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TextEditorErrorCode {
    InvalidToolInput,
    Unavailable,
    TooManyRequests,
    ExecutionTimeExceeded,
    FileNotFound,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ToolSearchErrorCode {
    InvalidToolInput,
    Unavailable,
    TooManyRequests,
    ExecutionTimeExceeded,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum WebFetchErrorCode {
    InvalidToolInput,
    UrlTooLong,
    UrlNotAllowed,
    UrlNotAccessible,
    UnsupportedContentType,
    TooManyRequests,
    MaxUsesExceeded,
    Unavailable,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum WebSearchErrorCode {
    InvalidToolInput,
    Unavailable,
    MaxUsesExceeded,
    TooManyRequests,
    QueryTooLong,
    RequestTooLarge,
}

// ============================================================
// Response Content Blocks
// ============================================================

/// A single output block from the model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum ContentBlock {
    #[serde(rename = "text")]
    Text {
        text: String,
        /// Array of ResponseCitation, or null.
        #[serde(skip_serializing_if = "Option::is_none")]
        citations: Option<Value>,
    },
    #[serde(rename = "thinking")]
    Thinking { thinking: String, signature: String },
    #[serde(rename = "redacted_thinking")]
    RedactedThinking { data: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: Value,
        caller: Caller,
    },
    #[serde(rename = "server_tool_use")]
    ServerToolUse {
        id: String,
        name: String,
        input: Value,
        caller: Caller,
    },
    #[serde(rename = "web_search_tool_result")]
    WebSearchToolResult {
        tool_use_id: String,
        /// Either an error or an array of result blocks.
        content: Value,
        caller: Caller,
    },
    #[serde(rename = "web_fetch_tool_result")]
    WebFetchToolResult {
        tool_use_id: String,
        content: Value,
        caller: Caller,
    },
    #[serde(rename = "code_execution_tool_result")]
    CodeExecutionToolResult { tool_use_id: String, content: Value },
    #[serde(rename = "bash_code_execution_tool_result")]
    BashCodeExecutionToolResult { tool_use_id: String, content: Value },
    #[serde(rename = "text_editor_code_execution_tool_result")]
    TextEditorCodeExecutionToolResult { tool_use_id: String, content: Value },
    #[serde(rename = "tool_search_tool_result")]
    ToolSearchToolResult { tool_use_id: String, content: Value },
    #[serde(rename = "container_upload")]
    ContainerUpload { file_id: String },
}

// Standalone response block structs (for direct use outside the enum) -------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponseTextBlock {
    pub r#type: String,
    pub text: String,
    pub citations: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponseThinkingBlock {
    pub r#type: String,
    pub thinking: String,
    pub signature: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponseRedactedThinkingBlock {
    pub r#type: String,
    pub data: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponseToolUseBlock {
    pub r#type: String,
    pub id: String,
    pub name: String,
    pub input: Value,
    pub caller: Caller,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponseToolReferenceBlock {
    pub r#type: String,
    pub tool_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponseWebSearchResultBlock {
    pub r#type: String,
    pub encrypted_content: String,
    pub title: String,
    pub url: String,
    pub page_age: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponseDocumentBlock {
    pub r#type: String,
    pub source: Value,
    pub citations: Option<ResponseCitationsConfig>,
    pub title: Option<String>,
}

// ============================================================
// Request Content Blocks (InputContentBlock)
// ============================================================

/// A single block in a user or assistant message.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum InputContentBlock {
    #[serde(rename = "text")]
    Text {
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        citations: Option<Value>,
    },
    #[serde(rename = "image")]
    Image {
        source: ImageSource,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
    },
    #[serde(rename = "document")]
    Document {
        source: PdfSource,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        context: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        citations: Option<RequestCitationsConfig>,
    },
    #[serde(rename = "search_result")]
    SearchResult {
        source: String,
        title: String,
        content: Vec<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        citations: Option<RequestCitationsConfig>,
    },
    #[serde(rename = "thinking")]
    Thinking { thinking: String, signature: String },
    #[serde(rename = "redacted_thinking")]
    RedactedThinking { data: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        caller: Option<Caller>,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        tool_use_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        content: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
    },
    #[serde(rename = "server_tool_use")]
    ServerToolUse {
        id: String,
        name: String,
        input: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        caller: Option<Caller>,
    },
    #[serde(rename = "web_search_tool_result")]
    WebSearchToolResult {
        tool_use_id: String,
        content: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        caller: Option<Caller>,
    },
    #[serde(rename = "web_fetch_tool_result")]
    WebFetchToolResult {
        tool_use_id: String,
        content: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        caller: Option<Caller>,
    },
    #[serde(rename = "code_execution_tool_result")]
    CodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
    },
    #[serde(rename = "bash_code_execution_tool_result")]
    BashCodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
    },
    #[serde(rename = "text_editor_code_execution_tool_result")]
    TextEditorCodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
    },
    #[serde(rename = "tool_search_tool_result")]
    ToolSearchToolResult {
        tool_use_id: String,
        content: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
    },
    #[serde(rename = "container_upload")]
    ContainerUpload {
        file_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
    },
}

/// Content in a message: either a plain string or an array of blocks.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Blocks(Vec<InputContentBlock>),
}

/// Role of an input message.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum MessageRole {
    User,
    Assistant,
}

/// A single input message in the conversation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InputMessage {
    pub role: MessageRole,
    pub content: MessageContent,
}

// ============================================================
// System Prompt
// ============================================================

/// The system prompt: either a plain string or an array of system blocks.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum SystemPrompt {
    Text(String),
    Blocks(Vec<Value>),
}

// ============================================================
// Metadata
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Metadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
}

// ============================================================
// Container
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Container {
    pub id: String,
    pub expires_at: String,
}

// ============================================================
// Message (response)
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Message {
    pub id: String,
    pub r#type: String,
    /// Always "assistant".
    pub role: String,
    pub content: Vec<ContentBlock>,
    pub model: Model,
    pub stop_reason: Option<StopReason>,
    pub stop_sequence: Option<String>,
    pub usage: Usage,
    pub stop_details: Option<RefusalStopDetails>,
    pub container: Option<Container>,
}

// ============================================================
// Create Message Request
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateMessageParams {
    pub model: Model,
    pub messages: Vec<InputMessage>,
    pub max_tokens: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<SystemPrompt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Metadata>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ThinkingConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<AnyTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_config: Option<OutputConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub container: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inference_geo: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<Value>,
}

// ============================================================
// Count Tokens
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CountMessageTokensParams {
    pub model: Model,
    pub messages: Vec<InputMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<SystemPrompt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ThinkingConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<AnyTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_config: Option<OutputConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CountMessageTokensResponse {
    pub input_tokens: i64,
}

// ============================================================
// Streaming Events
// ============================================================

/// Delta in the body of a text block.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TextDelta {
    pub r#type: String,
    pub text: String,
}

/// Delta for streaming tool input JSON.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InputJsonDelta {
    pub r#type: String,
    pub partial_json: String,
}

/// Delta carrying a thinking string.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ThinkingDelta {
    pub r#type: String,
    pub thinking: String,
}

/// Delta carrying a thinking signature.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SignatureDelta {
    pub r#type: String,
    pub signature: String,
}

/// Delta carrying citations.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CitationsDelta {
    pub r#type: String,
    pub citation: Value,
}

/// Any delta variant for a content block.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum ContentBlockDelta {
    #[serde(rename = "text_delta")]
    Text { text: String },
    #[serde(rename = "input_json_delta")]
    InputJson { partial_json: String },
    #[serde(rename = "thinking_delta")]
    Thinking { thinking: String },
    #[serde(rename = "signature_delta")]
    Signature { signature: String },
    #[serde(rename = "citations_delta")]
    Citations { citation: Value },
}

/// Usage data sent in `message_delta` events.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessageDeltaUsage {
    pub output_tokens: i64,
    pub input_tokens: Option<i64>,
    pub cache_creation_input_tokens: Option<i64>,
    pub cache_read_input_tokens: Option<i64>,
    pub server_tool_use: Option<ServerToolUsage>,
}

/// The delta payload in `message_delta` events.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessageDelta {
    pub stop_reason: Option<StopReason>,
    pub stop_sequence: Option<String>,
    pub stop_details: Option<RefusalStopDetails>,
    pub container: Option<Container>,
}

/// All server-sent streaming event types.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum MessageStreamEvent {
    #[serde(rename = "message_start")]
    MessageStart { message: Message },
    #[serde(rename = "message_delta")]
    MessageDelta {
        delta: MessageDelta,
        usage: MessageDeltaUsage,
    },
    #[serde(rename = "message_stop")]
    MessageStop,
    #[serde(rename = "content_block_start")]
    ContentBlockStart {
        index: i64,
        content_block: ContentBlock,
    },
    #[serde(rename = "content_block_delta")]
    ContentBlockDelta {
        index: i64,
        delta: ContentBlockDelta,
    },
    #[serde(rename = "content_block_stop")]
    ContentBlockStop { index: i64 },
}

// ============================================================
// Message Batches
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RequestCounts {
    #[serde(default)]
    pub canceled: i64,
    #[serde(default)]
    pub errored: i64,
    #[serde(default)]
    pub expired: i64,
    #[serde(default)]
    pub processing: i64,
    #[serde(default)]
    pub succeeded: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessageBatch {
    pub id: String,
    pub r#type: String,
    pub processing_status: String,
    pub request_counts: RequestCounts,
    pub created_at: String,
    pub expires_at: String,
    pub archived_at: Option<String>,
    pub cancel_initiated_at: Option<String>,
    pub ended_at: Option<String>,
    pub results_url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessageBatchIndividualRequestParams {
    pub custom_id: String,
    pub params: CreateMessageParams,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateMessageBatchParams {
    pub requests: Vec<MessageBatchIndividualRequestParams>,
}

/// The result of a single batch request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum BatchResult {
    #[serde(rename = "succeeded")]
    Succeeded { message: Box<Message> },
    #[serde(rename = "errored")]
    Errored { error: ErrorResponse },
    #[serde(rename = "canceled")]
    Canceled,
    #[serde(rename = "expired")]
    Expired,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessageBatchIndividualResponse {
    pub custom_id: String,
    pub result: BatchResult,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ListMessageBatchesResponse {
    pub data: Vec<MessageBatch>,
    pub first_id: Option<String>,
    pub last_id: Option<String>,
    pub has_more: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeleteMessageBatchResponse {
    pub id: String,
    pub r#type: String,
}

// ============================================================
// Files
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FileMetadataSchema {
    pub id: String,
    pub r#type: String,
    pub filename: String,
    pub created_at: String,
    pub size_bytes: i64,
    pub mime_type: String,
    #[serde(default)]
    pub downloadable: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FileListResponse {
    pub data: Vec<FileMetadataSchema>,
    pub has_more: Option<bool>,
    pub first_id: Option<String>,
    pub last_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FileDeleteResponse {
    pub id: String,
    /// Always `"file_deleted"`.
    pub r#type: String,
}

// ============================================================
// Legacy Text Completion
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CompletionRequest {
    pub model: Model,
    pub prompt: String,
    pub max_tokens_to_sample: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Metadata>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CompletionResponse {
    pub id: String,
    pub r#type: String,
    pub completion: String,
    pub model: Model,
    pub stop_reason: Option<String>,
}

// ============================================================
// Skills
// ============================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Skill {
    pub id: String,
    pub r#type: String,
    pub source: String,
    pub created_at: String,
    pub updated_at: String,
    pub display_title: Option<String>,
    pub latest_version: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SkillVersion {
    pub id: String,
    pub r#type: String,
    pub skill_id: String,
    pub version: String,
    pub name: String,
    pub description: String,
    pub directory: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ListSkillsResponse {
    pub data: Vec<Skill>,
    pub has_more: bool,
    pub next_page: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ListSkillVersionsResponse {
    pub data: Vec<SkillVersion>,
    pub has_more: bool,
    pub next_page: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeleteSkillResponse {
    pub id: String,
    pub r#type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeleteSkillVersionResponse {
    pub id: String,
    pub r#type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateSkillParams {
    pub display_title: Option<String>,
    /// Multipart file uploads; represented as Value for HTTP layer.
    pub files: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateSkillVersionParams {
    pub files: Option<Value>,
}

// Skill response type aliases
// These schema names in the spec map 1:1 to the base Skill / SkillVersion structs.
pub type CreateSkillResponse = Skill;
pub type GetSkillResponse = Skill;
pub type CreateSkillVersionResponse = SkillVersion;
pub type GetSkillVersionResponse = SkillVersion;

// AnthropicBeta header value type
pub type AnthropicBeta = String;

// ============================================================
// Tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn roundtrip<T: Serialize + for<'de> Deserialize<'de> + std::fmt::Debug + PartialEq>(
        value: &T,
    ) {
        let json = serde_json::to_string(value).expect("serialize");
        let back: T = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(value, &back);
    }

    fn assert_json<T: Serialize>(value: &T, expected: Value) {
        let actual: Value = serde_json::to_value(value).expect("to_value");
        assert_eq!(actual, expected);
    }

    // ----- Error Types -----

    #[test]
    fn error_detail_invalid_request_roundtrip() {
        let v = ErrorDetail::InvalidRequest {
            message: "Bad param".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "invalid_request_error", "message": "Bad param"}),
        );
    }

    #[test]
    fn error_detail_authentication_roundtrip() {
        let v = ErrorDetail::Authentication {
            message: "Auth error".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "authentication_error", "message": "Auth error"}),
        );
    }

    #[test]
    fn error_detail_rate_limit_roundtrip() {
        let v = ErrorDetail::RateLimit {
            message: "Rate limited".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "rate_limit_error", "message": "Rate limited"}),
        );
    }

    #[test]
    fn error_detail_overloaded_roundtrip() {
        let v = ErrorDetail::Overloaded {
            message: "Overloaded".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "overloaded_error", "message": "Overloaded"}),
        );
    }

    #[test]
    fn error_response_roundtrip() {
        let v = ErrorResponse {
            error: ErrorDetail::InvalidRequest {
                message: "Bad input".into(),
            },
            request_id: Some("req_abc123".into()),
            r#type: Some("error".into()),
        };
        roundtrip(&v);
    }

    #[test]
    fn error_response_no_request_id() {
        let v = ErrorResponse {
            error: ErrorDetail::NotFound {
                message: "Not found".into(),
            },
            request_id: None,
            r#type: None,
        };
        let json: Value = serde_json::to_value(&v).unwrap();
        assert!(!json.as_object().unwrap().contains_key("request_id"));
    }

    #[test]
    fn error_type_serializes_snake_case() {
        assert_json(
            &ErrorType::InvalidRequestError,
            json!("invalid_request_error"),
        );
        assert_json(
            &ErrorType::AuthenticationError,
            json!("authentication_error"),
        );
        assert_json(&ErrorType::BillingError, json!("billing_error"));
    }

    // ----- Caller -----

    #[test]
    fn caller_direct_roundtrip() {
        let v = Caller::Direct;
        roundtrip(&v);
        assert_json(&v, json!({"type": "direct"}));
    }

    #[test]
    fn caller_code_execution_20250825_roundtrip() {
        let v = Caller::CodeExecution20250825 {
            tool_id: "tool_xyz".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "code_execution_20250825", "tool_id": "tool_xyz"}),
        );
    }

    #[test]
    fn caller_code_execution_20260120_roundtrip() {
        let v = Caller::CodeExecution20260120 {
            tool_id: "tool_abc".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "code_execution_20260120", "tool_id": "tool_abc"}),
        );
    }

    // ----- Cache -----

    #[test]
    fn cache_control_ephemeral_roundtrip() {
        let v = CacheControlEphemeral {
            r#type: "ephemeral".into(),
            ttl: Some("5m".into()),
        };
        roundtrip(&v);
    }

    #[test]
    fn cache_control_ephemeral_no_ttl() {
        let v = CacheControlEphemeral {
            r#type: "ephemeral".into(),
            ttl: None,
        };
        let json: Value = serde_json::to_value(&v).unwrap();
        assert!(!json.as_object().unwrap().contains_key("ttl"));
    }

    #[test]
    fn cache_creation_roundtrip() {
        let v = CacheCreation {
            ephemeral_1h_input_tokens: 100,
            ephemeral_5m_input_tokens: 50,
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"ephemeral_1h_input_tokens": 100, "ephemeral_5m_input_tokens": 50}),
        );
    }

    // ----- Image / PDF Sources -----

    #[test]
    fn image_source_base64_roundtrip() {
        let v = ImageSource::Base64 {
            data: "abc123==".into(),
            media_type: "image/png".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "base64", "data": "abc123==", "media_type": "image/png"}),
        );
    }

    #[test]
    fn image_source_url_roundtrip() {
        let v = ImageSource::Url {
            url: "https://example.com/img.png".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "url", "url": "https://example.com/img.png"}),
        );
    }

    #[test]
    fn pdf_source_base64_roundtrip() {
        let v = PdfSource::Base64 {
            data: "pdf_data".into(),
            media_type: "application/pdf".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "base64", "data": "pdf_data", "media_type": "application/pdf"}),
        );
    }

    #[test]
    fn pdf_source_url_roundtrip() {
        let v = PdfSource::Url {
            url: "https://example.com/doc.pdf".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "url", "url": "https://example.com/doc.pdf"}),
        );
    }

    #[test]
    fn pdf_source_plain_text_roundtrip() {
        let v = PdfSource::PlainText {
            data: "Hello world".into(),
            media_type: "text/plain".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "text", "data": "Hello world", "media_type": "text/plain"}),
        );
    }

    // ----- Tool Choice -----

    #[test]
    fn tool_choice_auto_roundtrip() {
        let v = ToolChoice::Auto {
            disable_parallel_tool_use: None,
        };
        roundtrip(&v);
        assert_json(&v, json!({"type": "auto"}));
    }

    #[test]
    fn tool_choice_auto_with_flag_roundtrip() {
        let v = ToolChoice::Auto {
            disable_parallel_tool_use: Some(true),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "auto", "disable_parallel_tool_use": true}),
        );
    }

    #[test]
    fn tool_choice_none_roundtrip() {
        let v = ToolChoice::None;
        roundtrip(&v);
        assert_json(&v, json!({"type": "none"}));
    }

    #[test]
    fn tool_choice_tool_roundtrip() {
        let v = ToolChoice::Tool {
            name: "my_tool".into(),
            disable_parallel_tool_use: None,
        };
        roundtrip(&v);
        assert_json(&v, json!({"type": "tool", "name": "my_tool"}));
    }

    #[test]
    fn tool_choice_any_roundtrip() {
        let v = ToolChoice::Any {
            disable_parallel_tool_use: Some(false),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "any", "disable_parallel_tool_use": false}),
        );
    }

    // ----- Input Schema / Tool -----

    #[test]
    fn input_schema_roundtrip() {
        let v = InputSchema {
            r#type: "object".into(),
            properties: Some(json!({"location": {"type": "string"}})),
            required: Some(vec!["location".into()]),
        };
        roundtrip(&v);
    }

    #[test]
    fn tool_roundtrip() {
        let v = Tool {
            name: "get_weather".into(),
            description: Some("Returns weather info".into()),
            input_schema: InputSchema {
                r#type: "object".into(),
                properties: Some(json!({"city": {"type": "string"}})),
                required: None,
            },
            r#type: None,
            cache_control: None,
            allowed_callers: None,
            defer_loading: None,
            strict: None,
            eager_input_streaming: None,
            input_examples: None,
        };
        roundtrip(&v);
    }

    #[test]
    fn tool_optional_fields_absent_when_none() {
        let v = Tool {
            name: "noop".into(),
            description: None,
            input_schema: InputSchema {
                r#type: "object".into(),
                properties: None,
                required: None,
            },
            r#type: None,
            cache_control: None,
            allowed_callers: None,
            defer_loading: None,
            strict: None,
            eager_input_streaming: None,
            input_examples: None,
        };
        let json: Value = serde_json::to_value(&v).unwrap();
        assert!(!json.as_object().unwrap().contains_key("description"));
        assert!(!json.as_object().unwrap().contains_key("cache_control"));
    }

    // ----- Thinking Config -----

    #[test]
    fn thinking_config_enabled_roundtrip() {
        let v = ThinkingConfig::Enabled {
            budget_tokens: 1024,
            display: None,
        };
        roundtrip(&v);
        assert_json(&v, json!({"type": "enabled", "budget_tokens": 1024}));
    }

    #[test]
    fn thinking_config_enabled_with_display_roundtrip() {
        let v = ThinkingConfig::Enabled {
            budget_tokens: 512,
            display: Some(ThinkingDisplayMode::Summarized),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "enabled", "budget_tokens": 512, "display": "summarized"}),
        );
    }

    #[test]
    fn thinking_config_disabled_roundtrip() {
        let v = ThinkingConfig::Disabled;
        roundtrip(&v);
        assert_json(&v, json!({"type": "disabled"}));
    }

    #[test]
    fn thinking_config_adaptive_roundtrip() {
        let v = ThinkingConfig::Adaptive { display: None };
        roundtrip(&v);
        assert_json(&v, json!({"type": "adaptive"}));
    }

    #[test]
    fn thinking_display_mode_serializes() {
        assert_json(&ThinkingDisplayMode::Summarized, json!("summarized"));
        assert_json(&ThinkingDisplayMode::Omitted, json!("omitted"));
    }

    // ----- Output Config -----

    #[test]
    fn output_config_roundtrip() {
        let v = OutputConfig {
            effort: Some(EffortLevel::High),
            format: None,
        };
        roundtrip(&v);
        assert_json(&v, json!({"effort": "high"}));
    }

    #[test]
    fn output_config_with_json_format_roundtrip() {
        let v = OutputConfig {
            effort: None,
            format: Some(JsonOutputFormat {
                r#type: "json".into(),
                schema: json!({"type": "object"}),
            }),
        };
        roundtrip(&v);
    }

    #[test]
    fn effort_level_serializes() {
        assert_json(&EffortLevel::Low, json!("low"));
        assert_json(&EffortLevel::Medium, json!("medium"));
        assert_json(&EffortLevel::High, json!("high"));
        assert_json(&EffortLevel::Max, json!("max"));
    }

    // ----- Stop Reason -----

    #[test]
    fn stop_reason_serializes() {
        assert_json(&StopReason::EndTurn, json!("end_turn"));
        assert_json(&StopReason::MaxTokens, json!("max_tokens"));
        assert_json(&StopReason::StopSequence, json!("stop_sequence"));
        assert_json(&StopReason::ToolUse, json!("tool_use"));
        assert_json(&StopReason::PauseTurn, json!("pause_turn"));
        assert_json(&StopReason::Refusal, json!("refusal"));
    }

    // ----- Usage -----

    #[test]
    fn usage_roundtrip() {
        let v = Usage {
            input_tokens: 100,
            output_tokens: 50,
            cache_creation_input_tokens: Some(10),
            cache_read_input_tokens: Some(5),
            cache_creation: None,
            server_tool_use: None,
            service_tier: Some("standard".into()),
            inference_geo: None,
        };
        roundtrip(&v);
    }

    #[test]
    fn usage_minimal_roundtrip() {
        let v = Usage {
            input_tokens: 10,
            output_tokens: 5,
            cache_creation_input_tokens: None,
            cache_read_input_tokens: None,
            cache_creation: None,
            server_tool_use: None,
            service_tier: None,
            inference_geo: None,
        };
        let json_val: Value = serde_json::to_value(&v).unwrap();
        assert!(
            !json_val
                .as_object()
                .unwrap()
                .contains_key("cache_creation_input_tokens")
        );
        assert!(
            !json_val
                .as_object()
                .unwrap()
                .contains_key("server_tool_use")
        );
    }

    #[test]
    fn server_tool_usage_roundtrip() {
        let v = ServerToolUsage {
            web_search_requests: 3,
            web_fetch_requests: 1,
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"web_search_requests": 3, "web_fetch_requests": 1}),
        );
    }

    // ----- Content Blocks -----

    #[test]
    fn content_block_text_roundtrip() {
        let v = ContentBlock::Text {
            text: "Hello, Claude!".into(),
            citations: None,
        };
        roundtrip(&v);
        assert_json(&v, json!({"type": "text", "text": "Hello, Claude!"}));
    }

    #[test]
    fn content_block_thinking_roundtrip() {
        let v = ContentBlock::Thinking {
            thinking: "Let me reason...".into(),
            signature: "sig_abc".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "thinking", "thinking": "Let me reason...", "signature": "sig_abc"}),
        );
    }

    #[test]
    fn content_block_redacted_thinking_roundtrip() {
        let v = ContentBlock::RedactedThinking {
            data: "encrypted_thinking".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "redacted_thinking", "data": "encrypted_thinking"}),
        );
    }

    #[test]
    fn content_block_tool_use_roundtrip() {
        let v = ContentBlock::ToolUse {
            id: "toolu_01".into(),
            name: "search".into(),
            input: json!({"query": "rust serde"}),
            caller: Caller::Direct,
        };
        roundtrip(&v);
    }

    #[test]
    fn content_block_container_upload_roundtrip() {
        let v = ContentBlock::ContainerUpload {
            file_id: "file_001".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "container_upload", "file_id": "file_001"}),
        );
    }

    // ----- Input Content Blocks -----

    #[test]
    fn input_content_block_text_roundtrip() {
        let v = InputContentBlock::Text {
            text: "What is the weather?".into(),
            cache_control: None,
            citations: None,
        };
        roundtrip(&v);
        assert_json(&v, json!({"type": "text", "text": "What is the weather?"}));
    }

    #[test]
    fn input_content_block_image_roundtrip() {
        let v = InputContentBlock::Image {
            source: ImageSource::Url {
                url: "https://example.com/cat.jpg".into(),
            },
            cache_control: None,
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "image", "source": {"type": "url", "url": "https://example.com/cat.jpg"}}),
        );
    }

    #[test]
    fn input_content_block_tool_result_roundtrip() {
        let v = InputContentBlock::ToolResult {
            tool_use_id: "toolu_01".into(),
            content: Some(json!("The weather is sunny.")),
            is_error: None,
            cache_control: None,
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "tool_result", "tool_use_id": "toolu_01", "content": "The weather is sunny."}),
        );
    }

    #[test]
    fn input_content_block_thinking_roundtrip() {
        let v = InputContentBlock::Thinking {
            thinking: "Analysis...".into(),
            signature: "sig_123".into(),
        };
        roundtrip(&v);
    }

    #[test]
    fn input_content_block_redacted_roundtrip() {
        let v = InputContentBlock::RedactedThinking {
            data: "redacted".into(),
        };
        roundtrip(&v);
        assert_json(&v, json!({"type": "redacted_thinking", "data": "redacted"}));
    }

    // ----- Message Content -----

    #[test]
    fn message_content_text_roundtrip() {
        let v = MessageContent::Text("Hello".into());
        roundtrip(&v);
        assert_json(&v, json!("Hello"));
    }

    #[test]
    fn message_content_blocks_roundtrip() {
        let v = MessageContent::Blocks(vec![InputContentBlock::Text {
            text: "Hi".into(),
            cache_control: None,
            citations: None,
        }]);
        roundtrip(&v);
    }

    // ----- InputMessage -----

    #[test]
    fn input_message_user_text_roundtrip() {
        let v = InputMessage {
            role: MessageRole::User,
            content: MessageContent::Text("Hello".into()),
        };
        roundtrip(&v);
        assert_json(&v, json!({"role": "user", "content": "Hello"}));
    }

    #[test]
    fn input_message_assistant_blocks_roundtrip() {
        let v = InputMessage {
            role: MessageRole::Assistant,
            content: MessageContent::Blocks(vec![InputContentBlock::Text {
                text: "Sure!".into(),
                cache_control: None,
                citations: None,
            }]),
        };
        roundtrip(&v);
    }

    // ----- CreateMessageParams -----

    #[test]
    fn create_message_params_minimal_roundtrip() {
        let v = CreateMessageParams {
            model: "claude-sonnet-4-6".into(),
            messages: vec![InputMessage {
                role: MessageRole::User,
                content: MessageContent::Text("Hello".into()),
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
        };
        roundtrip(&v);
    }

    #[test]
    fn create_message_params_with_tools_roundtrip() {
        let v = CreateMessageParams {
            model: "claude-sonnet-4-6".into(),
            messages: vec![InputMessage {
                role: MessageRole::User,
                content: MessageContent::Text("Search for something".into()),
            }],
            max_tokens: 2048,
            system: Some(SystemPrompt::Text("You are a helpful assistant.".into())),
            metadata: Some(Metadata {
                user_id: Some("user_123".into()),
            }),
            stop_sequences: Some(vec!["STOP".into()]),
            stream: Some(false),
            temperature: Some(0.7),
            top_k: None,
            top_p: None,
            thinking: Some(ThinkingConfig::Enabled {
                budget_tokens: 512,
                display: None,
            }),
            tools: Some(vec![json!({
                "name": "web_search",
                "type": "web_search_20250305",
                "max_uses": 5
            })]),
            tool_choice: Some(ToolChoice::Auto {
                disable_parallel_tool_use: None,
            }),
            output_config: None,
            service_tier: None,
            container: None,
            inference_geo: None,
            cache_control: None,
        };
        roundtrip(&v);
    }

    #[test]
    fn create_message_params_optional_fields_absent() {
        let v = CreateMessageParams {
            model: "claude-haiku-4-5".into(),
            messages: vec![],
            max_tokens: 100,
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
        };
        let json_val: Value = serde_json::to_value(&v).unwrap();
        let obj = json_val.as_object().unwrap();
        assert!(!obj.contains_key("system"));
        assert!(!obj.contains_key("metadata"));
        assert!(!obj.contains_key("thinking"));
        assert!(!obj.contains_key("tools"));
    }

    // ----- Count Tokens -----

    #[test]
    fn count_message_tokens_params_roundtrip() {
        let v = CountMessageTokensParams {
            model: "claude-sonnet-4-6".into(),
            messages: vec![InputMessage {
                role: MessageRole::User,
                content: MessageContent::Text("Count me".into()),
            }],
            system: None,
            thinking: None,
            tools: None,
            tool_choice: None,
            output_config: None,
            cache_control: None,
        };
        roundtrip(&v);
    }

    #[test]
    fn count_message_tokens_response_roundtrip() {
        let v = CountMessageTokensResponse { input_tokens: 42 };
        roundtrip(&v);
        assert_json(&v, json!({"input_tokens": 42}));
    }

    // ----- Message (response) -----

    #[test]
    fn message_roundtrip() {
        let v = Message {
            id: "msg_001".into(),
            r#type: "message".into(),
            role: "assistant".into(),
            model: "claude-sonnet-4-6".into(),
            content: vec![ContentBlock::Text {
                text: "Hi there!".into(),
                citations: None,
            }],
            stop_reason: Some(StopReason::EndTurn),
            stop_sequence: None,
            stop_details: None,
            container: None,
            usage: Usage {
                input_tokens: 10,
                output_tokens: 5,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: None,
                cache_creation: None,
                server_tool_use: None,
                service_tier: None,
                inference_geo: None,
            },
        };
        roundtrip(&v);
    }

    // ----- Streaming Events -----

    #[test]
    fn content_block_delta_text_roundtrip() {
        let v = ContentBlockDelta::Text {
            text: "Hello".into(),
        };
        roundtrip(&v);
        assert_json(&v, json!({"type": "text_delta", "text": "Hello"}));
    }

    #[test]
    fn content_block_delta_input_json_roundtrip() {
        let v = ContentBlockDelta::InputJson {
            partial_json: r#"{"key":"#.into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "input_json_delta", "partial_json": r#"{"key":"#}),
        );
    }

    #[test]
    fn content_block_delta_thinking_roundtrip() {
        let v = ContentBlockDelta::Thinking {
            thinking: "I think...".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "thinking_delta", "thinking": "I think..."}),
        );
    }

    #[test]
    fn content_block_delta_signature_roundtrip() {
        let v = ContentBlockDelta::Signature {
            signature: "ABC123".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"type": "signature_delta", "signature": "ABC123"}),
        );
    }

    #[test]
    fn message_stream_event_start_roundtrip() {
        let v = MessageStreamEvent::MessageStart {
            message: Message {
                id: "msg_1".into(),
                r#type: "message".into(),
                role: "assistant".into(),
                model: "claude-sonnet-4-6".into(),
                content: vec![],
                stop_reason: None,
                stop_sequence: None,
                stop_details: None,
                container: None,
                usage: Usage {
                    input_tokens: 5,
                    output_tokens: 0,
                    cache_creation_input_tokens: None,
                    cache_read_input_tokens: None,
                    cache_creation: None,
                    server_tool_use: None,
                    service_tier: None,
                    inference_geo: None,
                },
            },
        };
        roundtrip(&v);
    }

    #[test]
    fn message_stream_event_message_stop() {
        let v = MessageStreamEvent::MessageStop;
        roundtrip(&v);
        assert_json(&v, json!({"type": "message_stop"}));
    }

    #[test]
    fn message_stream_event_content_block_start() {
        let v = MessageStreamEvent::ContentBlockStart {
            index: 0,
            content_block: ContentBlock::Text {
                text: String::new(),
                citations: None,
            },
        };
        roundtrip(&v);
    }

    #[test]
    fn message_stream_event_content_block_delta() {
        let v = MessageStreamEvent::ContentBlockDelta {
            index: 0,
            delta: ContentBlockDelta::Text {
                text: "Hello".into(),
            },
        };
        roundtrip(&v);
    }

    #[test]
    fn message_stream_event_content_block_stop() {
        let v = MessageStreamEvent::ContentBlockStop { index: 0 };
        roundtrip(&v);
        assert_json(&v, json!({"type": "content_block_stop", "index": 0}));
    }

    // ----- Message Batches -----

    #[test]
    fn request_counts_roundtrip() {
        let v = RequestCounts {
            canceled: 0,
            errored: 2,
            expired: 1,
            processing: 10,
            succeeded: 100,
        };
        roundtrip(&v);
    }

    #[test]
    fn message_batch_roundtrip() {
        let v = MessageBatch {
            id: "msgbatch_001".into(),
            r#type: "message_batch".into(),
            processing_status: "in_progress".into(),
            request_counts: RequestCounts {
                canceled: 0,
                errored: 0,
                expired: 0,
                processing: 5,
                succeeded: 10,
            },
            created_at: "2024-01-01T00:00:00Z".into(),
            expires_at: "2024-01-02T00:00:00Z".into(),
            archived_at: None,
            cancel_initiated_at: None,
            ended_at: None,
            results_url: Some(
                "https://api.anthropic.com/v1/messages/batches/msgbatch_001/results".into(),
            ),
        };
        roundtrip(&v);
    }

    #[test]
    fn create_message_batch_params_roundtrip() {
        let v = CreateMessageBatchParams {
            requests: vec![MessageBatchIndividualRequestParams {
                custom_id: "req_001".into(),
                params: CreateMessageParams {
                    model: "claude-sonnet-4-6".into(),
                    messages: vec![InputMessage {
                        role: MessageRole::User,
                        content: MessageContent::Text("Hello".into()),
                    }],
                    max_tokens: 100,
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
                },
            }],
        };
        roundtrip(&v);
    }

    #[test]
    fn batch_result_succeeded_roundtrip() {
        let v = BatchResult::Succeeded {
            message: Box::new(Message {
                id: "msg_001".into(),
                r#type: "message".into(),
                role: "assistant".into(),
                model: "claude-sonnet-4-6".into(),
                content: vec![ContentBlock::Text {
                    text: "Result".into(),
                    citations: None,
                }],
                stop_reason: Some(StopReason::EndTurn),
                stop_sequence: None,
                stop_details: None,
                container: None,
                usage: Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                    cache_creation_input_tokens: None,
                    cache_read_input_tokens: None,
                    cache_creation: None,
                    server_tool_use: None,
                    service_tier: None,
                    inference_geo: None,
                },
            }),
        };
        roundtrip(&v);
    }

    #[test]
    fn batch_result_canceled_roundtrip() {
        let v = BatchResult::Canceled;
        roundtrip(&v);
        assert_json(&v, json!({"type": "canceled"}));
    }

    #[test]
    fn batch_result_expired_roundtrip() {
        let v = BatchResult::Expired;
        roundtrip(&v);
        assert_json(&v, json!({"type": "expired"}));
    }

    #[test]
    fn batch_result_errored_roundtrip() {
        let v = BatchResult::Errored {
            error: ErrorResponse {
                error: ErrorDetail::RateLimit {
                    message: "Rate limited".into(),
                },
                request_id: None,
                r#type: None,
            },
        };
        roundtrip(&v);
    }

    #[test]
    fn message_batch_individual_response_roundtrip() {
        let v = MessageBatchIndividualResponse {
            custom_id: "req_42".into(),
            result: BatchResult::Canceled,
        };
        roundtrip(&v);
    }

    #[test]
    fn list_message_batches_response_roundtrip() {
        let v = ListMessageBatchesResponse {
            data: vec![],
            first_id: Some("msgbatch_first".into()),
            last_id: Some("msgbatch_last".into()),
            has_more: false,
        };
        roundtrip(&v);
    }

    #[test]
    fn delete_message_batch_response_roundtrip() {
        let v = DeleteMessageBatchResponse {
            id: "msgbatch_001".into(),
            r#type: "message_batch_deleted".into(),
        };
        roundtrip(&v);
        assert_json(
            &v,
            json!({"id": "msgbatch_001", "type": "message_batch_deleted"}),
        );
    }

    // ----- Files -----

    #[test]
    fn file_metadata_roundtrip() {
        let v = FileMetadataSchema {
            id: "file_001".into(),
            r#type: "file".into(),
            filename: "data.jsonl".into(),
            created_at: "2024-01-01T00:00:00Z".into(),
            size_bytes: 1024,
            mime_type: "application/jsonl".into(),
            downloadable: true,
        };
        roundtrip(&v);
    }

    #[test]
    fn file_list_response_roundtrip() {
        let v = FileListResponse {
            data: vec![FileMetadataSchema {
                id: "file_001".into(),
                r#type: "file".into(),
                filename: "test.txt".into(),
                created_at: "2024-01-01T00:00:00Z".into(),
                size_bytes: 256,
                mime_type: "text/plain".into(),
                downloadable: false,
            }],
            has_more: Some(false),
            first_id: Some("file_001".into()),
            last_id: Some("file_001".into()),
        };
        roundtrip(&v);
    }

    #[test]
    fn file_delete_response_roundtrip() {
        let v = FileDeleteResponse {
            id: "file_001".into(),
            r#type: "file_deleted".into(),
        };
        roundtrip(&v);
    }

    // ----- Models -----

    #[test]
    fn capability_support_roundtrip() {
        let v = CapabilitySupport { supported: true };
        roundtrip(&v);
        assert_json(&v, json!({"supported": true}));
    }

    #[test]
    fn model_info_roundtrip() {
        let v = ModelInfo {
            id: "claude-sonnet-4-6".into(),
            display_name: "Claude Sonnet 4.6".into(),
            created_at: "2024-01-01T00:00:00Z".into(),
            r#type: "model".into(),
            capabilities: None,
            max_input_tokens: Some(200000),
            max_tokens: Some(8192),
        };
        roundtrip(&v);
    }

    #[test]
    fn list_models_response_roundtrip() {
        let v = ListModelsResponse {
            data: vec![ModelInfo {
                id: "claude-haiku-4-5".into(),
                display_name: "Claude Haiku 4.5".into(),
                created_at: "2024-01-01T00:00:00Z".into(),
                r#type: "model".into(),
                capabilities: None,
                max_input_tokens: None,
                max_tokens: None,
            }],
            first_id: Some("claude-haiku-4-5".into()),
            last_id: Some("claude-haiku-4-5".into()),
            has_more: false,
        };
        roundtrip(&v);
    }

    // ----- Completion (legacy) -----

    #[test]
    fn completion_request_roundtrip() {
        let v = CompletionRequest {
            model: "claude-3-haiku-20240307".into(),
            prompt: "\n\nHuman: Hello\n\nAssistant:".into(),
            max_tokens_to_sample: 256,
            metadata: None,
            stop_sequences: Some(vec!["\n\nHuman:".into()]),
            stream: None,
            temperature: Some(1.0),
            top_k: None,
            top_p: None,
        };
        roundtrip(&v);
    }

    #[test]
    fn completion_response_roundtrip() {
        let v = CompletionResponse {
            id: "compl_001".into(),
            r#type: "completion".into(),
            completion: " Hello! How can I help?".into(),
            model: "claude-3-haiku-20240307".into(),
            stop_reason: Some("stop_sequence".into()),
        };
        roundtrip(&v);
    }

    // ----- Skills -----

    #[test]
    fn skill_roundtrip() {
        let v = Skill {
            id: "skill_001".into(),
            r#type: "skill".into(),
            source: "github".into(),
            created_at: "2024-01-01T00:00:00Z".into(),
            updated_at: "2024-01-02T00:00:00Z".into(),
            display_title: Some("My Skill".into()),
            latest_version: Some("v1.0.0".into()),
        };
        roundtrip(&v);
    }

    #[test]
    fn skill_version_roundtrip() {
        let v = SkillVersion {
            id: "skillver_001".into(),
            r#type: "skill_version".into(),
            skill_id: "skill_001".into(),
            version: "1.0.0".into(),
            name: "my-skill".into(),
            description: "A test skill".into(),
            directory: "/skills/my-skill".into(),
            created_at: "2024-01-01T00:00:00Z".into(),
        };
        roundtrip(&v);
    }

    #[test]
    fn list_skills_response_roundtrip() {
        let v = ListSkillsResponse {
            data: vec![],
            has_more: false,
            next_page: None,
        };
        roundtrip(&v);
    }

    #[test]
    fn delete_skill_response_roundtrip() {
        let v = DeleteSkillResponse {
            id: "skill_001".into(),
            r#type: "skill_deleted".into(),
        };
        roundtrip(&v);
        assert_json(&v, json!({"id": "skill_001", "type": "skill_deleted"}));
    }

    // ----- Refusal Stop Details -----

    #[test]
    fn refusal_stop_details_roundtrip() {
        let v = RefusalStopDetails {
            r#type: "refusal".into(),
            category: Some("harmful_content".into()),
            explanation: Some("Request violates usage policy".into()),
        };
        roundtrip(&v);
    }

    // ----- Error codes -----

    #[test]
    fn bash_error_code_serializes() {
        assert_json(
            &BashCodeExecutionErrorCode::ExecutionTimeExceeded,
            json!("execution_time_exceeded"),
        );
        assert_json(
            &BashCodeExecutionErrorCode::OutputFileTooLarge,
            json!("output_file_too_large"),
        );
    }

    #[test]
    fn web_fetch_error_code_serializes() {
        assert_json(&WebFetchErrorCode::UrlTooLong, json!("url_too_long"));
        assert_json(
            &WebFetchErrorCode::UnsupportedContentType,
            json!("unsupported_content_type"),
        );
        assert_json(
            &WebFetchErrorCode::MaxUsesExceeded,
            json!("max_uses_exceeded"),
        );
    }

    #[test]
    fn web_search_error_code_serializes() {
        assert_json(&WebSearchErrorCode::QueryTooLong, json!("query_too_long"));
        assert_json(
            &WebSearchErrorCode::RequestTooLarge,
            json!("request_too_large"),
        );
    }

    // ----- Deserialization from real-world JSON blobs -----

    #[test]
    fn deserialize_message_from_api_json() {
        let json_str = r#"{
            "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "Hi! My name is Claude."}],
            "model": "claude-sonnet-4-6",
            "stop_reason": "end_turn",
            "stop_sequence": null,
            "usage": {"input_tokens": 25, "output_tokens": 13}
        }"#;
        let msg: Message = serde_json::from_str(json_str).expect("deserialize message");
        assert_eq!(msg.id, "msg_01XFDUDYJgAACzvnptvVoYEL");
        assert_eq!(msg.stop_reason, Some(StopReason::EndTurn));
        assert_eq!(msg.usage.input_tokens, 25);
        assert_eq!(msg.usage.output_tokens, 13);
        if let ContentBlock::Text { text, .. } = &msg.content[0] {
            assert_eq!(text, "Hi! My name is Claude.");
        } else {
            panic!("Expected text block");
        }
    }

    #[test]
    fn deserialize_error_response_from_api_json() {
        let json_str = r#"{
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "max_tokens: field required"
            }
        }"#;
        let err: ErrorResponse = serde_json::from_str(json_str).expect("deserialize error");
        match &err.error {
            ErrorDetail::InvalidRequest { message } => {
                assert_eq!(message, "max_tokens: field required");
            }
            _ => panic!("Wrong error type"),
        }
    }

    #[test]
    fn deserialize_stream_events() {
        let events = vec![
            r#"{"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "content": [], "model": "claude-sonnet-4-6", "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 5, "output_tokens": 0}}}"#,
            r#"{"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}"#,
            r#"{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}}"#,
            r#"{"type": "content_block_stop", "index": 0}"#,
            r#"{"type": "message_stop"}"#,
        ];
        for event_json in events {
            let _: MessageStreamEvent =
                serde_json::from_str(event_json).expect("deserialize stream event");
        }
    }

    #[test]
    fn deserialize_batch_result_variants() {
        let succeeded = r#"{"custom_id":"r1","result":{"type":"succeeded","message":{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"text","text":"Hi"}],"model":"claude-sonnet-4-6","stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":5,"output_tokens":2}}}}"#;
        let canceled = r#"{"custom_id":"r2","result":{"type":"canceled"}}"#;
        let expired = r#"{"custom_id":"r3","result":{"type":"expired"}}"#;
        let errored = r#"{"custom_id":"r4","result":{"type":"errored","error":{"type":"error","error":{"type":"rate_limit_error","message":"Rate limited"}}}}"#;

        let _: MessageBatchIndividualResponse =
            serde_json::from_str(succeeded).expect("deserialize succeeded");
        let _: MessageBatchIndividualResponse =
            serde_json::from_str(canceled).expect("deserialize canceled");
        let _: MessageBatchIndividualResponse =
            serde_json::from_str(expired).expect("deserialize expired");
        let _: MessageBatchIndividualResponse =
            serde_json::from_str(errored).expect("deserialize errored");
    }

    #[test]
    fn deserialize_model_list_response() {
        let json_str = r#"{
            "data": [
                {
                    "type": "model",
                    "id": "claude-sonnet-4-6",
                    "display_name": "Claude Sonnet 4.6",
                    "created_at": "2025-01-01T00:00:00Z"
                }
            ],
            "has_more": false,
            "first_id": "claude-sonnet-4-6",
            "last_id": "claude-sonnet-4-6"
        }"#;
        let resp: ListModelsResponse = serde_json::from_str(json_str).unwrap();
        assert_eq!(resp.data.len(), 1);
        assert_eq!(resp.data[0].id, "claude-sonnet-4-6");
    }

    #[test]
    fn deserialize_tool_use_content_block() {
        let json_str = r#"{
            "type": "tool_use",
            "id": "toolu_01",
            "name": "get_weather",
            "input": {"city": "London"},
            "caller": {"type": "direct"}
        }"#;
        let block: ContentBlock = serde_json::from_str(json_str).unwrap();
        match block {
            ContentBlock::ToolUse {
                id, name, input, ..
            } => {
                assert_eq!(id, "toolu_01");
                assert_eq!(name, "get_weather");
                assert_eq!(input["city"], "London");
            }
            _ => panic!("Expected ToolUse block"),
        }
    }
}
