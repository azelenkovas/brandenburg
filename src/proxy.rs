//! Axum-based HTTP/HTTP2 proxy that accepts OpenAI-compatible requests and
//! forwards them to an Anthropic or OpenAI backend, translating as needed.
//!
//! # Request routing
//!
//! The `x-bb-backend` header selects the backend; if absent the config default
//! is used.  All translation between OpenAI and Anthropic schemas goes through
//! [`crate::translators::openai_to_anthropic`].  Typed API calls use the
//! clients from [`crate::operations`] rather than raw `reqwest` calls.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{Multipart, Path, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use serde_json::Value;
use tracing::debug;

use crate::config::{Config, resolve_env};
use crate::file_store::FileStore;
use crate::models::anthropic as ant;
use crate::models::openai as oai;
use crate::operations::anthropic::AnthropicError;
use crate::operations::openai::{OpenAiClient, OpenAiError};
use crate::operations::AnthropicOperations;
use crate::operations::Operations;
use crate::translators::anthropic_to_openai::{
    OpenAIProxy, OpenAIProxyError, backend_from_model,
};
use crate::translators::openai_to_anthropic::{
    AnthropicProxy, AnthropicProxyError, TranslationError, translate_anthropic_batch,
    translate_batch_input, translate_batch_result_line,
};

// ============================================================
// Shared state
// ============================================================

/// Proxy-side record stored when a batch is created against Anthropic.
/// Preserves OpenAI fields that Anthropic does not carry.
#[derive(Clone, Debug)]
pub struct BatchRecord {
    pub input_file_id: String,
    pub endpoint: String,
    pub completion_window: String,
    pub output_file_id: Option<String>,
    pub error_file_id: Option<String>,
}

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<Config>,
    pub client: reqwest::Client,
    pub file_store: FileStore,
    pub batch_records: Arc<Mutex<HashMap<String, BatchRecord>>>,
}

impl AppState {
    pub fn new(config: Config) -> Self {
        let client = reqwest::Client::builder()
            .build()
            .expect("failed to build reqwest client");
        Self {
            config: Arc::new(config),
            client,
            file_store: FileStore::new(),
            batch_records: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Build an [`OpenAIProxy`] from the current config and shared client.
    fn openai_proxy(&self) -> Result<OpenAIProxy, ProxyError> {
        let cfg = self
            .config
            .openai
            .as_ref()
            .ok_or_else(|| ProxyError::Config("no [openai] section in config".into()))?;
        Ok(OpenAIProxy::new(self.client.clone(), cfg))
    }

    /// Build an [`AnthropicProxy`] from the current config and shared client.
    fn anthropic_proxy(&self) -> Result<AnthropicProxy, ProxyError> {
        let cfg = self
            .config
            .anthropic
            .as_ref()
            .ok_or_else(|| ProxyError::Config("no [anthropic] section in config".into()))?;
        Ok(AnthropicProxy::new(self.client.clone(), cfg))
    }

    /// Build an [`OpenAiClient`] from the current config and shared client.
    fn openai_client(&self) -> Result<OpenAiClient, ProxyError> {
        let cfg = self
            .config
            .openai
            .as_ref()
            .ok_or_else(|| ProxyError::Config("no [openai] section in config".into()))?;
        Ok(OpenAiClient::new(self.client.clone(), cfg))
    }

    /// Read the batch-record fields for `batch_id`, returning sensible defaults
    /// if the record is absent (e.g. for batches created before the proxy
    /// restarted).
    fn batch_record_fields(
        &self,
        batch_id: &str,
    ) -> (String, String, String, Option<String>, Option<String>) {
        self.batch_records
            .lock()
            .unwrap()
            .get(batch_id)
            .map_or(
                (String::new(), String::new(), "24h".to_string(), None, None),
                |r| {
                    (
                        r.input_file_id.clone(),
                        r.endpoint.clone(),
                        r.completion_window.clone(),
                        r.output_file_id.clone(),
                        r.error_file_id.clone(),
                    )
                },
            )
    }

    /// Translate an Anthropic `MessageBatch` into an OpenAI `Batch`, filling
    /// in the fields from the local [`BatchRecord`].
    fn ant_batch_to_oai(&self, ant_batch: ant::MessageBatch) -> oai::Batch {
        let (ifid, ep, cw, out, err) = self.batch_record_fields(&ant_batch.id);
        translate_anthropic_batch(ant_batch, ifid, ep, cw, out, err)
    }
}

// ============================================================
// Error type
// ============================================================

#[derive(Debug)]
pub enum ProxyError {
    Translation(TranslationError),
    Reqwest(reqwest::Error),
    Config(String),
    UnknownBackend(String),
    Upstream { status: u16, body: String },
}

impl From<TranslationError> for ProxyError {
    fn from(e: TranslationError) -> Self { ProxyError::Translation(e) }
}

impl From<AnthropicProxyError> for ProxyError {
    fn from(e: AnthropicProxyError) -> Self {
        use crate::operations::anthropic::AnthropicError;
        match e {
            AnthropicProxyError::Translation(t) => ProxyError::Translation(t),
            AnthropicProxyError::Api(AnthropicError::Http(e)) => ProxyError::Reqwest(e),
            AnthropicProxyError::Api(AnthropicError::Upstream { status, body }) => {
                ProxyError::Upstream { status, body }
            }
        }
    }
}

impl From<OpenAiError> for ProxyError {
    fn from(e: OpenAiError) -> Self {
        match e {
            OpenAiError::Http(e) => ProxyError::Reqwest(e),
            OpenAiError::Upstream { status, body } => ProxyError::Upstream { status, body },
        }
    }
}

impl From<OpenAIProxyError> for ProxyError {
    fn from(e: OpenAIProxyError) -> Self {
        match e {
            OpenAIProxyError::Translation(t) => ProxyError::Translation(t),
            OpenAIProxyError::Api(OpenAiError::Http(e)) => ProxyError::Reqwest(e),
            OpenAIProxyError::Api(OpenAiError::Upstream { status, body }) => {
                ProxyError::Upstream { status, body }
            }
        }
    }
}

impl From<AnthropicError> for ProxyError {
    fn from(e: AnthropicError) -> Self {
        match e {
            AnthropicError::Http(e) => ProxyError::Reqwest(e),
            AnthropicError::Upstream { status, body } => ProxyError::Upstream { status, body },
        }
    }
}

impl From<reqwest::Error> for ProxyError {
    fn from(e: reqwest::Error) -> Self { ProxyError::Reqwest(e) }
}

impl IntoResponse for ProxyError {
    fn into_response(self) -> Response {
        let (status, message, kind) = match &self {
            ProxyError::Translation(e) => {
                (StatusCode::BAD_REQUEST, e.to_string(), "invalid_request_error")
            }
            ProxyError::Reqwest(e) => (StatusCode::BAD_GATEWAY, e.to_string(), "api_error"),
            ProxyError::Config(msg) => {
                (StatusCode::INTERNAL_SERVER_ERROR, msg.clone(), "api_error")
            }
            ProxyError::UnknownBackend(name) => (
                StatusCode::BAD_REQUEST,
                format!(
                    "unknown backend: {name}; valid values are \"anthropic\" and \"openai\""
                ),
                "invalid_request_error",
            ),
            ProxyError::Upstream { status, body } => {
                if let Ok(v) = serde_json::from_str::<Value>(body) {
                    let http_status =
                        StatusCode::from_u16(*status).unwrap_or(StatusCode::BAD_GATEWAY);
                    return (http_status, Json(v)).into_response();
                }
                (
                    StatusCode::from_u16(*status).unwrap_or(StatusCode::BAD_GATEWAY),
                    body.clone(),
                    "api_error",
                )
            }
        };

        let body = oai::ErrorResponse {
            error: oai::ErrorDetail {
                code: None,
                message,
                param: None,
                kind: kind.to_string(),
            },
        };
        (status, Json(body)).into_response()
    }
}

// ============================================================
// Router
// ============================================================

pub fn make_router(config: Config) -> Router {
    let state = AppState::new(config);
    Router::new()
        // ── OpenAI-compatible surface ──────────────────────────────────────
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(list_models))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/images/generations", post(images_generations))
        .route("/v1/images/edits", post(images_edits))
        .route("/v1/images/variations", post(images_variations))
        .route("/v1/audio/speech", post(audio_speech))
        .route("/v1/audio/transcriptions", post(audio_transcriptions))
        .route("/v1/audio/translations", post(audio_translations))
        .route("/v1/moderations", post(moderations))
        .route("/v1/fine_tuning/jobs", post(fine_tuning_create))
        .route("/v1/fine_tuning/jobs", get(fine_tuning_list))
        .route("/v1/fine_tuning/jobs/{id}", get(fine_tuning_get))
        .route("/v1/fine_tuning/jobs/{id}/cancel", post(fine_tuning_cancel))
        .route("/v1/fine_tuning/jobs/{id}/events", get(fine_tuning_events))
        .route("/v1/fine_tuning/jobs/{id}/checkpoints", get(fine_tuning_checkpoints))
        .route("/v1/files", post(files_upload))
        .route("/v1/files", get(files_list))
        .route("/v1/files/{id}", get(files_get))
        .route("/v1/files/{id}", delete(files_delete))
        .route("/v1/files/{id}/content", get(files_content))
        .route("/v1/batches", post(batches_create))
        .route("/v1/batches", get(batches_list))
        .route("/v1/batches/{id}", get(batches_get))
        .route("/v1/batches/{id}/cancel", post(batches_cancel))
        // ── Anthropic-native surface ───────────────────────────────────────
        // /v1/messages: model name disambiguates backend when no x-bb-backend header.
        .route("/v1/messages", post(ant_messages))
        .route("/v1/messages/count_tokens", post(ant_count_tokens))
        // Message batches (Anthropic-native; no OpenAI equivalent at these paths)
        .route("/v1/messages/batches", get(ant_message_batches_list))
        .route("/v1/messages/batches", post(ant_message_batches_create))
        .route("/v1/messages/batches/{id}", get(ant_message_batches_get))
        .route("/v1/messages/batches/{id}", delete(ant_message_batches_delete))
        .route("/v1/messages/batches/{id}/cancel", post(ant_message_batches_cancel))
        .route("/v1/messages/batches/{id}/results", get(ant_message_batches_results))
        // Legacy Anthropic text completion
        .route("/v1/complete", post(ant_complete))
        .with_state(state)
}

// ============================================================
// Helpers
// ============================================================

fn not_implemented_response(feature: &str) -> Response {
    let body = oai::ErrorResponse {
        error: oai::ErrorDetail {
            code: None,
            message: format!("{feature} is not supported by the Anthropic backend."),
            param: None,
            kind: "invalid_request_error".to_string(),
        },
    };
    (StatusCode::NOT_IMPLEMENTED, Json(body)).into_response()
}

fn not_found_error(msg: String) -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(oai::ErrorResponse {
            error: oai::ErrorDetail {
                code: None,
                message: msg,
                param: None,
                kind: "invalid_request_error".to_string(),
            },
        }),
    )
        .into_response()
}

/// Forwards an arbitrary raw request to the OpenAI backend, streaming the
/// response back verbatim.  Used for endpoints where the proxy does no
/// translation (fine-tuning, audio, images, etc.).
async fn forward_raw_to_openai(
    state: &AppState,
    req_headers: &HeaderMap,
    path: &str,
    method: &str,
    body: Bytes,
) -> Result<Response, ProxyError> {
    let cfg = state
        .config
        .openai
        .as_ref()
        .ok_or_else(|| ProxyError::Config("no [openai] section in config".into()))?;
    let base_url = cfg.base_url.as_deref().unwrap_or("https://api.openai.com");
    let url = format!("{base_url}{path}");
    let api_key = resolve_env(&cfg.api_key);
    let content_type = req_headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();

    let builder = match method {
        "GET" => state.client.get(&url),
        "DELETE" => state.client.delete(&url),
        _ => state.client.post(&url),
    };
    let http_resp = builder
        .bearer_auth(&api_key)
        .header("content-type", content_type)
        .body(body.to_vec())
        .send()
        .await?;
    stream_passthrough(http_resp).await
}

fn resolve_backend<'a>(
    headers: &'a HeaderMap,
    config: &'a crate::config::Config,
) -> Result<&'a str, ProxyError> {
    if let Some(val) = headers.get("x-bb-backend") {
        let name = val.to_str().unwrap_or("").trim();
        return match name {
            "anthropic" | "openai" => Ok(name),
            other => Err(ProxyError::UnknownBackend(other.to_string())),
        };
    }
    Ok(config.routing.default_backend.as_str())
}

/// Like [`resolve_backend`] but falls back to model-name inference before the
/// config default.  Used by Anthropic-native endpoints where the model field
/// unambiguously identifies the intended backend.
fn resolve_backend_for_ant<'a>(
    headers: &'a HeaderMap,
    config: &'a crate::config::Config,
    model: &str,
) -> Result<&'a str, ProxyError> {
    if let Some(val) = headers.get("x-bb-backend") {
        let name = val.to_str().unwrap_or("").trim();
        return match name {
            "anthropic" | "openai" => Ok(name),
            other => Err(ProxyError::UnknownBackend(other.to_string())),
        };
    }
    // Infer from the model name; fall back to the config default
    Ok(backend_from_model(model).unwrap_or(config.routing.default_backend.as_str()))
}

/// Streams a `reqwest::Response` byte-for-byte to the axum client, preserving
/// status code and `content-type`.  Used for OpenAI passthrough endpoints.
async fn stream_passthrough(http_resp: reqwest::Response) -> Result<Response, ProxyError> {
    let status =
        StatusCode::from_u16(http_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = http_resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    let body = axum::body::Body::from_stream(http_resp.bytes_stream());
    Ok((status, [(axum::http::header::CONTENT_TYPE, content_type)], body).into_response())
}

// ============================================================
// Handlers
// ============================================================

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<oai::CreateChatCompletionRequest>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => Ok(state.anthropic_proxy()?.chat_completion_response(req).await?),
        "openai" => {
            // Chat completions may be SSE streams, so forward the raw response.
            let resp = state.openai_client()?.create_chat_completion(&req).await?;
            stream_passthrough(resp).await
        }
        other => Err(ProxyError::Config(format!("unknown backend: {other}"))),
    }
}

async fn list_models(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => Ok(Json(state.anthropic_proxy()?.list_models().await?).into_response()),
        "openai" => Ok(Json(state.openai_client()?.list_models().await?).into_response()),
        other => Err(ProxyError::Config(format!("unknown backend: {other}"))),
    }
}

// ============================================================
// Unsupported-endpoint handlers (501 for Anthropic, passthrough for OpenAI)
// ============================================================

macro_rules! not_impl_or_passthrough {
    ($name:ident, $path:literal) => {
        async fn $name(
            State(state): State<AppState>,
            headers: HeaderMap,
            body: Bytes,
        ) -> Result<Response, ProxyError> {
            match resolve_backend(&headers, &state.config)? {
                "anthropic" => Ok(not_implemented_response(stringify!($name))),
                _ => forward_raw_to_openai(&state, &headers, $path, "POST", body).await,
            }
        }
    };
    ($name:ident, $path:literal, $method:literal) => {
        async fn $name(
            State(state): State<AppState>,
            headers: HeaderMap,
            body: Bytes,
        ) -> Result<Response, ProxyError> {
            match resolve_backend(&headers, &state.config)? {
                "anthropic" => Ok(not_implemented_response(stringify!($name))),
                _ => forward_raw_to_openai(&state, &headers, $path, $method, body).await,
            }
        }
    };
}

not_impl_or_passthrough!(embeddings, "/v1/embeddings");
not_impl_or_passthrough!(images_generations, "/v1/images/generations");
not_impl_or_passthrough!(images_edits, "/v1/images/edits");
not_impl_or_passthrough!(images_variations, "/v1/images/variations");
not_impl_or_passthrough!(audio_speech, "/v1/audio/speech");
not_impl_or_passthrough!(audio_transcriptions, "/v1/audio/transcriptions");
not_impl_or_passthrough!(audio_translations, "/v1/audio/translations");
not_impl_or_passthrough!(moderations, "/v1/moderations");
not_impl_or_passthrough!(fine_tuning_create, "/v1/fine_tuning/jobs");

async fn fine_tuning_list(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => Ok(not_implemented_response("fine_tuning_list")),
        _ => {
            forward_raw_to_openai(&state, &headers, "/v1/fine_tuning/jobs", "GET", Bytes::new())
                .await
        }
    }
}

async fn fine_tuning_get(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => Ok(not_implemented_response("fine_tuning_get")),
        _ => {
            forward_raw_to_openai(
                &state,
                &headers,
                &format!("/v1/fine_tuning/jobs/{id}"),
                "GET",
                Bytes::new(),
            )
            .await
        }
    }
}

async fn fine_tuning_cancel(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    body: Bytes,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => Ok(not_implemented_response("fine_tuning_cancel")),
        _ => {
            forward_raw_to_openai(
                &state,
                &headers,
                &format!("/v1/fine_tuning/jobs/{id}/cancel"),
                "POST",
                body,
            )
            .await
        }
    }
}

async fn fine_tuning_events(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => Ok(not_implemented_response("fine_tuning_events")),
        _ => {
            forward_raw_to_openai(
                &state,
                &headers,
                &format!("/v1/fine_tuning/jobs/{id}/events"),
                "GET",
                Bytes::new(),
            )
            .await
        }
    }
}

async fn fine_tuning_checkpoints(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => Ok(not_implemented_response("fine_tuning_checkpoints")),
        _ => {
            forward_raw_to_openai(
                &state,
                &headers,
                &format!("/v1/fine_tuning/jobs/{id}/checkpoints"),
                "GET",
                Bytes::new(),
            )
            .await
        }
    }
}

// ============================================================
// Files handlers
// ============================================================

async fn files_upload(
    State(state): State<AppState>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let mut filename = "upload".to_string();
            let mut purpose = oai::FilePurpose::Batch;
            let mut content: Vec<u8> = Vec::new();

            while let Some(field) = multipart
                .next_field()
                .await
                .map_err(|e| ProxyError::Config(format!("multipart error: {e}")))?
            {
                let name = field.name().unwrap_or("").to_string();
                let file_name = field.file_name().map(str::to_string);
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|e| ProxyError::Config(format!("multipart read error: {e}")))?
                    .to_vec();

                match name.as_str() {
                    "file" => {
                        if let Some(fn_) = file_name {
                            filename = fn_;
                        }
                        content = bytes;
                    }
                    "purpose" => {
                        purpose = parse_file_purpose(&String::from_utf8_lossy(&bytes));
                    }
                    _ => {}
                }
            }

            Ok(Json(state.file_store.upload(filename, purpose, content)).into_response())
        }
        _ => {
            let cfg = state
                .config
                .openai
                .as_ref()
                .ok_or_else(|| ProxyError::Config("no [openai] section in config".into()))?;
            let url = format!(
                "{}/v1/files",
                cfg.base_url.as_deref().unwrap_or("https://api.openai.com")
            );
            let api_key = resolve_env(&cfg.api_key);

            let mut form = reqwest::multipart::Form::new();
            while let Some(field) = multipart
                .next_field()
                .await
                .map_err(|e| ProxyError::Config(format!("multipart error: {e}")))?
            {
                let name = field.name().unwrap_or("field").to_string();
                let file_name = field.file_name().map(str::to_string);
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|e| ProxyError::Config(format!("multipart read error: {e}")))?
                    .to_vec();
                let mut part = reqwest::multipart::Part::bytes(bytes);
                if let Some(fn_) = file_name {
                    part = part.file_name(fn_);
                }
                form = form.part(name, part);
            }

            let http_resp = state
                .client
                .post(&url)
                .bearer_auth(&api_key)
                .multipart(form)
                .send()
                .await?;
            stream_passthrough(http_resp).await
        }
    }
}

fn parse_file_purpose(s: &str) -> oai::FilePurpose {
    match s.trim() {
        "batch" => oai::FilePurpose::Batch,
        "fine-tune" => oai::FilePurpose::FineTune,
        "assistants" => oai::FilePurpose::Assistants,
        "vision" => oai::FilePurpose::Vision,
        "user_data" => oai::FilePurpose::UserData,
        _ => oai::FilePurpose::Batch,
    }
}

async fn files_list(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let files = state.file_store.list();
            let first_id = files.first().map(|f| f.id.clone()).unwrap_or_default();
            let last_id = files.last().map(|f| f.id.clone()).unwrap_or_default();
            Ok(Json(oai::ListFilesResponse {
                object: "list".to_string(),
                has_more: false,
                first_id,
                last_id,
                data: files,
            })
            .into_response())
        }
        _ => forward_raw_to_openai(&state, &headers, "/v1/files", "GET", Bytes::new()).await,
    }
}

async fn files_get(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(file_id): Path<String>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => match state.file_store.get(&file_id) {
            Some(stored) => Ok(Json(stored.meta).into_response()),
            None => Ok(not_found_error(format!("No file with id '{file_id}'."))),
        },
        _ => {
            forward_raw_to_openai(
                &state,
                &headers,
                &format!("/v1/files/{file_id}"),
                "GET",
                Bytes::new(),
            )
            .await
        }
    }
}

async fn files_delete(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(file_id): Path<String>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => Ok(Json(oai::DeleteFileResponse {
            id: file_id.clone(),
            object: "file".to_string(),
            deleted: state.file_store.delete(&file_id),
        })
        .into_response()),
        _ => {
            forward_raw_to_openai(
                &state,
                &headers,
                &format!("/v1/files/{file_id}"),
                "DELETE",
                Bytes::new(),
            )
            .await
        }
    }
}

async fn files_content(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(file_id): Path<String>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => match state.file_store.get(&file_id) {
            Some(stored) => Ok((
                StatusCode::OK,
                [(axum::http::header::CONTENT_TYPE, "application/octet-stream")],
                stored.content,
            )
                .into_response()),
            None => Ok(not_found_error(format!("No file with id '{file_id}'."))),
        },
        _ => {
            forward_raw_to_openai(
                &state,
                &headers,
                &format!("/v1/files/{file_id}/content"),
                "GET",
                Bytes::new(),
            )
            .await
        }
    }
}

// ============================================================
// Batches handlers
// ============================================================

async fn batches_create(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<oai::CreateBatchRequest>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let stored =
                state.file_store.get(&req.input_file_id).ok_or_else(|| {
                    ProxyError::Translation(TranslationError::UnsupportedFeature(format!(
                        "file '{}' not found in the proxy file store",
                        req.input_file_id
                    )))
                })?;

            let ant_params = translate_batch_input(&stored.content, &req.endpoint)?;
            debug!("→ Anthropic batch create");
            let proxy = state.anthropic_proxy()?;
            let ant_batch = proxy.create_message_batch(&ant_params).await?;
            let batch_id = ant_batch.id.clone();

            state.batch_records.lock().unwrap().insert(
                batch_id,
                BatchRecord {
                    input_file_id: req.input_file_id,
                    endpoint: req.endpoint,
                    completion_window: req.completion_window,
                    output_file_id: None,
                    error_file_id: None,
                },
            );

            Ok(Json(state.ant_batch_to_oai(ant_batch)).into_response())
        }
        _ => Ok(Json(state.openai_client()?.create_batch(&req).await?).into_response()),
    }
}

async fn batches_get(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(batch_id): Path<String>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let proxy = state.anthropic_proxy()?;
            let ant_batch = proxy.retrieve_message_batch(&batch_id).await?;

            let is_ended = ant_batch.processing_status == "ended";
            let needs_results = {
                let recs = state.batch_records.lock().unwrap();
                recs.get(&batch_id)
                    .map(|r| r.output_file_id.is_none() && r.error_file_id.is_none())
                    .unwrap_or(false)
            };

            if is_ended && needs_results {
                fetch_and_store_batch_results(&state, &batch_id).await;
            }

            Ok(Json(state.ant_batch_to_oai(ant_batch)).into_response())
        }
        _ => {
            forward_raw_to_openai(
                &state,
                &headers,
                &format!("/v1/batches/{batch_id}"),
                "GET",
                Bytes::new(),
            )
            .await
        }
    }
}

async fn batches_list(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let ant_list = state.anthropic_proxy()?.list_message_batches(&[]).await?;
            let has_more = ant_list.has_more;
            let data: Vec<oai::Batch> =
                ant_list.data.into_iter().map(|b| state.ant_batch_to_oai(b)).collect();

            let first_id = data.first().map(|b| b.id.clone());
            let last_id = data.last().map(|b| b.id.clone());

            Ok(Json(oai::ListBatchesResponse {
                object: "list".to_string(),
                data,
                first_id,
                last_id,
                has_more,
            })
            .into_response())
        }
        _ => forward_raw_to_openai(&state, &headers, "/v1/batches", "GET", Bytes::new()).await,
    }
}

async fn batches_cancel(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(batch_id): Path<String>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let ant_batch = state
                .anthropic_proxy()?
                .cancel_message_batch(&batch_id)
                .await?;
            Ok(Json(state.ant_batch_to_oai(ant_batch)).into_response())
        }
        _ => {
            forward_raw_to_openai(
                &state,
                &headers,
                &format!("/v1/batches/{batch_id}/cancel"),
                "POST",
                Bytes::new(),
            )
            .await
        }
    }
}

/// Fetches Anthropic batch results via [`AnthropicProxy`], translates each
/// NDJSON line, and writes output / error files into the file store.
async fn fetch_and_store_batch_results(state: &AppState, batch_id: &str) {
    use tracing::warn;

    let proxy = match state.anthropic_proxy() {
        Ok(p) => p,
        Err(e) => {
            warn!("failed to build anthropic proxy for batch results {batch_id}: {e:?}");
            return;
        }
    };

    let resp = match proxy.get_message_batch_results(batch_id).await {
        Ok(r) => r,
        Err(e) => {
            warn!("failed to fetch batch results for {batch_id}: {e}");
            return;
        }
    };

    let text = match resp.text().await {
        Ok(t) => t,
        Err(e) => {
            warn!("failed to read batch results body for {batch_id}: {e}");
            return;
        }
    };

    let mut output_lines: Vec<String> = Vec::new();
    let mut error_lines: Vec<String> = Vec::new();

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match serde_json::from_str::<ant::MessageBatchIndividualResponse>(line) {
            Ok(result) => {
                let is_success = matches!(result.result, ant::BatchResult::Succeeded { .. });
                let translated = translate_batch_result_line(result);
                if is_success { output_lines.push(translated); } else { error_lines.push(translated); }
            }
            Err(e) => warn!("failed to parse batch result line: {e}"),
        }
    }

    let output_file_id = if !output_lines.is_empty() {
        Some(
            state
                .file_store
                .upload(
                    format!("{batch_id}_output.jsonl"),
                    oai::FilePurpose::BatchOutput,
                    output_lines.join("\n").into_bytes(),
                )
                .id,
        )
    } else {
        None
    };

    let error_file_id = if !error_lines.is_empty() {
        Some(
            state
                .file_store
                .upload(
                    format!("{batch_id}_errors.jsonl"),
                    oai::FilePurpose::BatchOutput,
                    error_lines.join("\n").into_bytes(),
                )
                .id,
        )
    } else {
        None
    };

    if let Ok(mut recs) = state.batch_records.lock()
        && let Some(rec) = recs.get_mut(batch_id)
    {
        rec.output_file_id = output_file_id;
        rec.error_file_id = error_file_id;
    }
}

// ============================================================
// Anthropic-native endpoint handlers
// ============================================================

/// `POST /v1/messages` — Anthropic Messages API.
///
/// Backend selection (in priority order):
///  1. `x-bb-backend` header
///  2. Model name: `claude-*` → anthropic, `gpt-*` / `o1*` → openai
///  3. Config default
///
/// When the backend is "anthropic" the request is forwarded natively.
/// When the backend is "openai" the request is translated to OpenAI chat
/// completions, forwarded, and the response translated back.
async fn ant_messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ant::CreateMessageParams>,
) -> Result<Response, ProxyError> {
    use crate::operations::anthropic::AnthropicClient;
    let backend = resolve_backend_for_ant(&headers, &state.config, &req.model)?;
    match backend {
        "anthropic" => {
            let cfg = state
                .config
                .anthropic
                .as_ref()
                .ok_or_else(|| ProxyError::Config("no [anthropic] section in config".into()))?;
            let client = AnthropicClient::new(state.client.clone(), cfg);
            let stream = req.stream.unwrap_or(false);
            let http_resp = client.create_message(&req).await?;
            if stream {
                stream_passthrough(http_resp).await
            } else {
                let msg: ant::Message = http_resp.json().await?;
                Ok(axum::Json(msg).into_response())
            }
        }
        _ => Ok(state.openai_proxy()?.create_message_response(req).await?),
    }
}

/// `POST /v1/messages/count_tokens` — Anthropic token counting.
///
/// Only the Anthropic backend supports this natively. When the OpenAI backend
/// is selected the endpoint returns 501.
async fn ant_count_tokens(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ant::CountMessageTokensParams>,
) -> Result<Response, ProxyError> {
    use crate::operations::anthropic::AnthropicClient;
    match resolve_backend_for_ant(&headers, &state.config, &req.model)? {
        "anthropic" => {
            let cfg = state
                .config
                .anthropic
                .as_ref()
                .ok_or_else(|| ProxyError::Config("no [anthropic] section in config".into()))?;
            let client = AnthropicClient::new(state.client.clone(), cfg);
            let resp = client.count_message_tokens(&req).await?;
            Ok(axum::Json(resp).into_response())
        }
        _ => Ok(not_implemented_response("count_tokens is not supported by the OpenAI backend")),
    }
}

// ── Message batch handlers (Anthropic-native paths) ─────────────────────────

/// `GET /v1/messages/batches`
async fn ant_message_batches_list(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let resp = state.anthropic_proxy()?.list_message_batches(&[]).await?;
            Ok(axum::Json(resp).into_response())
        }
        _ => Ok(not_implemented_response(
            "Anthropic message batches are not supported by the OpenAI backend",
        )),
    }
}

/// `POST /v1/messages/batches`
async fn ant_message_batches_create(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ant::CreateMessageBatchParams>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let batch = state.anthropic_proxy()?.create_message_batch(&req).await?;
            Ok(axum::Json(batch).into_response())
        }
        _ => Ok(not_implemented_response(
            "Anthropic message batches are not supported by the OpenAI backend",
        )),
    }
}

/// `GET /v1/messages/batches/{id}`
async fn ant_message_batches_get(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let batch = state.anthropic_proxy()?.retrieve_message_batch(&id).await?;
            Ok(axum::Json(batch).into_response())
        }
        _ => Ok(not_implemented_response(
            "Anthropic message batches are not supported by the OpenAI backend",
        )),
    }
}

/// `POST /v1/messages/batches/{id}/cancel`
async fn ant_message_batches_cancel(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let batch = state.anthropic_proxy()?.cancel_message_batch(&id).await?;
            Ok(axum::Json(batch).into_response())
        }
        _ => Ok(not_implemented_response(
            "Anthropic message batches are not supported by the OpenAI backend",
        )),
    }
}

/// `GET /v1/messages/batches/{id}/results` — streams NDJSON results verbatim.
async fn ant_message_batches_results(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let http_resp = state.anthropic_proxy()?.get_message_batch_results(&id).await?;
            stream_passthrough(http_resp).await
        }
        _ => Ok(not_implemented_response(
            "Anthropic message batches are not supported by the OpenAI backend",
        )),
    }
}

/// `DELETE /v1/messages/batches/{id}`
async fn ant_message_batches_delete(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let resp = state.anthropic_proxy()?.delete_message_batch(&id).await?;
            Ok(axum::Json(resp).into_response())
        }
        _ => Ok(not_implemented_response(
            "Anthropic message batches are not supported by the OpenAI backend",
        )),
    }
}

/// `POST /v1/complete` — Anthropic legacy text completion (streaming passthrough).
async fn ant_complete(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ant::CompletionRequest>,
) -> Result<Response, ProxyError> {
    use crate::operations::anthropic::AnthropicClient;
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let cfg = state
                .config
                .anthropic
                .as_ref()
                .ok_or_else(|| ProxyError::Config("no [anthropic] section in config".into()))?;
            let client = AnthropicClient::new(state.client.clone(), cfg);
            let http_resp = AnthropicOperations::create_completion(&client, &req).await?;
            stream_passthrough(http_resp).await
        }
        _ => Ok(not_implemented_response(
            "/v1/complete (Anthropic legacy) is not supported by the OpenAI backend",
        )),
    }
}

#[allow(dead_code)]
pub fn generate_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    format!("chatcmpl-{nanos}")
}

// ============================================================
// Tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    use crate::config::{BackendConfig, RoutingConfig};

    fn anthropic_test_config() -> Config {
        Config {
            server: Default::default(),
            anthropic: Some(BackendConfig {
                api_key: "test-key".to_string(),
                base_url: None,
            }),
            openai: None,
            routing: RoutingConfig { default_backend: "anthropic".to_string() },
        }
    }

    async fn get_status(app: Router, method: &str, uri: &str) -> StatusCode {
        let req = Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from("{}"))
            .unwrap();
        app.oneshot(req).await.unwrap().status()
    }

    #[tokio::test]
    async fn embeddings_returns_501_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(get_status(app, "POST", "/v1/embeddings").await, StatusCode::NOT_IMPLEMENTED);
    }

    #[tokio::test]
    async fn images_generations_returns_501_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "POST", "/v1/images/generations").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    #[tokio::test]
    async fn images_edits_returns_501_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "POST", "/v1/images/edits").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    #[tokio::test]
    async fn images_variations_returns_501_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "POST", "/v1/images/variations").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    #[tokio::test]
    async fn audio_speech_returns_501_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "POST", "/v1/audio/speech").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    #[tokio::test]
    async fn audio_transcriptions_returns_501_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "POST", "/v1/audio/transcriptions").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    #[tokio::test]
    async fn audio_translations_returns_501_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "POST", "/v1/audio/translations").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    #[tokio::test]
    async fn moderations_returns_501_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "POST", "/v1/moderations").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    #[tokio::test]
    async fn fine_tuning_create_returns_501_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "POST", "/v1/fine_tuning/jobs").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    #[tokio::test]
    async fn fine_tuning_list_returns_501_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "GET", "/v1/fine_tuning/jobs").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    #[tokio::test]
    async fn fine_tuning_get_returns_501_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "GET", "/v1/fine_tuning/jobs/ft-abc123").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    #[tokio::test]
    async fn fine_tuning_cancel_returns_501_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "POST", "/v1/fine_tuning/jobs/ft-abc123/cancel").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    #[tokio::test]
    async fn files_list_empty_returns_200_for_anthropic() {
        let app = make_router(anthropic_test_config());
        let req = Request::builder()
            .method("GET")
            .uri("/v1/files")
            .body(Body::empty())
            .unwrap();
        assert_eq!(app.oneshot(req).await.unwrap().status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn files_get_nonexistent_returns_404_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "GET", "/v1/files/file-does-not-exist").await,
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn files_delete_nonexistent_returns_200_for_anthropic() {
        let app = make_router(anthropic_test_config());
        let req = Request::builder()
            .method("DELETE")
            .uri("/v1/files/file-does-not-exist")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body =
            axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["deleted"], false);
    }

    #[tokio::test]
    async fn files_content_nonexistent_returns_404_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "GET", "/v1/files/file-ghost/content").await,
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn not_implemented_body_is_openai_shaped() {
        let app = make_router(anthropic_test_config());
        let req = Request::builder()
            .method("POST")
            .uri("/v1/embeddings")
            .header("content-type", "application/json")
            .body(Body::from("{}"))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
        let body =
            axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(v["error"]["message"].is_string());
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }
}
