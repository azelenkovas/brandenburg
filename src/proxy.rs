//! Axum-based HTTP/HTTP2 proxy that accepts OpenAI-compatible requests and
//! forwards them to an Anthropic or OpenAI backend, translating as needed.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{Multipart, Path, State},
    http::{HeaderMap, StatusCode},
    response::{
        IntoResponse, Response,
        sse::{Event, Sse},
    },
    routing::{delete, get, post},
};
use futures_util::StreamExt;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::{debug, error, warn};

use crate::config::{BackendConfig, Config, resolve_env};
use crate::file_store::FileStore;
use crate::models::anthropic as ant;
use crate::models::openai as oai;
use crate::translators::openai_to_anthropic::{
    StreamTranslator, TranslationError, translate_anthropic_batch, translate_batch_input,
    translate_batch_result_line, translate_error, translate_models_list, translate_request,
    translate_response,
};

// ============================================================
// Shared state
// ============================================================

/// Proxy-side record stored when a batch is created against Anthropic.
/// Preserves the OpenAI fields that Anthropic does not carry.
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
    fn from(e: TranslationError) -> Self {
        ProxyError::Translation(e)
    }
}

impl From<reqwest::Error> for ProxyError {
    fn from(e: reqwest::Error) -> Self {
        ProxyError::Reqwest(e)
    }
}

impl IntoResponse for ProxyError {
    fn into_response(self) -> Response {
        let (status, message, kind) = match &self {
            ProxyError::Translation(e) => (
                StatusCode::BAD_REQUEST,
                e.to_string(),
                "invalid_request_error",
            ),
            ProxyError::Reqwest(e) => (StatusCode::BAD_GATEWAY, e.to_string(), "api_error"),
            ProxyError::Config(msg) => {
                (StatusCode::INTERNAL_SERVER_ERROR, msg.clone(), "api_error")
            }
            ProxyError::UnknownBackend(name) => (
                StatusCode::BAD_REQUEST,
                format!("unknown backend: {name}; valid values are \"anthropic\" and \"openai\""),
                "invalid_request_error",
            ),
            ProxyError::Upstream { status, body } => {
                // Try to forward the upstream error body directly as JSON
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

        let error_response = oai::ErrorResponse {
            error: oai::ErrorDetail {
                code: None,
                message,
                param: None,
                kind: kind.to_string(),
            },
        };
        (status, Json(error_response)).into_response()
    }
}

// ============================================================
// Router
// ============================================================

pub fn make_router(config: Config) -> Router {
    let state = AppState::new(config);
    Router::new()
        // Chat completions (implemented)
        .route("/v1/chat/completions", post(chat_completions))
        // Models (implemented)
        .route("/v1/models", get(list_models))
        // Embeddings — 501 for Anthropic, passthrough for OpenAI
        .route("/v1/embeddings", post(embeddings))
        // Images — 501 for Anthropic, passthrough for OpenAI
        .route("/v1/images/generations", post(images_generations))
        .route("/v1/images/edits", post(images_edits))
        .route("/v1/images/variations", post(images_variations))
        // Audio — 501 for Anthropic, passthrough for OpenAI
        .route("/v1/audio/speech", post(audio_speech))
        .route("/v1/audio/transcriptions", post(audio_transcriptions))
        .route("/v1/audio/translations", post(audio_translations))
        // Moderations — 501 for Anthropic, passthrough for OpenAI
        .route("/v1/moderations", post(moderations))
        // Fine-tuning — 501 for Anthropic, passthrough for OpenAI
        .route("/v1/fine_tuning/jobs", post(fine_tuning_create))
        .route("/v1/fine_tuning/jobs", get(fine_tuning_list))
        .route("/v1/fine_tuning/jobs/{id}", get(fine_tuning_get))
        .route("/v1/fine_tuning/jobs/{id}/cancel", post(fine_tuning_cancel))
        .route("/v1/fine_tuning/jobs/{id}/events", get(fine_tuning_events))
        .route(
            "/v1/fine_tuning/jobs/{id}/checkpoints",
            get(fine_tuning_checkpoints),
        )
        // Files — local store for Anthropic, passthrough for OpenAI
        .route("/v1/files", post(files_upload))
        .route("/v1/files", get(files_list))
        .route("/v1/files/{id}", get(files_get))
        .route("/v1/files/{id}", delete(files_delete))
        .route("/v1/files/{id}/content", get(files_content))
        // Batches — translate to Anthropic Message Batches, passthrough for OpenAI
        .route("/v1/batches", post(batches_create))
        .route("/v1/batches", get(batches_list))
        .route("/v1/batches/{id}", get(batches_get))
        .route("/v1/batches/{id}/cancel", post(batches_cancel))
        .with_state(state)
}

// ============================================================
// Helpers
// ============================================================

/// Builds a `501 Not Implemented` OpenAI-shaped error response.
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

/// Forwards a raw request (with arbitrary body) to the OpenAI backend,
/// streaming the response back to the caller.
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

/// Returns the backend name to use for a request.
///
/// The `x-bb-backend` request header takes precedence over the configured
/// default. If the header names a backend that is not `"anthropic"` or
/// `"openai"`, returns `ProxyError::UnknownBackend`.
fn resolve_backend<'a>(
    headers: &'a HeaderMap,
    config: &'a crate::config::Config,
) -> Result<&'a str, ProxyError> {
    if let Some(val) = headers.get("x-bb-backend") {
        let name = val.to_str().unwrap_or("").trim();
        match name {
            "anthropic" | "openai" => return Ok(name),
            other => return Err(ProxyError::UnknownBackend(other.to_string())),
        }
    }
    Ok(config.routing.default_backend.as_str())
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
        "anthropic" => {
            let cfg = state
                .config
                .anthropic
                .as_ref()
                .ok_or_else(|| ProxyError::Config("no [anthropic] section in config".into()))?
                .clone();
            call_anthropic(state.client, cfg, req).await
        }
        "openai" => {
            let cfg = state
                .config
                .openai
                .as_ref()
                .ok_or_else(|| ProxyError::Config("no [openai] section in config".into()))?
                .clone();
            passthrough_openai(state.client, cfg, req).await
        }
        other => Err(ProxyError::Config(format!("unknown backend: {other}"))),
    }
}

async fn list_models(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let cfg = state
                .config
                .anthropic
                .as_ref()
                .ok_or_else(|| ProxyError::Config("no [anthropic] section in config".into()))?
                .clone();
            list_anthropic_models(state.client, cfg).await
        }
        "openai" => {
            let cfg = state
                .config
                .openai
                .as_ref()
                .ok_or_else(|| ProxyError::Config("no [openai] section in config".into()))?
                .clone();
            list_openai_models(state.client, cfg).await
        }
        other => Err(ProxyError::Config(format!("unknown backend: {other}"))),
    }
}

// ============================================================
// Anthropic backend — non-streaming + streaming
// ============================================================

async fn call_anthropic(
    client: reqwest::Client,
    cfg: BackendConfig,
    req: oai::CreateChatCompletionRequest,
) -> Result<Response, ProxyError> {
    let stream = req.stream.unwrap_or(false);
    let original_model = req.model.clone();

    let mut ant_req = translate_request(req)?;
    ant_req.stream = Some(stream);

    let base_url = cfg
        .base_url
        .as_deref()
        .unwrap_or("https://api.anthropic.com");
    let url = format!("{base_url}/v1/messages");
    let api_key = resolve_env(&cfg.api_key);

    debug!(url, stream, "→ Anthropic");

    let http_resp = client
        .post(&url)
        .header("x-api-key", &api_key)
        .header("anthropic-version", "2023-06-01")
        .header("content-type", "application/json")
        .json(&ant_req)
        .send()
        .await?;

    let status = http_resp.status();
    if !status.is_success() {
        let body = http_resp.text().await.unwrap_or_default();
        debug!(status = status.as_u16(), body, "← Anthropic error");
        // Try to translate the Anthropic error into an OpenAI-shaped error
        if let Ok(ant_err) = serde_json::from_str::<ant::ErrorResponse>(&body) {
            let oai_err = translate_error(ant_err);
            let http_status =
                StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            return Ok((http_status, Json(oai_err)).into_response());
        }

        return Err(ProxyError::Upstream {
            status: status.as_u16(),
            body,
        });
    }

    if stream {
        Ok(anthropic_streaming_response(http_resp, original_model).await)
    } else {
        let ant_msg: ant::Message = http_resp.json().await?;
        let oai_resp = translate_response(ant_msg, &original_model);
        Ok(Json(oai_resp).into_response())
    }
}

/// Spawns a task that reads Anthropic SSE bytes, translates each event, and
/// forwards the translated OpenAI chunks over an SSE stream.
async fn anthropic_streaming_response(
    http_resp: reqwest::Response,
    original_model: String,
) -> Response {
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
        let mut translator = StreamTranslator::new(id, original_model.clone());
        let mut byte_stream = http_resp.bytes_stream();

        while let Some(chunk) = byte_stream.next().await {
            let bytes = match chunk {
                Ok(b) => b,
                Err(e) => {
                    error!("stream read error: {e}");
                    break;
                }
            };
            byte_buf.push_str(&String::from_utf8_lossy(&bytes));

            // SSE events are separated by a blank line (\n\n).
            loop {
                let Some(sep) = byte_buf.find("\n\n") else {
                    break;
                };
                let raw = byte_buf[..sep].to_string();
                byte_buf = byte_buf[sep + 2..].to_string();

                // Extract the data payload from "data: <json>" lines.
                let data = raw
                    .lines()
                    .find_map(|l| l.strip_prefix("data: "))
                    .unwrap_or("");

                if data.is_empty() || data == "[DONE]" {
                    continue;
                }

                // Parse as a generic Value first so we can skip unknown event
                // types (e.g. `ping`, `message_stop`) gracefully.
                let value: Value = match serde_json::from_str(data) {
                    Ok(v) => v,
                    Err(e) => {
                        warn!("failed to parse SSE data as JSON: {e}");
                        continue;
                    }
                };

                let event: ant::MessageStreamEvent = match serde_json::from_value(value) {
                    Ok(e) => e,
                    Err(_) => continue, // ping / message_stop / unknown — skip
                };

                use crate::translators::openai_to_anthropic::StreamChunks;
                let chunks = translator.translate_event(event);
                let serialized: Vec<String> = match chunks {
                    StreamChunks::None => vec![],
                    StreamChunks::One(c) => serde_json::to_string(&c).ok().into_iter().collect(),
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

        // Send the terminal [DONE] event
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    let stream = ReceiverStream::new(rx);
    Sse::new(stream).into_response()
}

// ============================================================
// Anthropic — list models
// ============================================================

async fn list_anthropic_models(
    client: reqwest::Client,
    cfg: BackendConfig,
) -> Result<Response, ProxyError> {
    let base_url = cfg
        .base_url
        .as_deref()
        .unwrap_or("https://api.anthropic.com");
    let url = format!("{base_url}/v1/models");
    let api_key = resolve_env(&cfg.api_key);

    let http_resp = client
        .get(&url)
        .header("x-api-key", &api_key)
        .header("anthropic-version", "2023-06-01")
        .send()
        .await?;

    let status = http_resp.status();
    if !status.is_success() {
        let body = http_resp.text().await.unwrap_or_default();
        debug!(status = status.as_u16(), body, "← Anthropic error");
        return Err(ProxyError::Upstream {
            status: status.as_u16(),
            body,
        });
    }

    let ant_list: ant::ListModelsResponse = http_resp.json().await?;
    let oai_list = translate_models_list(ant_list);
    Ok(Json(oai_list).into_response())
}

// ============================================================
// OpenAI passthrough
// ============================================================

async fn passthrough_openai(
    client: reqwest::Client,
    cfg: BackendConfig,
    req: oai::CreateChatCompletionRequest,
) -> Result<Response, ProxyError> {
    let base_url = cfg.base_url.as_deref().unwrap_or("https://api.openai.com");
    let url = format!("{base_url}/v1/chat/completions");
    let api_key = resolve_env(&cfg.api_key);

    debug!(url, "→ OpenAI (passthrough)");

    let http_resp = client
        .post(&url)
        .bearer_auth(&api_key)
        .header("content-type", "application/json")
        .json(&req)
        .send()
        .await?;

    stream_passthrough(http_resp).await
}

async fn list_openai_models(
    client: reqwest::Client,
    cfg: BackendConfig,
) -> Result<Response, ProxyError> {
    let base_url = cfg.base_url.as_deref().unwrap_or("https://api.openai.com");
    let url = format!("{base_url}/v1/models");
    let api_key = resolve_env(&cfg.api_key);

    let http_resp = client.get(&url).bearer_auth(&api_key).send().await?;

    stream_passthrough(http_resp).await
}

/// Forwards an upstream response byte-stream directly to the axum client,
/// preserving status code and content-type header.
async fn stream_passthrough(http_resp: reqwest::Response) -> Result<Response, ProxyError> {
    let status =
        StatusCode::from_u16(http_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    if !status.is_success() {
        debug!(
            status = status.as_u16(),
            "← OpenAI error (body forwarded as-is)"
        );
    }
    let content_type = http_resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();

    let byte_stream = http_resp.bytes_stream();
    let body = axum::body::Body::from_stream(byte_stream);

    Ok((
        status,
        [(axum::http::header::CONTENT_TYPE, content_type)],
        body,
    )
        .into_response())
}

// ============================================================
// Helpers
// ============================================================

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
            forward_raw_to_openai(
                &state,
                &headers,
                "/v1/fine_tuning/jobs",
                "GET",
                Bytes::new(),
            )
            .await
        }
    }
}

async fn fine_tuning_get(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, ProxyError> {
    let path = format!("/v1/fine_tuning/jobs/{id}");
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => Ok(not_implemented_response("fine_tuning_get")),
        _ => forward_raw_to_openai(&state, &headers, &path, "GET", Bytes::new()).await,
    }
}

async fn fine_tuning_cancel(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    body: Bytes,
) -> Result<Response, ProxyError> {
    let path = format!("/v1/fine_tuning/jobs/{id}/cancel");
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => Ok(not_implemented_response("fine_tuning_cancel")),
        _ => forward_raw_to_openai(&state, &headers, &path, "POST", body).await,
    }
}

async fn fine_tuning_events(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, ProxyError> {
    let path = format!("/v1/fine_tuning/jobs/{id}/events");
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => Ok(not_implemented_response("fine_tuning_events")),
        _ => forward_raw_to_openai(&state, &headers, &path, "GET", Bytes::new()).await,
    }
}

async fn fine_tuning_checkpoints(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, ProxyError> {
    let path = format!("/v1/fine_tuning/jobs/{id}/checkpoints");
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => Ok(not_implemented_response("fine_tuning_checkpoints")),
        _ => forward_raw_to_openai(&state, &headers, &path, "GET", Bytes::new()).await,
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
            let mut form_for_oai: Vec<(String, Option<String>, Vec<u8>)> = Vec::new();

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
                        if let Some(ref fn_) = file_name {
                            filename = fn_.clone();
                        }
                        content = bytes.clone();
                    }
                    "purpose" => {
                        let text = String::from_utf8_lossy(&bytes).to_string();
                        purpose = parse_file_purpose(&text);
                    }
                    _ => {}
                }
                form_for_oai.push((name, file_name, bytes));
            }

            let file = state.file_store.upload(filename, purpose, content);
            Ok(Json(file).into_response())
        }
        _ => {
            // Re-assemble the multipart form for the OpenAI passthrough.
            let cfg = state
                .config
                .openai
                .as_ref()
                .ok_or_else(|| ProxyError::Config("no [openai] section in config".into()))?;
            let base_url = cfg.base_url.as_deref().unwrap_or("https://api.openai.com");
            let url = format!("{base_url}/v1/files");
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
            let resp = oai::ListFilesResponse {
                object: "list".to_string(),
                has_more: false,
                first_id,
                last_id,
                data: files,
            };
            Ok(Json(resp).into_response())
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
            None => Ok((
                StatusCode::NOT_FOUND,
                Json(oai::ErrorResponse {
                    error: oai::ErrorDetail {
                        code: None,
                        message: format!("No file with id '{file_id}'."),
                        param: None,
                        kind: "invalid_request_error".to_string(),
                    },
                }),
            )
                .into_response()),
        },
        _ => {
            let path = format!("/v1/files/{file_id}");
            forward_raw_to_openai(&state, &headers, &path, "GET", Bytes::new()).await
        }
    }
}

async fn files_delete(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(file_id): Path<String>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let deleted = state.file_store.delete(&file_id);
            let resp = oai::DeleteFileResponse {
                id: file_id,
                object: "file".to_string(),
                deleted,
            };
            Ok(Json(resp).into_response())
        }
        _ => {
            let path = format!("/v1/files/{file_id}");
            forward_raw_to_openai(&state, &headers, &path, "DELETE", Bytes::new()).await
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
            None => Ok((
                StatusCode::NOT_FOUND,
                Json(oai::ErrorResponse {
                    error: oai::ErrorDetail {
                        code: None,
                        message: format!("No file with id '{file_id}'."),
                        param: None,
                        kind: "invalid_request_error".to_string(),
                    },
                }),
            )
                .into_response()),
        },
        _ => {
            let path = format!("/v1/files/{file_id}/content");
            forward_raw_to_openai(&state, &headers, &path, "GET", Bytes::new()).await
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
            let cfg = state
                .config
                .anthropic
                .as_ref()
                .ok_or_else(|| ProxyError::Config("no [anthropic] section in config".into()))?
                .clone();
            call_anthropic_batch_create(state, cfg, req).await
        }
        _ => {
            let cfg = state
                .config
                .openai
                .as_ref()
                .ok_or_else(|| ProxyError::Config("no [openai] section in config".into()))?
                .clone();
            let base_url = cfg.base_url.as_deref().unwrap_or("https://api.openai.com");
            let url = format!("{base_url}/v1/batches");
            let api_key = resolve_env(&cfg.api_key);
            let http_resp = state
                .client
                .post(&url)
                .bearer_auth(&api_key)
                .json(&req)
                .send()
                .await?;
            stream_passthrough(http_resp).await
        }
    }
}

async fn call_anthropic_batch_create(
    state: AppState,
    cfg: BackendConfig,
    req: oai::CreateBatchRequest,
) -> Result<Response, ProxyError> {
    let stored = state.file_store.get(&req.input_file_id).ok_or_else(|| {
        ProxyError::Translation(TranslationError::UnsupportedFeature(format!(
            "file '{}' not found in the proxy file store",
            req.input_file_id
        )))
    })?;

    let ant_params = translate_batch_input(&stored.content, &req.endpoint)?;

    let base_url = cfg
        .base_url
        .as_deref()
        .unwrap_or("https://api.anthropic.com");
    let url = format!("{base_url}/v1/messages/batches");
    let api_key = resolve_env(&cfg.api_key);

    debug!(url, "→ Anthropic batch create");

    let http_resp = state
        .client
        .post(&url)
        .header("x-api-key", &api_key)
        .header("anthropic-version", "2023-06-01")
        .header("anthropic-beta", "message-batches-2024-09-24")
        .json(&ant_params)
        .send()
        .await?;

    let status = http_resp.status();
    if !status.is_success() {
        let body = http_resp.text().await.unwrap_or_default();
        if let Ok(ant_err) = serde_json::from_str::<ant::ErrorResponse>(&body) {
            let oai_err = translate_error(ant_err);
            return Ok((
                StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
                Json(oai_err),
            )
                .into_response());
        }
        return Err(ProxyError::Upstream {
            status: status.as_u16(),
            body,
        });
    }

    let ant_batch: ant::MessageBatch = http_resp.json().await?;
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

    let record = state.batch_records.lock().unwrap();
    let rec = record.get(&ant_batch.id).unwrap();
    let oai_batch = translate_anthropic_batch(
        ant_batch,
        rec.input_file_id.clone(),
        rec.endpoint.clone(),
        rec.completion_window.clone(),
        rec.output_file_id.clone(),
        rec.error_file_id.clone(),
    );
    Ok(Json(oai_batch).into_response())
}

async fn batches_get(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(batch_id): Path<String>,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let cfg = state
                .config
                .anthropic
                .as_ref()
                .ok_or_else(|| ProxyError::Config("no [anthropic] section in config".into()))?
                .clone();
            call_anthropic_batch_get(state, cfg, batch_id).await
        }
        _ => {
            let path = format!("/v1/batches/{batch_id}");
            forward_raw_to_openai(&state, &headers, &path, "GET", Bytes::new()).await
        }
    }
}

async fn call_anthropic_batch_get(
    state: AppState,
    cfg: BackendConfig,
    batch_id: String,
) -> Result<Response, ProxyError> {
    let base_url = cfg
        .base_url
        .as_deref()
        .unwrap_or("https://api.anthropic.com");
    let url = format!("{base_url}/v1/messages/batches/{batch_id}");
    let api_key = resolve_env(&cfg.api_key);

    let http_resp = state
        .client
        .get(&url)
        .header("x-api-key", &api_key)
        .header("anthropic-version", "2023-06-01")
        .header("anthropic-beta", "message-batches-2024-09-24")
        .send()
        .await?;

    let status = http_resp.status();
    if !status.is_success() {
        let body = http_resp.text().await.unwrap_or_default();
        if let Ok(ant_err) = serde_json::from_str::<ant::ErrorResponse>(&body) {
            return Ok((
                StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
                Json(translate_error(ant_err)),
            )
                .into_response());
        }
        return Err(ProxyError::Upstream {
            status: status.as_u16(),
            body,
        });
    }

    let ant_batch: ant::MessageBatch = http_resp.json().await?;

    // Lazily fetch results if the batch has ended and we haven't done so yet.
    let is_ended = ant_batch.processing_status == "ended";
    let needs_results = {
        let recs = state.batch_records.lock().unwrap();
        recs.get(&batch_id)
            .map(|r| r.output_file_id.is_none() && r.error_file_id.is_none())
            .unwrap_or(false)
    };

    if is_ended && needs_results {
        fetch_and_store_batch_results(
            &state.client,
            &api_key,
            base_url,
            &batch_id,
            &state.batch_records,
            &state.file_store,
        )
        .await;
    }

    let (input_file_id, endpoint, completion_window, output_file_id, error_file_id) = {
        let recs = state.batch_records.lock().unwrap();
        if let Some(r) = recs.get(&batch_id) {
            (
                r.input_file_id.clone(),
                r.endpoint.clone(),
                r.completion_window.clone(),
                r.output_file_id.clone(),
                r.error_file_id.clone(),
            )
        } else {
            (String::new(), String::new(), "24h".to_string(), None, None)
        }
    };

    let oai_batch = translate_anthropic_batch(
        ant_batch,
        input_file_id,
        endpoint,
        completion_window,
        output_file_id,
        error_file_id,
    );
    Ok(Json(oai_batch).into_response())
}

async fn batches_list(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, ProxyError> {
    match resolve_backend(&headers, &state.config)? {
        "anthropic" => {
            let cfg = state
                .config
                .anthropic
                .as_ref()
                .ok_or_else(|| ProxyError::Config("no [anthropic] section in config".into()))?
                .clone();
            let base_url = cfg
                .base_url
                .as_deref()
                .unwrap_or("https://api.anthropic.com");
            let url = format!("{base_url}/v1/messages/batches");
            let api_key = resolve_env(&cfg.api_key);

            let http_resp = state
                .client
                .get(&url)
                .header("x-api-key", &api_key)
                .header("anthropic-version", "2023-06-01")
                .header("anthropic-beta", "message-batches-2024-09-24")
                .send()
                .await?;

            let status = http_resp.status();
            if !status.is_success() {
                let body = http_resp.text().await.unwrap_or_default();
                return Err(ProxyError::Upstream {
                    status: status.as_u16(),
                    body,
                });
            }

            let ant_list: ant::ListMessageBatchesResponse = http_resp.json().await?;
            let recs = state.batch_records.lock().unwrap();
            let data: Vec<oai::Batch> = ant_list
                .data
                .into_iter()
                .map(|b| {
                    let id = b.id.clone();
                    let (ifid, ep, cw, out, err) = recs.get(&id).map_or(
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
                    );
                    translate_anthropic_batch(b, ifid, ep, cw, out, err)
                })
                .collect();

            let first_id = data.first().map(|b| b.id.clone());
            let last_id = data.last().map(|b| b.id.clone());
            let has_more = ant_list.has_more;

            let resp = oai::ListBatchesResponse {
                object: "list".to_string(),
                data,
                first_id,
                last_id,
                has_more,
            };
            Ok(Json(resp).into_response())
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
            let cfg = state
                .config
                .anthropic
                .as_ref()
                .ok_or_else(|| ProxyError::Config("no [anthropic] section in config".into()))?
                .clone();
            let base_url = cfg
                .base_url
                .as_deref()
                .unwrap_or("https://api.anthropic.com");
            let url = format!("{base_url}/v1/messages/batches/{batch_id}/cancel");
            let api_key = resolve_env(&cfg.api_key);

            let http_resp = state
                .client
                .post(&url)
                .header("x-api-key", &api_key)
                .header("anthropic-version", "2023-06-01")
                .header("anthropic-beta", "message-batches-2024-09-24")
                .send()
                .await?;

            let status = http_resp.status();
            if !status.is_success() {
                let body = http_resp.text().await.unwrap_or_default();
                if let Ok(ant_err) = serde_json::from_str::<ant::ErrorResponse>(&body) {
                    return Ok((
                        StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
                        Json(translate_error(ant_err)),
                    )
                        .into_response());
                }
                return Err(ProxyError::Upstream {
                    status: status.as_u16(),
                    body,
                });
            }

            let ant_batch: ant::MessageBatch = http_resp.json().await?;
            let (ifid, ep, cw, out, err) = {
                let recs = state.batch_records.lock().unwrap();
                recs.get(&batch_id).map_or(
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
            };
            let oai_batch = translate_anthropic_batch(ant_batch, ifid, ep, cw, out, err);
            Ok(Json(oai_batch).into_response())
        }
        _ => {
            let path = format!("/v1/batches/{batch_id}/cancel");
            forward_raw_to_openai(&state, &headers, &path, "POST", Bytes::new()).await
        }
    }
}

/// Fetches Anthropic batch results, translates each line, and writes output /
/// error files into the file store.  Updates the `BatchRecord` in place.
async fn fetch_and_store_batch_results(
    client: &reqwest::Client,
    api_key: &str,
    base_url: &str,
    batch_id: &str,
    batch_records: &Arc<Mutex<HashMap<String, BatchRecord>>>,
    file_store: &FileStore,
) {
    let url = format!("{base_url}/v1/messages/batches/{batch_id}/results");
    let resp = match client
        .get(&url)
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .header("anthropic-beta", "message-batches-2024-09-24")
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            warn!("failed to fetch batch results for {batch_id}: {e}");
            return;
        }
    };

    if !resp.status().is_success() {
        warn!(
            "batch results fetch for {batch_id} returned {}",
            resp.status()
        );
        return;
    }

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
                if is_success {
                    output_lines.push(translated);
                } else {
                    error_lines.push(translated);
                }
            }
            Err(e) => {
                warn!("failed to parse batch result line: {e}");
            }
        }
    }

    let output_file_id = if !output_lines.is_empty() {
        let content = output_lines.join("\n").into_bytes();
        Some(
            file_store
                .upload(
                    format!("{batch_id}_output.jsonl"),
                    oai::FilePurpose::BatchOutput,
                    content,
                )
                .id,
        )
    } else {
        None
    };

    let error_file_id = if !error_lines.is_empty() {
        let content = error_lines.join("\n").into_bytes();
        Some(
            file_store
                .upload(
                    format!("{batch_id}_errors.jsonl"),
                    oai::FilePurpose::BatchOutput,
                    content,
                )
                .id,
        )
    } else {
        None
    };

    if let Ok(mut recs) = batch_records.lock()
        && let Some(rec) = recs.get_mut(batch_id)
    {
        rec.output_file_id = output_file_id;
        rec.error_file_id = error_file_id;
    }
}

/// Generates a pseudo-unique chat completion ID based on the current nanosecond
/// timestamp: `chatcmpl-{nanos}`.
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
            routing: RoutingConfig {
                default_backend: "anthropic".to_string(),
            },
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

    // --- Embeddings ---

    #[tokio::test]
    async fn embeddings_returns_501_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "POST", "/v1/embeddings").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    // --- Images ---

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

    // --- Audio ---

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

    // --- Moderations ---

    #[tokio::test]
    async fn moderations_returns_501_for_anthropic() {
        let app = make_router(anthropic_test_config());
        assert_eq!(
            get_status(app, "POST", "/v1/moderations").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }

    // --- Fine-tuning ---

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

    // --- Files (local store) ---

    #[tokio::test]
    async fn files_list_empty_returns_200_for_anthropic() {
        let app = make_router(anthropic_test_config());
        let req = Request::builder()
            .method("GET")
            .uri("/v1/files")
            .body(Body::empty())
            .unwrap();
        let status = app.oneshot(req).await.unwrap().status();
        assert_eq!(status, StatusCode::OK);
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
        // DELETE of a non-existent file returns 200 with deleted: false
        // (same as OpenAI behaviour).
        let app = make_router(anthropic_test_config());
        let req = Request::builder()
            .method("DELETE")
            .uri("/v1/files/file-does-not-exist")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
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

    // --- 501 error body is well-formed OpenAI error ---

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
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(v["error"]["message"].is_string());
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }
}
