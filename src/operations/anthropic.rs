#![allow(dead_code)]
//! Anthropic native backend — typed async client and [`AnthropicOperations<Anthropic>`] impl.
//!
//! [`AnthropicClient`] wraps a [`reqwest::Client`] and an API key.  Every
//! public method maps one-to-one to a stable REST operation in the Anthropic
//! API (anthropic-openapi.json).
//!
//! Key differences from the OpenAI client:
//! - Auth uses `x-api-key` (not `Authorization: Bearer`)
//! - Every request carries `anthropic-version: 2023-06-01`
//! - Streaming / batch-results endpoints return raw [`reqwest::Response`]

use std::fmt;

use serde::{Serialize, de::DeserializeOwned};

use crate::config::{BackendConfig, resolve_env};
use crate::models::anthropic as ant;

use super::AnthropicOperations;

// ============================================================
// Marker type
// ============================================================

/// Zero-sized marker type that selects the Anthropic backend.
pub struct Anthropic;

// ============================================================
// Error
// ============================================================

#[derive(Debug)]
pub enum AnthropicError {
    Http(reqwest::Error),
    Upstream { status: u16, body: String },
}

impl fmt::Display for AnthropicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AnthropicError::Http(e) => write!(f, "anthropic http error: {e}"),
            AnthropicError::Upstream { status, body } => {
                write!(f, "anthropic upstream {status}: {body}")
            }
        }
    }
}

impl std::error::Error for AnthropicError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AnthropicError::Http(e) => Some(e),
            AnthropicError::Upstream { .. } => None,
        }
    }
}

impl From<reqwest::Error> for AnthropicError {
    fn from(e: reqwest::Error) -> Self {
        AnthropicError::Http(e)
    }
}

// ============================================================
// Client
// ============================================================

/// Async HTTP client for the native Anthropic REST API.
///
/// Construct with [`AnthropicClient::new`], then call any
/// [`AnthropicOperations<Anthropic>`] method directly or from an axum handler.
pub struct AnthropicClient {
    client: reqwest::Client,
    api_key: String,
    api_version: String,
    base_url: String,
}

impl AnthropicClient {
    pub fn new(client: reqwest::Client, cfg: &BackendConfig) -> Self {
        Self {
            client,
            api_key: resolve_env(&cfg.api_key),
            api_version: "2023-06-01".to_string(),
            base_url: cfg
                .base_url
                .as_deref()
                .unwrap_or("https://api.anthropic.com")
                .trim_end_matches('/')
                .to_string(),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    /// Start a request with the standard Anthropic auth headers pre-applied.
    fn auth(&self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        builder
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", &self.api_version)
    }

    // ── Typed helpers ──────────────────────────────────────────────────────

    async fn get_typed<Res>(&self, path: &str) -> Result<Res, AnthropicError>
    where
        Res: DeserializeOwned,
    {
        let resp = self.auth(self.client.get(self.url(path))).send().await?;
        self.expect_json(resp).await
    }

    async fn get_typed_query<Res>(
        &self,
        path: &str,
        query: &[(&str, &str)],
    ) -> Result<Res, AnthropicError>
    where
        Res: DeserializeOwned,
    {
        let resp = self
            .auth(self.client.get(self.url(path)))
            .query(query)
            .send()
            .await?;
        self.expect_json(resp).await
    }

    async fn post_json<Req, Res>(&self, path: &str, body: &Req) -> Result<Res, AnthropicError>
    where
        Req: Serialize + Sync,
        Res: DeserializeOwned,
    {
        let resp = self
            .auth(self.client.post(self.url(path)))
            .json(body)
            .send()
            .await?;
        self.expect_json(resp).await
    }

    /// POST JSON; return raw response for streaming endpoints.
    async fn post_json_raw<Req>(
        &self,
        path: &str,
        body: &Req,
    ) -> Result<reqwest::Response, AnthropicError>
    where
        Req: Serialize + Sync,
    {
        let resp = self
            .auth(self.client.post(self.url(path)))
            .json(body)
            .send()
            .await?;
        self.expect_success_raw(resp).await
    }

    async fn post_multipart<Res>(
        &self,
        path: &str,
        form: reqwest::multipart::Form,
    ) -> Result<Res, AnthropicError>
    where
        Res: DeserializeOwned,
    {
        let resp = self
            .auth(self.client.post(self.url(path)))
            .multipart(form)
            .send()
            .await?;
        self.expect_json(resp).await
    }

    /// POST with no body (e.g. cancel endpoints).
    async fn post_empty<Res>(&self, path: &str) -> Result<Res, AnthropicError>
    where
        Res: DeserializeOwned,
    {
        let resp = self
            .auth(self.client.post(self.url(path)))
            .send()
            .await?;
        self.expect_json(resp).await
    }

    async fn delete_typed<Res>(&self, path: &str) -> Result<Res, AnthropicError>
    where
        Res: DeserializeOwned,
    {
        let resp = self
            .auth(self.client.delete(self.url(path)))
            .send()
            .await?;
        self.expect_json(resp).await
    }

    async fn get_raw(&self, path: &str) -> Result<reqwest::Response, AnthropicError> {
        let resp = self.auth(self.client.get(self.url(path))).send().await?;
        self.expect_success_raw(resp).await
    }

    // ── Response checkers ──────────────────────────────────────────────────

    async fn expect_json<Res>(&self, resp: reqwest::Response) -> Result<Res, AnthropicError>
    where
        Res: DeserializeOwned,
    {
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            return Err(AnthropicError::Upstream { status, body });
        }
        Ok(resp.json::<Res>().await?)
    }

    async fn expect_success_raw(
        &self,
        resp: reqwest::Response,
    ) -> Result<reqwest::Response, AnthropicError> {
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            return Err(AnthropicError::Upstream { status, body });
        }
        Ok(resp)
    }
}

// ============================================================
// AnthropicOperations<Anthropic> implementation
// ============================================================

impl AnthropicOperations<Anthropic> for AnthropicClient {
    type Error = AnthropicError;

    // ── Messages ────────────────────────────────────────────────────────────

    async fn create_message(
        &self,
        req: &ant::CreateMessageParams,
    ) -> Result<reqwest::Response, AnthropicError> {
        self.post_json_raw("/v1/messages", req).await
    }

    async fn count_message_tokens(
        &self,
        req: &ant::CountMessageTokensParams,
    ) -> Result<ant::CountMessageTokensResponse, AnthropicError> {
        self.post_json("/v1/messages/count_tokens", req).await
    }

    // ── Message Batches ─────────────────────────────────────────────────────

    async fn list_message_batches(
        &self,
        query: &[(&str, &str)],
    ) -> Result<ant::ListMessageBatchesResponse, AnthropicError> {
        self.get_typed_query("/v1/messages/batches", query).await
    }

    async fn create_message_batch(
        &self,
        req: &ant::CreateMessageBatchParams,
    ) -> Result<ant::MessageBatch, AnthropicError> {
        self.post_json("/v1/messages/batches", req).await
    }

    async fn retrieve_message_batch(
        &self,
        batch_id: &str,
    ) -> Result<ant::MessageBatch, AnthropicError> {
        self.get_typed(&format!("/v1/messages/batches/{batch_id}"))
            .await
    }

    async fn cancel_message_batch(
        &self,
        batch_id: &str,
    ) -> Result<ant::MessageBatch, AnthropicError> {
        self.post_empty(&format!("/v1/messages/batches/{batch_id}/cancel"))
            .await
    }

    async fn get_message_batch_results(
        &self,
        batch_id: &str,
    ) -> Result<reqwest::Response, AnthropicError> {
        self.get_raw(&format!("/v1/messages/batches/{batch_id}/results"))
            .await
    }

    async fn delete_message_batch(
        &self,
        batch_id: &str,
    ) -> Result<ant::DeleteMessageBatchResponse, AnthropicError> {
        self.delete_typed(&format!("/v1/messages/batches/{batch_id}"))
            .await
    }

    // ── Models ──────────────────────────────────────────────────────────────

    async fn list_models(
        &self,
        query: &[(&str, &str)],
    ) -> Result<ant::ListModelsResponse, AnthropicError> {
        self.get_typed_query("/v1/models", query).await
    }

    async fn get_model(&self, model_id: &str) -> Result<ant::ModelInfo, AnthropicError> {
        self.get_typed(&format!("/v1/models/{model_id}")).await
    }

    // ── Legacy Text Completion ───────────────────────────────────────────────

    async fn create_completion(
        &self,
        req: &ant::CompletionRequest,
    ) -> Result<reqwest::Response, AnthropicError> {
        self.post_json_raw("/v1/complete", req).await
    }

    // ── Files ───────────────────────────────────────────────────────────────

    async fn list_files(
        &self,
        query: &[(&str, &str)],
    ) -> Result<ant::FileListResponse, AnthropicError> {
        self.get_typed_query("/v1/files", query).await
    }

    async fn upload_file(
        &self,
        form: reqwest::multipart::Form,
    ) -> Result<ant::FileMetadataSchema, AnthropicError> {
        self.post_multipart("/v1/files", form).await
    }

    async fn delete_file(
        &self,
        file_id: &str,
    ) -> Result<ant::FileDeleteResponse, AnthropicError> {
        self.delete_typed(&format!("/v1/files/{file_id}")).await
    }

    async fn get_file_metadata(
        &self,
        file_id: &str,
    ) -> Result<ant::FileMetadataSchema, AnthropicError> {
        self.get_typed(&format!("/v1/files/{file_id}")).await
    }

    async fn download_file(&self, file_id: &str) -> Result<reqwest::Response, AnthropicError> {
        self.get_raw(&format!("/v1/files/{file_id}/content")).await
    }

    // ── Skills ──────────────────────────────────────────────────────────────

    async fn list_skills(
        &self,
        query: &[(&str, &str)],
    ) -> Result<ant::ListSkillsResponse, AnthropicError> {
        self.get_typed_query("/v1/skills", query).await
    }

    async fn create_skill(
        &self,
        form: reqwest::multipart::Form,
    ) -> Result<ant::Skill, AnthropicError> {
        self.post_multipart("/v1/skills", form).await
    }

    async fn delete_skill(
        &self,
        skill_id: &str,
    ) -> Result<ant::DeleteSkillResponse, AnthropicError> {
        self.delete_typed(&format!("/v1/skills/{skill_id}")).await
    }

    async fn get_skill(&self, skill_id: &str) -> Result<ant::Skill, AnthropicError> {
        self.get_typed(&format!("/v1/skills/{skill_id}")).await
    }

    async fn list_skill_versions(
        &self,
        skill_id: &str,
        query: &[(&str, &str)],
    ) -> Result<ant::ListSkillVersionsResponse, AnthropicError> {
        self.get_typed_query(&format!("/v1/skills/{skill_id}/versions"), query)
            .await
    }

    async fn create_skill_version(
        &self,
        skill_id: &str,
        form: reqwest::multipart::Form,
    ) -> Result<ant::SkillVersion, AnthropicError> {
        self.post_multipart(&format!("/v1/skills/{skill_id}/versions"), form)
            .await
    }

    async fn delete_skill_version(
        &self,
        skill_id: &str,
        version: &str,
    ) -> Result<ant::DeleteSkillVersionResponse, AnthropicError> {
        self.delete_typed(&format!("/v1/skills/{skill_id}/versions/{version}"))
            .await
    }

    async fn get_skill_version(
        &self,
        skill_id: &str,
        version: &str,
    ) -> Result<ant::SkillVersion, AnthropicError> {
        self.get_typed(&format!("/v1/skills/{skill_id}/versions/{version}"))
            .await
    }
}
