#![allow(dead_code)]
//! OpenAI backend — typed async client and [`Operations<OpenAI>`] impl.
//!
//! [`OpenAiClient`] wraps a [`reqwest::Client`] and an API key/base-URL pair.
//! Every public method maps one-to-one to a REST operation in the OpenAI API
//! (openapi.with-code-samples.yml v2.3.0).
//!
//! Streaming endpoints return the raw [`reqwest::Response`] so callers can
//! pipe SSE or binary data through without buffering.
//! Complex, frequently-changing object schemas (Assistants, Threads, Runs,
//! Messages, Vector Stores, Responses API) use [`serde_json::Value`].

use std::fmt;

use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;

use crate::config::{BackendConfig, resolve_env};
use crate::models::openai as oai;

use super::Operations;

// ============================================================
// Marker type
// ============================================================

/// Zero-sized marker type that selects the OpenAI backend in `Operations<T>`.
pub struct OpenAI;

// ============================================================
// Error
// ============================================================

#[derive(Debug)]
pub enum OpenAiError {
    Http(reqwest::Error),
    Upstream { status: u16, body: String },
}

impl fmt::Display for OpenAiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OpenAiError::Http(e) => write!(f, "openai http error: {e}"),
            OpenAiError::Upstream { status, body } => {
                write!(f, "openai upstream {status}: {body}")
            }
        }
    }
}

impl std::error::Error for OpenAiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            OpenAiError::Http(e) => Some(e),
            OpenAiError::Upstream { .. } => None,
        }
    }
}

impl From<reqwest::Error> for OpenAiError {
    fn from(e: reqwest::Error) -> Self {
        OpenAiError::Http(e)
    }
}

// ============================================================
// Client
// ============================================================

/// Async HTTP client for the OpenAI REST API.
///
/// Construct via [`OpenAiClient::new`], then call any [`Operations<OpenAI>`]
/// method directly or within an axum handler.
pub struct OpenAiClient {
    client: reqwest::Client,
    api_key: String,
    base_url: String,
}

impl OpenAiClient {
    pub fn new(client: reqwest::Client, cfg: &BackendConfig) -> Self {
        Self {
            client,
            api_key: resolve_env(&cfg.api_key),
            base_url: cfg
                .base_url
                .as_deref()
                .unwrap_or("https://api.openai.com")
                .trim_end_matches('/')
                .to_string(),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    // ── Typed helpers ──────────────────────────────────────────────────────

    async fn get_typed<Res>(&self, path: &str) -> Result<Res, OpenAiError>
    where
        Res: DeserializeOwned,
    {
        let resp = self
            .client
            .get(self.url(path))
            .bearer_auth(&self.api_key)
            .send()
            .await?;
        self.expect_json(resp).await
    }

    async fn get_typed_query<Res>(
        &self,
        path: &str,
        query: &[(&str, &str)],
    ) -> Result<Res, OpenAiError>
    where
        Res: DeserializeOwned,
    {
        let resp = self
            .client
            .get(self.url(path))
            .bearer_auth(&self.api_key)
            .query(query)
            .send()
            .await?;
        self.expect_json(resp).await
    }

    async fn get_raw_query(
        &self,
        path: &str,
        query: &[(&str, &str)],
    ) -> Result<reqwest::Response, OpenAiError> {
        let resp = self
            .client
            .get(self.url(path))
            .bearer_auth(&self.api_key)
            .query(query)
            .send()
            .await?;
        self.expect_success_raw(resp).await
    }

    async fn post_json<Req, Res>(&self, path: &str, body: &Req) -> Result<Res, OpenAiError>
    where
        Req: Serialize + Sync,
        Res: DeserializeOwned,
    {
        let resp = self
            .client
            .post(self.url(path))
            .bearer_auth(&self.api_key)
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
    ) -> Result<reqwest::Response, OpenAiError>
    where
        Req: Serialize + Sync,
    {
        let resp = self
            .client
            .post(self.url(path))
            .bearer_auth(&self.api_key)
            .json(body)
            .send()
            .await?;
        self.expect_success_raw(resp).await
    }

    async fn post_multipart<Res>(
        &self,
        path: &str,
        form: reqwest::multipart::Form,
    ) -> Result<Res, OpenAiError>
    where
        Res: DeserializeOwned,
    {
        let resp = self
            .client
            .post(self.url(path))
            .bearer_auth(&self.api_key)
            .multipart(form)
            .send()
            .await?;
        self.expect_json(resp).await
    }

    async fn post_multipart_raw(
        &self,
        path: &str,
        form: reqwest::multipart::Form,
    ) -> Result<reqwest::Response, OpenAiError> {
        let resp = self
            .client
            .post(self.url(path))
            .bearer_auth(&self.api_key)
            .multipart(form)
            .send()
            .await?;
        self.expect_success_raw(resp).await
    }

    /// POST with no body (cancel / pause / resume endpoints).
    async fn post_empty<Res>(&self, path: &str) -> Result<Res, OpenAiError>
    where
        Res: DeserializeOwned,
    {
        let resp = self
            .client
            .post(self.url(path))
            .bearer_auth(&self.api_key)
            .send()
            .await?;
        self.expect_json(resp).await
    }

    async fn post_empty_raw(&self, path: &str) -> Result<reqwest::Response, OpenAiError> {
        let resp = self
            .client
            .post(self.url(path))
            .bearer_auth(&self.api_key)
            .send()
            .await?;
        self.expect_success_raw(resp).await
    }

    async fn delete_typed<Res>(&self, path: &str) -> Result<Res, OpenAiError>
    where
        Res: DeserializeOwned,
    {
        let resp = self
            .client
            .delete(self.url(path))
            .bearer_auth(&self.api_key)
            .send()
            .await?;
        self.expect_json(resp).await
    }

    async fn get_raw(&self, path: &str) -> Result<reqwest::Response, OpenAiError> {
        let resp = self
            .client
            .get(self.url(path))
            .bearer_auth(&self.api_key)
            .send()
            .await?;
        self.expect_success_raw(resp).await
    }

    // ── Response checkers ──────────────────────────────────────────────────

    async fn expect_json<Res>(&self, resp: reqwest::Response) -> Result<Res, OpenAiError>
    where
        Res: DeserializeOwned,
    {
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            return Err(OpenAiError::Upstream { status, body });
        }
        Ok(resp.json::<Res>().await?)
    }

    async fn expect_success_raw(
        &self,
        resp: reqwest::Response,
    ) -> Result<reqwest::Response, OpenAiError> {
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            return Err(OpenAiError::Upstream { status, body });
        }
        Ok(resp)
    }

    // ── Pagination helpers ─────────────────────────────────────────────────

    fn pagination_query<'a>(
        after: Option<&'a str>,
        limit: Option<u32>,
        limit_buf: &'a mut String,
    ) -> Vec<(&'a str, &'a str)> {
        let mut q: Vec<(&str, &str)> = Vec::new();
        if let Some(a) = after {
            q.push(("after", a));
        }
        if let Some(l) = limit {
            *limit_buf = l.to_string();
            q.push(("limit", limit_buf.as_str()));
        }
        q
    }
}

// ============================================================
// Operations<OpenAI> implementation
// ============================================================

impl Operations<OpenAI> for OpenAiClient {
    type Error = OpenAiError;

    // ── Chat completions ────────────────────────────────────────────────────

    async fn create_chat_completion(
        &self,
        req: &oai::CreateChatCompletionRequest,
    ) -> Result<reqwest::Response, OpenAiError> {
        self.post_json_raw("/v1/chat/completions", req).await
    }

    async fn list_chat_completions(
        &self,
        query: &[(&str, &str)],
    ) -> Result<oai::ChatCompletionList, OpenAiError> {
        self.get_typed_query("/v1/chat/completions", query).await
    }

    async fn get_chat_completion(
        &self,
        completion_id: &str,
    ) -> Result<oai::CreateChatCompletionResponse, OpenAiError> {
        self.get_typed(&format!("/v1/chat/completions/{completion_id}"))
            .await
    }

    async fn update_chat_completion(
        &self,
        completion_id: &str,
        req: &oai::UpdateChatCompletionRequest,
    ) -> Result<oai::CreateChatCompletionResponse, OpenAiError> {
        self.post_json(&format!("/v1/chat/completions/{completion_id}"), req)
            .await
    }

    async fn delete_chat_completion(
        &self,
        completion_id: &str,
    ) -> Result<oai::ChatCompletionDeleted, OpenAiError> {
        self.delete_typed(&format!("/v1/chat/completions/{completion_id}"))
            .await
    }

    async fn get_chat_completion_messages(
        &self,
        completion_id: &str,
        query: &[(&str, &str)],
    ) -> Result<Value, OpenAiError> {
        self.get_typed_query(
            &format!("/v1/chat/completions/{completion_id}/messages"),
            query,
        )
        .await
    }

    // ── Legacy completions ──────────────────────────────────────────────────

    async fn create_completion(
        &self,
        req: &oai::CreateCompletionRequest,
    ) -> Result<reqwest::Response, OpenAiError> {
        self.post_json_raw("/v1/completions", req).await
    }

    // ── Responses API ───────────────────────────────────────────────────────

    async fn create_response(&self, req: &Value) -> Result<reqwest::Response, OpenAiError> {
        self.post_json_raw("/v1/responses", req).await
    }

    async fn get_response(
        &self,
        response_id: &str,
        query: &[(&str, &str)],
    ) -> Result<reqwest::Response, OpenAiError> {
        self.get_raw_query(&format!("/v1/responses/{response_id}"), query)
            .await
    }

    async fn delete_response(
        &self,
        response_id: &str,
    ) -> Result<oai::DeleteResponseResponse, OpenAiError> {
        self.delete_typed(&format!("/v1/responses/{response_id}"))
            .await
    }

    async fn cancel_response(
        &self,
        response_id: &str,
    ) -> Result<reqwest::Response, OpenAiError> {
        self.post_empty_raw(&format!("/v1/responses/{response_id}/cancel"))
            .await
    }

    async fn list_response_input_items(
        &self,
        response_id: &str,
        query: &[(&str, &str)],
    ) -> Result<Value, OpenAiError> {
        self.get_typed_query(
            &format!("/v1/responses/{response_id}/input_items"),
            query,
        )
        .await
    }

    async fn compact_response(&self, req: &Value) -> Result<reqwest::Response, OpenAiError> {
        self.post_json_raw("/v1/responses/compact", req).await
    }

    async fn count_response_input_tokens(
        &self,
        req: &Value,
    ) -> Result<oai::TokenCountsResource, OpenAiError> {
        self.post_json("/v1/responses/input_tokens", req).await
    }

    // ── Models ──────────────────────────────────────────────────────────────

    async fn list_models(&self) -> Result<oai::ListModelsResponse, OpenAiError> {
        self.get_typed("/v1/models").await
    }

    async fn retrieve_model(&self, model: &str) -> Result<oai::Model, OpenAiError> {
        self.get_typed(&format!("/v1/models/{model}")).await
    }

    async fn delete_model(&self, model: &str) -> Result<oai::DeleteModelResponse, OpenAiError> {
        self.delete_typed(&format!("/v1/models/{model}")).await
    }

    // ── Embeddings ──────────────────────────────────────────────────────────

    async fn create_embedding(
        &self,
        req: &oai::CreateEmbeddingRequest,
    ) -> Result<oai::CreateEmbeddingResponse, OpenAiError> {
        self.post_json("/v1/embeddings", req).await
    }

    // ── Images ──────────────────────────────────────────────────────────────

    async fn create_image(
        &self,
        req: &oai::CreateImageRequest,
    ) -> Result<oai::ImagesResponse, OpenAiError> {
        self.post_json("/v1/images/generations", req).await
    }

    async fn create_image_edit(
        &self,
        form: reqwest::multipart::Form,
    ) -> Result<oai::ImagesResponse, OpenAiError> {
        self.post_multipart("/v1/images/edits", form).await
    }

    async fn create_image_variation(
        &self,
        form: reqwest::multipart::Form,
    ) -> Result<oai::ImagesResponse, OpenAiError> {
        self.post_multipart("/v1/images/variations", form).await
    }

    // ── Audio ───────────────────────────────────────────────────────────────

    async fn create_speech(
        &self,
        req: &oai::CreateSpeechRequest,
    ) -> Result<reqwest::Response, OpenAiError> {
        self.post_json_raw("/v1/audio/speech", req).await
    }

    async fn create_transcription(
        &self,
        form: reqwest::multipart::Form,
    ) -> Result<reqwest::Response, OpenAiError> {
        self.post_multipart_raw("/v1/audio/transcriptions", form).await
    }

    async fn create_translation(
        &self,
        form: reqwest::multipart::Form,
    ) -> Result<reqwest::Response, OpenAiError> {
        self.post_multipart_raw("/v1/audio/translations", form).await
    }

    // ── Moderations ─────────────────────────────────────────────────────────

    async fn create_moderation(
        &self,
        req: &oai::CreateModerationRequest,
    ) -> Result<oai::CreateModerationResponse, OpenAiError> {
        self.post_json("/v1/moderations", req).await
    }

    // ── Files ───────────────────────────────────────────────────────────────

    async fn upload_file(
        &self,
        form: reqwest::multipart::Form,
    ) -> Result<oai::OpenAIFile, OpenAiError> {
        self.post_multipart("/v1/files", form).await
    }

    async fn list_files(
        &self,
        purpose: Option<&str>,
    ) -> Result<oai::ListFilesResponse, OpenAiError> {
        match purpose {
            Some(p) => self.get_typed_query("/v1/files", &[("purpose", p)]).await,
            None => self.get_typed("/v1/files").await,
        }
    }

    async fn retrieve_file(&self, file_id: &str) -> Result<oai::OpenAIFile, OpenAiError> {
        self.get_typed(&format!("/v1/files/{file_id}")).await
    }

    async fn delete_file(&self, file_id: &str) -> Result<oai::DeleteFileResponse, OpenAiError> {
        self.delete_typed(&format!("/v1/files/{file_id}")).await
    }

    async fn retrieve_file_content(
        &self,
        file_id: &str,
    ) -> Result<reqwest::Response, OpenAiError> {
        self.get_raw(&format!("/v1/files/{file_id}/content")).await
    }

    // ── Batches ─────────────────────────────────────────────────────────────

    async fn create_batch(
        &self,
        req: &oai::CreateBatchRequest,
    ) -> Result<oai::Batch, OpenAiError> {
        self.post_json("/v1/batches", req).await
    }

    async fn list_batches(
        &self,
        after: Option<&str>,
        limit: Option<u32>,
    ) -> Result<oai::ListBatchesResponse, OpenAiError> {
        let mut buf = String::new();
        let q = Self::pagination_query(after, limit, &mut buf);
        self.get_typed_query("/v1/batches", &q).await
    }

    async fn retrieve_batch(&self, batch_id: &str) -> Result<oai::Batch, OpenAiError> {
        self.get_typed(&format!("/v1/batches/{batch_id}")).await
    }

    async fn cancel_batch(&self, batch_id: &str) -> Result<oai::Batch, OpenAiError> {
        self.post_empty(&format!("/v1/batches/{batch_id}/cancel")).await
    }

    // ── Fine-tuning ─────────────────────────────────────────────────────────

    async fn create_fine_tuning_job(
        &self,
        req: &oai::CreateFineTuningJobRequest,
    ) -> Result<oai::FineTuningJob, OpenAiError> {
        self.post_json("/v1/fine_tuning/jobs", req).await
    }

    async fn list_fine_tuning_jobs(
        &self,
        after: Option<&str>,
        limit: Option<u32>,
    ) -> Result<oai::ListPaginatedFineTuningJobsResponse, OpenAiError> {
        let mut buf = String::new();
        let q = Self::pagination_query(after, limit, &mut buf);
        self.get_typed_query("/v1/fine_tuning/jobs", &q).await
    }

    async fn retrieve_fine_tuning_job(
        &self,
        id: &str,
    ) -> Result<oai::FineTuningJob, OpenAiError> {
        self.get_typed(&format!("/v1/fine_tuning/jobs/{id}")).await
    }

    async fn cancel_fine_tuning_job(
        &self,
        id: &str,
    ) -> Result<oai::FineTuningJob, OpenAiError> {
        self.post_empty(&format!("/v1/fine_tuning/jobs/{id}/cancel")).await
    }

    async fn pause_fine_tuning_job(&self, id: &str) -> Result<oai::FineTuningJob, OpenAiError> {
        self.post_empty(&format!("/v1/fine_tuning/jobs/{id}/pause")).await
    }

    async fn resume_fine_tuning_job(&self, id: &str) -> Result<oai::FineTuningJob, OpenAiError> {
        self.post_empty(&format!("/v1/fine_tuning/jobs/{id}/resume")).await
    }

    async fn list_fine_tuning_events(
        &self,
        id: &str,
        after: Option<&str>,
        limit: Option<u32>,
    ) -> Result<oai::ListFineTuningJobEventsResponse, OpenAiError> {
        let mut buf = String::new();
        let q = Self::pagination_query(after, limit, &mut buf);
        self.get_typed_query(&format!("/v1/fine_tuning/jobs/{id}/events"), &q)
            .await
    }

    async fn list_fine_tuning_checkpoints(
        &self,
        id: &str,
        after: Option<&str>,
        limit: Option<u32>,
    ) -> Result<oai::ListFineTuningJobCheckpointsResponse, OpenAiError> {
        let mut buf = String::new();
        let q = Self::pagination_query(after, limit, &mut buf);
        self.get_typed_query(&format!("/v1/fine_tuning/jobs/{id}/checkpoints"), &q)
            .await
    }

    async fn list_fine_tuning_checkpoint_permissions(
        &self,
        checkpoint: &str,
        query: &[(&str, &str)],
    ) -> Result<oai::ListFineTuningCheckpointPermissionResponse, OpenAiError> {
        self.get_typed_query(
            &format!("/v1/fine_tuning/checkpoints/{checkpoint}/permissions"),
            query,
        )
        .await
    }

    async fn create_fine_tuning_checkpoint_permission(
        &self,
        checkpoint: &str,
        req: &oai::CreateFineTuningCheckpointPermissionRequest,
    ) -> Result<oai::ListFineTuningCheckpointPermissionResponse, OpenAiError> {
        self.post_json(
            &format!("/v1/fine_tuning/checkpoints/{checkpoint}/permissions"),
            req,
        )
        .await
    }

    async fn delete_fine_tuning_checkpoint_permission(
        &self,
        checkpoint: &str,
        permission_id: &str,
    ) -> Result<oai::DeleteFineTuningCheckpointPermissionResponse, OpenAiError> {
        self.delete_typed(&format!(
            "/v1/fine_tuning/checkpoints/{checkpoint}/permissions/{permission_id}"
        ))
        .await
    }

    // ── Uploads ─────────────────────────────────────────────────────────────

    async fn create_upload(
        &self,
        req: &oai::CreateUploadRequest,
    ) -> Result<oai::Upload, OpenAiError> {
        self.post_json("/v1/uploads", req).await
    }

    async fn add_upload_part(
        &self,
        upload_id: &str,
        form: reqwest::multipart::Form,
    ) -> Result<oai::UploadPart, OpenAiError> {
        self.post_multipart(&format!("/v1/uploads/{upload_id}/parts"), form)
            .await
    }

    async fn complete_upload(
        &self,
        upload_id: &str,
        req: &oai::CompleteUploadRequest,
    ) -> Result<oai::Upload, OpenAiError> {
        self.post_json(&format!("/v1/uploads/{upload_id}/complete"), req)
            .await
    }

    async fn cancel_upload(&self, upload_id: &str) -> Result<oai::Upload, OpenAiError> {
        self.post_empty(&format!("/v1/uploads/{upload_id}/cancel")).await
    }

    // ── Assistants (deprecated) ─────────────────────────────────────────────

    async fn list_assistants(&self, query: &[(&str, &str)]) -> Result<Value, OpenAiError> {
        self.get_typed_query("/v1/assistants", query).await
    }

    async fn create_assistant(&self, req: &Value) -> Result<Value, OpenAiError> {
        self.post_json("/v1/assistants", req).await
    }

    async fn get_assistant(&self, assistant_id: &str) -> Result<Value, OpenAiError> {
        self.get_typed(&format!("/v1/assistants/{assistant_id}")).await
    }

    async fn modify_assistant(&self, assistant_id: &str, req: &Value) -> Result<Value, OpenAiError> {
        self.post_json(&format!("/v1/assistants/{assistant_id}"), req)
            .await
    }

    async fn delete_assistant(
        &self,
        assistant_id: &str,
    ) -> Result<oai::DeleteAssistantResponse, OpenAiError> {
        self.delete_typed(&format!("/v1/assistants/{assistant_id}"))
            .await
    }

    // ── Threads (deprecated) ────────────────────────────────────────────────

    async fn create_thread(&self, req: &Value) -> Result<Value, OpenAiError> {
        self.post_json("/v1/threads", req).await
    }

    async fn create_thread_and_run(
        &self,
        req: &Value,
    ) -> Result<reqwest::Response, OpenAiError> {
        self.post_json_raw("/v1/threads/runs", req).await
    }

    async fn get_thread(&self, thread_id: &str) -> Result<Value, OpenAiError> {
        self.get_typed(&format!("/v1/threads/{thread_id}")).await
    }

    async fn modify_thread(&self, thread_id: &str, req: &Value) -> Result<Value, OpenAiError> {
        self.post_json(&format!("/v1/threads/{thread_id}"), req).await
    }

    async fn delete_thread(
        &self,
        thread_id: &str,
    ) -> Result<oai::DeleteThreadResponse, OpenAiError> {
        self.delete_typed(&format!("/v1/threads/{thread_id}")).await
    }

    // ── Messages (deprecated) ───────────────────────────────────────────────

    async fn list_messages(
        &self,
        thread_id: &str,
        query: &[(&str, &str)],
    ) -> Result<Value, OpenAiError> {
        self.get_typed_query(&format!("/v1/threads/{thread_id}/messages"), query)
            .await
    }

    async fn create_message(&self, thread_id: &str, req: &Value) -> Result<Value, OpenAiError> {
        self.post_json(&format!("/v1/threads/{thread_id}/messages"), req)
            .await
    }

    async fn get_message(
        &self,
        thread_id: &str,
        message_id: &str,
    ) -> Result<Value, OpenAiError> {
        self.get_typed(&format!("/v1/threads/{thread_id}/messages/{message_id}"))
            .await
    }

    async fn modify_message(
        &self,
        thread_id: &str,
        message_id: &str,
        req: &Value,
    ) -> Result<Value, OpenAiError> {
        self.post_json(
            &format!("/v1/threads/{thread_id}/messages/{message_id}"),
            req,
        )
        .await
    }

    async fn delete_message(
        &self,
        thread_id: &str,
        message_id: &str,
    ) -> Result<oai::DeleteMessageResponse, OpenAiError> {
        self.delete_typed(&format!(
            "/v1/threads/{thread_id}/messages/{message_id}"
        ))
        .await
    }

    // ── Runs (deprecated) ───────────────────────────────────────────────────

    async fn list_runs(
        &self,
        thread_id: &str,
        query: &[(&str, &str)],
    ) -> Result<Value, OpenAiError> {
        self.get_typed_query(&format!("/v1/threads/{thread_id}/runs"), query)
            .await
    }

    async fn create_run(
        &self,
        thread_id: &str,
        req: &Value,
    ) -> Result<reqwest::Response, OpenAiError> {
        self.post_json_raw(&format!("/v1/threads/{thread_id}/runs"), req)
            .await
    }

    async fn get_run(&self, thread_id: &str, run_id: &str) -> Result<Value, OpenAiError> {
        self.get_typed(&format!("/v1/threads/{thread_id}/runs/{run_id}"))
            .await
    }

    async fn modify_run(
        &self,
        thread_id: &str,
        run_id: &str,
        req: &Value,
    ) -> Result<Value, OpenAiError> {
        self.post_json(&format!("/v1/threads/{thread_id}/runs/{run_id}"), req)
            .await
    }

    async fn cancel_run(&self, thread_id: &str, run_id: &str) -> Result<Value, OpenAiError> {
        self.post_empty(&format!("/v1/threads/{thread_id}/runs/{run_id}/cancel"))
            .await
    }

    async fn list_run_steps(
        &self,
        thread_id: &str,
        run_id: &str,
        query: &[(&str, &str)],
    ) -> Result<Value, OpenAiError> {
        self.get_typed_query(
            &format!("/v1/threads/{thread_id}/runs/{run_id}/steps"),
            query,
        )
        .await
    }

    async fn get_run_step(
        &self,
        thread_id: &str,
        run_id: &str,
        step_id: &str,
    ) -> Result<Value, OpenAiError> {
        self.get_typed(&format!(
            "/v1/threads/{thread_id}/runs/{run_id}/steps/{step_id}"
        ))
        .await
    }

    async fn submit_tool_outputs(
        &self,
        thread_id: &str,
        run_id: &str,
        req: &Value,
    ) -> Result<reqwest::Response, OpenAiError> {
        self.post_json_raw(
            &format!("/v1/threads/{thread_id}/runs/{run_id}/submit_tool_outputs"),
            req,
        )
        .await
    }

    // ── Vector Stores (deprecated) ──────────────────────────────────────────

    async fn list_vector_stores(&self, query: &[(&str, &str)]) -> Result<Value, OpenAiError> {
        self.get_typed_query("/v1/vector_stores", query).await
    }

    async fn create_vector_store(&self, req: &Value) -> Result<Value, OpenAiError> {
        self.post_json("/v1/vector_stores", req).await
    }

    async fn get_vector_store(&self, vector_store_id: &str) -> Result<Value, OpenAiError> {
        self.get_typed(&format!("/v1/vector_stores/{vector_store_id}"))
            .await
    }

    async fn modify_vector_store(
        &self,
        vector_store_id: &str,
        req: &Value,
    ) -> Result<Value, OpenAiError> {
        self.post_json(&format!("/v1/vector_stores/{vector_store_id}"), req)
            .await
    }

    async fn delete_vector_store(
        &self,
        vector_store_id: &str,
    ) -> Result<oai::DeleteVectorStoreResponse, OpenAiError> {
        self.delete_typed(&format!("/v1/vector_stores/{vector_store_id}"))
            .await
    }

    async fn create_vector_store_file_batch(
        &self,
        vector_store_id: &str,
        req: &Value,
    ) -> Result<Value, OpenAiError> {
        self.post_json(
            &format!("/v1/vector_stores/{vector_store_id}/file_batches"),
            req,
        )
        .await
    }

    async fn get_vector_store_file_batch(
        &self,
        vector_store_id: &str,
        batch_id: &str,
    ) -> Result<Value, OpenAiError> {
        self.get_typed(&format!(
            "/v1/vector_stores/{vector_store_id}/file_batches/{batch_id}"
        ))
        .await
    }

    async fn cancel_vector_store_file_batch(
        &self,
        vector_store_id: &str,
        batch_id: &str,
    ) -> Result<Value, OpenAiError> {
        self.post_empty(&format!(
            "/v1/vector_stores/{vector_store_id}/file_batches/{batch_id}/cancel"
        ))
        .await
    }

    async fn list_vector_store_file_batch_files(
        &self,
        vector_store_id: &str,
        batch_id: &str,
        query: &[(&str, &str)],
    ) -> Result<Value, OpenAiError> {
        self.get_typed_query(
            &format!("/v1/vector_stores/{vector_store_id}/file_batches/{batch_id}/files"),
            query,
        )
        .await
    }

    async fn list_vector_store_files(
        &self,
        vector_store_id: &str,
        query: &[(&str, &str)],
    ) -> Result<Value, OpenAiError> {
        self.get_typed_query(
            &format!("/v1/vector_stores/{vector_store_id}/files"),
            query,
        )
        .await
    }

    async fn create_vector_store_file(
        &self,
        vector_store_id: &str,
        req: &Value,
    ) -> Result<Value, OpenAiError> {
        self.post_json(&format!("/v1/vector_stores/{vector_store_id}/files"), req)
            .await
    }

    async fn get_vector_store_file(
        &self,
        vector_store_id: &str,
        file_id: &str,
    ) -> Result<Value, OpenAiError> {
        self.get_typed(&format!(
            "/v1/vector_stores/{vector_store_id}/files/{file_id}"
        ))
        .await
    }

    async fn modify_vector_store_file(
        &self,
        vector_store_id: &str,
        file_id: &str,
        req: &Value,
    ) -> Result<Value, OpenAiError> {
        self.post_json(
            &format!("/v1/vector_stores/{vector_store_id}/files/{file_id}"),
            req,
        )
        .await
    }

    async fn delete_vector_store_file(
        &self,
        vector_store_id: &str,
        file_id: &str,
    ) -> Result<oai::DeleteVectorStoreFileResponse, OpenAiError> {
        self.delete_typed(&format!(
            "/v1/vector_stores/{vector_store_id}/files/{file_id}"
        ))
        .await
    }

    async fn get_vector_store_file_content(
        &self,
        vector_store_id: &str,
        file_id: &str,
    ) -> Result<reqwest::Response, OpenAiError> {
        self.get_raw(&format!(
            "/v1/vector_stores/{vector_store_id}/files/{file_id}/content"
        ))
        .await
    }

    async fn search_vector_store(
        &self,
        vector_store_id: &str,
        req: &Value,
    ) -> Result<Value, OpenAiError> {
        self.post_json(&format!("/v1/vector_stores/{vector_store_id}/search"), req)
            .await
    }

    // ── Realtime ────────────────────────────────────────────────────────────

    async fn create_realtime_session(
        &self,
        req: &Value,
    ) -> Result<reqwest::Response, OpenAiError> {
        self.post_json_raw("/v1/realtime/sessions", req).await
    }

    async fn create_realtime_transcription_session(
        &self,
        req: &Value,
    ) -> Result<reqwest::Response, OpenAiError> {
        self.post_json_raw("/v1/realtime/transcription_sessions", req)
            .await
    }
}
