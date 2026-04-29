#![allow(dead_code)]
//! Backend operation traits and implementations.
//!
//! Two traits are defined here:
//!
//! - [`Operations<T>`] — the OpenAI-compatible surface (all endpoints from
//!   openapi.with-code-samples.yml).
//! - [`AnthropicOperations<T>`] — the native Anthropic surface (all stable
//!   endpoints from anthropic-openapi.json).
//!
//! Complex request/response bodies (Assistants, Threads, Runs, Messages, Vector
//! Stores, Responses API) are passed as [`serde_json::Value`] since they are
//! large, frequently evolving schemas; the proxy treats them as opaque JSON.

pub mod anthropic;
pub mod openai;

use serde_json::Value;

use crate::models::openai as oai;

/// Generic async interface for an AI-API backend.
///
/// `T` is a zero-sized marker type that selects the backend
/// (e.g. [`openai::OpenAI`]).  Streaming endpoints return a raw
/// [`reqwest::Response`] so the caller can pipe SSE or binary data through
/// without extra buffering.
pub trait Operations<T> {
    type Error: std::error::Error + Send + Sync + 'static;

    // ── Chat completions ────────────────────────────────────────────────────

    /// POST /v1/chat/completions — may be an SSE stream.
    async fn create_chat_completion(
        &self,
        req: &oai::CreateChatCompletionRequest,
    ) -> Result<reqwest::Response, Self::Error>;

    /// GET /v1/chat/completions — list stored completions (store=true only).
    async fn list_chat_completions(
        &self,
        query: &[(&str, &str)],
    ) -> Result<oai::ChatCompletionList, Self::Error>;

    /// GET /v1/chat/completions/{completion_id}
    async fn get_chat_completion(
        &self,
        completion_id: &str,
    ) -> Result<oai::CreateChatCompletionResponse, Self::Error>;

    /// POST /v1/chat/completions/{completion_id} — update metadata.
    async fn update_chat_completion(
        &self,
        completion_id: &str,
        req: &oai::UpdateChatCompletionRequest,
    ) -> Result<oai::CreateChatCompletionResponse, Self::Error>;

    /// DELETE /v1/chat/completions/{completion_id}
    async fn delete_chat_completion(
        &self,
        completion_id: &str,
    ) -> Result<oai::ChatCompletionDeleted, Self::Error>;

    /// GET /v1/chat/completions/{completion_id}/messages
    async fn get_chat_completion_messages(
        &self,
        completion_id: &str,
        query: &[(&str, &str)],
    ) -> Result<Value, Self::Error>;

    // ── Legacy completions ──────────────────────────────────────────────────

    /// POST /v1/completions — may be an SSE stream.
    async fn create_completion(
        &self,
        req: &oai::CreateCompletionRequest,
    ) -> Result<reqwest::Response, Self::Error>;

    // ── Responses API ───────────────────────────────────────────────────────

    /// POST /v1/responses — may be an SSE stream.
    async fn create_response(&self, req: &Value) -> Result<reqwest::Response, Self::Error>;

    /// GET /v1/responses/{response_id} — may stream if `stream=true`.
    async fn get_response(
        &self,
        response_id: &str,
        query: &[(&str, &str)],
    ) -> Result<reqwest::Response, Self::Error>;

    /// DELETE /v1/responses/{response_id}
    async fn delete_response(
        &self,
        response_id: &str,
    ) -> Result<oai::DeleteResponseResponse, Self::Error>;

    /// POST /v1/responses/{response_id}/cancel
    async fn cancel_response(
        &self,
        response_id: &str,
    ) -> Result<reqwest::Response, Self::Error>;

    /// GET /v1/responses/{response_id}/input_items
    async fn list_response_input_items(
        &self,
        response_id: &str,
        query: &[(&str, &str)],
    ) -> Result<Value, Self::Error>;

    /// POST /v1/responses/compact
    async fn compact_response(&self, req: &Value) -> Result<reqwest::Response, Self::Error>;

    /// POST /v1/responses/input_tokens — count tokens without generating.
    async fn count_response_input_tokens(
        &self,
        req: &Value,
    ) -> Result<oai::TokenCountsResource, Self::Error>;

    // ── Models ──────────────────────────────────────────────────────────────

    /// GET /v1/models
    async fn list_models(&self) -> Result<oai::ListModelsResponse, Self::Error>;

    /// GET /v1/models/{model}
    async fn retrieve_model(&self, model: &str) -> Result<oai::Model, Self::Error>;

    /// DELETE /v1/models/{model}
    async fn delete_model(&self, model: &str) -> Result<oai::DeleteModelResponse, Self::Error>;

    // ── Embeddings ──────────────────────────────────────────────────────────

    /// POST /v1/embeddings
    async fn create_embedding(
        &self,
        req: &oai::CreateEmbeddingRequest,
    ) -> Result<oai::CreateEmbeddingResponse, Self::Error>;

    // ── Images ──────────────────────────────────────────────────────────────

    /// POST /v1/images/generations
    async fn create_image(
        &self,
        req: &oai::CreateImageRequest,
    ) -> Result<oai::ImagesResponse, Self::Error>;

    /// POST /v1/images/edits  (multipart/form-data)
    async fn create_image_edit(
        &self,
        form: reqwest::multipart::Form,
    ) -> Result<oai::ImagesResponse, Self::Error>;

    /// POST /v1/images/variations  (multipart/form-data)
    async fn create_image_variation(
        &self,
        form: reqwest::multipart::Form,
    ) -> Result<oai::ImagesResponse, Self::Error>;

    // ── Audio ───────────────────────────────────────────────────────────────

    /// POST /v1/audio/speech — raw audio bytes.
    async fn create_speech(
        &self,
        req: &oai::CreateSpeechRequest,
    ) -> Result<reqwest::Response, Self::Error>;

    /// POST /v1/audio/transcriptions  (multipart/form-data)
    async fn create_transcription(
        &self,
        form: reqwest::multipart::Form,
    ) -> Result<reqwest::Response, Self::Error>;

    /// POST /v1/audio/translations  (multipart/form-data)
    async fn create_translation(
        &self,
        form: reqwest::multipart::Form,
    ) -> Result<reqwest::Response, Self::Error>;

    // ── Moderations ─────────────────────────────────────────────────────────

    /// POST /v1/moderations
    async fn create_moderation(
        &self,
        req: &oai::CreateModerationRequest,
    ) -> Result<oai::CreateModerationResponse, Self::Error>;

    // ── Files ───────────────────────────────────────────────────────────────

    /// POST /v1/files  (multipart/form-data)
    async fn upload_file(
        &self,
        form: reqwest::multipart::Form,
    ) -> Result<oai::OpenAIFile, Self::Error>;

    /// GET /v1/files
    async fn list_files(
        &self,
        purpose: Option<&str>,
    ) -> Result<oai::ListFilesResponse, Self::Error>;

    /// GET /v1/files/{file_id}
    async fn retrieve_file(&self, file_id: &str) -> Result<oai::OpenAIFile, Self::Error>;

    /// DELETE /v1/files/{file_id}
    async fn delete_file(&self, file_id: &str) -> Result<oai::DeleteFileResponse, Self::Error>;

    /// GET /v1/files/{file_id}/content — raw bytes.
    async fn retrieve_file_content(
        &self,
        file_id: &str,
    ) -> Result<reqwest::Response, Self::Error>;

    // ── Batches ─────────────────────────────────────────────────────────────

    /// POST /v1/batches
    async fn create_batch(
        &self,
        req: &oai::CreateBatchRequest,
    ) -> Result<oai::Batch, Self::Error>;

    /// GET /v1/batches
    async fn list_batches(
        &self,
        after: Option<&str>,
        limit: Option<u32>,
    ) -> Result<oai::ListBatchesResponse, Self::Error>;

    /// GET /v1/batches/{batch_id}
    async fn retrieve_batch(&self, batch_id: &str) -> Result<oai::Batch, Self::Error>;

    /// POST /v1/batches/{batch_id}/cancel
    async fn cancel_batch(&self, batch_id: &str) -> Result<oai::Batch, Self::Error>;

    // ── Fine-tuning ─────────────────────────────────────────────────────────

    /// POST /v1/fine_tuning/jobs
    async fn create_fine_tuning_job(
        &self,
        req: &oai::CreateFineTuningJobRequest,
    ) -> Result<oai::FineTuningJob, Self::Error>;

    /// GET /v1/fine_tuning/jobs
    async fn list_fine_tuning_jobs(
        &self,
        after: Option<&str>,
        limit: Option<u32>,
    ) -> Result<oai::ListPaginatedFineTuningJobsResponse, Self::Error>;

    /// GET /v1/fine_tuning/jobs/{fine_tuning_job_id}
    async fn retrieve_fine_tuning_job(
        &self,
        id: &str,
    ) -> Result<oai::FineTuningJob, Self::Error>;

    /// POST /v1/fine_tuning/jobs/{fine_tuning_job_id}/cancel
    async fn cancel_fine_tuning_job(
        &self,
        id: &str,
    ) -> Result<oai::FineTuningJob, Self::Error>;

    /// POST /v1/fine_tuning/jobs/{fine_tuning_job_id}/pause
    async fn pause_fine_tuning_job(&self, id: &str) -> Result<oai::FineTuningJob, Self::Error>;

    /// POST /v1/fine_tuning/jobs/{fine_tuning_job_id}/resume
    async fn resume_fine_tuning_job(&self, id: &str) -> Result<oai::FineTuningJob, Self::Error>;

    /// GET /v1/fine_tuning/jobs/{fine_tuning_job_id}/events
    async fn list_fine_tuning_events(
        &self,
        id: &str,
        after: Option<&str>,
        limit: Option<u32>,
    ) -> Result<oai::ListFineTuningJobEventsResponse, Self::Error>;

    /// GET /v1/fine_tuning/jobs/{fine_tuning_job_id}/checkpoints
    async fn list_fine_tuning_checkpoints(
        &self,
        id: &str,
        after: Option<&str>,
        limit: Option<u32>,
    ) -> Result<oai::ListFineTuningJobCheckpointsResponse, Self::Error>;

    /// GET /v1/fine_tuning/checkpoints/{fine_tuned_model_checkpoint}/permissions
    async fn list_fine_tuning_checkpoint_permissions(
        &self,
        checkpoint: &str,
        query: &[(&str, &str)],
    ) -> Result<oai::ListFineTuningCheckpointPermissionResponse, Self::Error>;

    /// POST /v1/fine_tuning/checkpoints/{fine_tuned_model_checkpoint}/permissions
    async fn create_fine_tuning_checkpoint_permission(
        &self,
        checkpoint: &str,
        req: &oai::CreateFineTuningCheckpointPermissionRequest,
    ) -> Result<oai::ListFineTuningCheckpointPermissionResponse, Self::Error>;

    /// DELETE /v1/fine_tuning/checkpoints/{checkpoint}/permissions/{permission_id}
    async fn delete_fine_tuning_checkpoint_permission(
        &self,
        checkpoint: &str,
        permission_id: &str,
    ) -> Result<oai::DeleteFineTuningCheckpointPermissionResponse, Self::Error>;

    // ── Uploads ─────────────────────────────────────────────────────────────

    /// POST /v1/uploads
    async fn create_upload(
        &self,
        req: &oai::CreateUploadRequest,
    ) -> Result<oai::Upload, Self::Error>;

    /// POST /v1/uploads/{upload_id}/parts  (multipart/form-data)
    async fn add_upload_part(
        &self,
        upload_id: &str,
        form: reqwest::multipart::Form,
    ) -> Result<oai::UploadPart, Self::Error>;

    /// POST /v1/uploads/{upload_id}/complete
    async fn complete_upload(
        &self,
        upload_id: &str,
        req: &oai::CompleteUploadRequest,
    ) -> Result<oai::Upload, Self::Error>;

    /// POST /v1/uploads/{upload_id}/cancel
    async fn cancel_upload(&self, upload_id: &str) -> Result<oai::Upload, Self::Error>;

    // ── Assistants (deprecated) ─────────────────────────────────────────────

    /// GET /v1/assistants
    async fn list_assistants(&self, query: &[(&str, &str)]) -> Result<Value, Self::Error>;

    /// POST /v1/assistants
    async fn create_assistant(&self, req: &Value) -> Result<Value, Self::Error>;

    /// GET /v1/assistants/{assistant_id}
    async fn get_assistant(&self, assistant_id: &str) -> Result<Value, Self::Error>;

    /// POST /v1/assistants/{assistant_id}
    async fn modify_assistant(&self, assistant_id: &str, req: &Value) -> Result<Value, Self::Error>;

    /// DELETE /v1/assistants/{assistant_id}
    async fn delete_assistant(
        &self,
        assistant_id: &str,
    ) -> Result<oai::DeleteAssistantResponse, Self::Error>;

    // ── Threads (deprecated) ────────────────────────────────────────────────

    /// POST /v1/threads
    async fn create_thread(&self, req: &Value) -> Result<Value, Self::Error>;

    /// POST /v1/threads/runs — create thread and run, may stream.
    async fn create_thread_and_run(
        &self,
        req: &Value,
    ) -> Result<reqwest::Response, Self::Error>;

    /// GET /v1/threads/{thread_id}
    async fn get_thread(&self, thread_id: &str) -> Result<Value, Self::Error>;

    /// POST /v1/threads/{thread_id}
    async fn modify_thread(&self, thread_id: &str, req: &Value) -> Result<Value, Self::Error>;

    /// DELETE /v1/threads/{thread_id}
    async fn delete_thread(
        &self,
        thread_id: &str,
    ) -> Result<oai::DeleteThreadResponse, Self::Error>;

    // ── Messages (deprecated) ───────────────────────────────────────────────

    /// GET /v1/threads/{thread_id}/messages
    async fn list_messages(
        &self,
        thread_id: &str,
        query: &[(&str, &str)],
    ) -> Result<Value, Self::Error>;

    /// POST /v1/threads/{thread_id}/messages
    async fn create_message(&self, thread_id: &str, req: &Value) -> Result<Value, Self::Error>;

    /// GET /v1/threads/{thread_id}/messages/{message_id}
    async fn get_message(
        &self,
        thread_id: &str,
        message_id: &str,
    ) -> Result<Value, Self::Error>;

    /// POST /v1/threads/{thread_id}/messages/{message_id}
    async fn modify_message(
        &self,
        thread_id: &str,
        message_id: &str,
        req: &Value,
    ) -> Result<Value, Self::Error>;

    /// DELETE /v1/threads/{thread_id}/messages/{message_id}
    async fn delete_message(
        &self,
        thread_id: &str,
        message_id: &str,
    ) -> Result<oai::DeleteMessageResponse, Self::Error>;

    // ── Runs (deprecated) ───────────────────────────────────────────────────

    /// GET /v1/threads/{thread_id}/runs
    async fn list_runs(
        &self,
        thread_id: &str,
        query: &[(&str, &str)],
    ) -> Result<Value, Self::Error>;

    /// POST /v1/threads/{thread_id}/runs — may stream.
    async fn create_run(
        &self,
        thread_id: &str,
        req: &Value,
    ) -> Result<reqwest::Response, Self::Error>;

    /// GET /v1/threads/{thread_id}/runs/{run_id}
    async fn get_run(&self, thread_id: &str, run_id: &str) -> Result<Value, Self::Error>;

    /// POST /v1/threads/{thread_id}/runs/{run_id}
    async fn modify_run(
        &self,
        thread_id: &str,
        run_id: &str,
        req: &Value,
    ) -> Result<Value, Self::Error>;

    /// POST /v1/threads/{thread_id}/runs/{run_id}/cancel
    async fn cancel_run(&self, thread_id: &str, run_id: &str) -> Result<Value, Self::Error>;

    /// GET /v1/threads/{thread_id}/runs/{run_id}/steps
    async fn list_run_steps(
        &self,
        thread_id: &str,
        run_id: &str,
        query: &[(&str, &str)],
    ) -> Result<Value, Self::Error>;

    /// GET /v1/threads/{thread_id}/runs/{run_id}/steps/{step_id}
    async fn get_run_step(
        &self,
        thread_id: &str,
        run_id: &str,
        step_id: &str,
    ) -> Result<Value, Self::Error>;

    /// POST /v1/threads/{thread_id}/runs/{run_id}/submit_tool_outputs — may stream.
    async fn submit_tool_outputs(
        &self,
        thread_id: &str,
        run_id: &str,
        req: &Value,
    ) -> Result<reqwest::Response, Self::Error>;

    // ── Vector Stores (deprecated) ──────────────────────────────────────────

    /// GET /v1/vector_stores
    async fn list_vector_stores(&self, query: &[(&str, &str)]) -> Result<Value, Self::Error>;

    /// POST /v1/vector_stores
    async fn create_vector_store(&self, req: &Value) -> Result<Value, Self::Error>;

    /// GET /v1/vector_stores/{vector_store_id}
    async fn get_vector_store(&self, vector_store_id: &str) -> Result<Value, Self::Error>;

    /// POST /v1/vector_stores/{vector_store_id}
    async fn modify_vector_store(
        &self,
        vector_store_id: &str,
        req: &Value,
    ) -> Result<Value, Self::Error>;

    /// DELETE /v1/vector_stores/{vector_store_id}
    async fn delete_vector_store(
        &self,
        vector_store_id: &str,
    ) -> Result<oai::DeleteVectorStoreResponse, Self::Error>;

    /// POST /v1/vector_stores/{vector_store_id}/file_batches
    async fn create_vector_store_file_batch(
        &self,
        vector_store_id: &str,
        req: &Value,
    ) -> Result<Value, Self::Error>;

    /// GET /v1/vector_stores/{vector_store_id}/file_batches/{batch_id}
    async fn get_vector_store_file_batch(
        &self,
        vector_store_id: &str,
        batch_id: &str,
    ) -> Result<Value, Self::Error>;

    /// POST /v1/vector_stores/{vector_store_id}/file_batches/{batch_id}/cancel
    async fn cancel_vector_store_file_batch(
        &self,
        vector_store_id: &str,
        batch_id: &str,
    ) -> Result<Value, Self::Error>;

    /// GET /v1/vector_stores/{vector_store_id}/file_batches/{batch_id}/files
    async fn list_vector_store_file_batch_files(
        &self,
        vector_store_id: &str,
        batch_id: &str,
        query: &[(&str, &str)],
    ) -> Result<Value, Self::Error>;

    /// GET /v1/vector_stores/{vector_store_id}/files
    async fn list_vector_store_files(
        &self,
        vector_store_id: &str,
        query: &[(&str, &str)],
    ) -> Result<Value, Self::Error>;

    /// POST /v1/vector_stores/{vector_store_id}/files
    async fn create_vector_store_file(
        &self,
        vector_store_id: &str,
        req: &Value,
    ) -> Result<Value, Self::Error>;

    /// GET /v1/vector_stores/{vector_store_id}/files/{file_id}
    async fn get_vector_store_file(
        &self,
        vector_store_id: &str,
        file_id: &str,
    ) -> Result<Value, Self::Error>;

    /// POST /v1/vector_stores/{vector_store_id}/files/{file_id}
    async fn modify_vector_store_file(
        &self,
        vector_store_id: &str,
        file_id: &str,
        req: &Value,
    ) -> Result<Value, Self::Error>;

    /// DELETE /v1/vector_stores/{vector_store_id}/files/{file_id}
    async fn delete_vector_store_file(
        &self,
        vector_store_id: &str,
        file_id: &str,
    ) -> Result<oai::DeleteVectorStoreFileResponse, Self::Error>;

    /// GET /v1/vector_stores/{vector_store_id}/files/{file_id}/content
    async fn get_vector_store_file_content(
        &self,
        vector_store_id: &str,
        file_id: &str,
    ) -> Result<reqwest::Response, Self::Error>;

    /// POST /v1/vector_stores/{vector_store_id}/search
    async fn search_vector_store(
        &self,
        vector_store_id: &str,
        req: &Value,
    ) -> Result<Value, Self::Error>;

    // ── Realtime ────────────────────────────────────────────────────────────

    /// POST /v1/realtime/sessions
    async fn create_realtime_session(
        &self,
        req: &Value,
    ) -> Result<reqwest::Response, Self::Error>;

    /// POST /v1/realtime/transcription_sessions
    async fn create_realtime_transcription_session(
        &self,
        req: &Value,
    ) -> Result<reqwest::Response, Self::Error>;
}

// ============================================================
// Native Anthropic API trait
// ============================================================

use crate::models::anthropic as ant;

/// Async interface for the native Anthropic REST API
/// (anthropic-openapi.json — stable, non-beta endpoints).
///
/// `T` is a zero-sized marker type, e.g. [`anthropic::Anthropic`].
pub trait AnthropicOperations<T> {
    type Error: std::error::Error + Send + Sync + 'static;

    // ── Messages ────────────────────────────────────────────────────────────

    /// POST /v1/messages — may be an SSE stream.
    async fn create_message(
        &self,
        req: &ant::CreateMessageParams,
    ) -> Result<reqwest::Response, Self::Error>;

    /// POST /v1/messages/count_tokens
    async fn count_message_tokens(
        &self,
        req: &ant::CountMessageTokensParams,
    ) -> Result<ant::CountMessageTokensResponse, Self::Error>;

    // ── Message Batches ─────────────────────────────────────────────────────

    /// GET /v1/messages/batches
    async fn list_message_batches(
        &self,
        query: &[(&str, &str)],
    ) -> Result<ant::ListMessageBatchesResponse, Self::Error>;

    /// POST /v1/messages/batches
    async fn create_message_batch(
        &self,
        req: &ant::CreateMessageBatchParams,
    ) -> Result<ant::MessageBatch, Self::Error>;

    /// GET /v1/messages/batches/{message_batch_id}
    async fn retrieve_message_batch(
        &self,
        batch_id: &str,
    ) -> Result<ant::MessageBatch, Self::Error>;

    /// POST /v1/messages/batches/{message_batch_id}/cancel
    async fn cancel_message_batch(
        &self,
        batch_id: &str,
    ) -> Result<ant::MessageBatch, Self::Error>;

    /// GET /v1/messages/batches/{message_batch_id}/results — NDJSON stream.
    async fn get_message_batch_results(
        &self,
        batch_id: &str,
    ) -> Result<reqwest::Response, Self::Error>;

    /// DELETE /v1/messages/batches/{message_batch_id}
    async fn delete_message_batch(
        &self,
        batch_id: &str,
    ) -> Result<ant::DeleteMessageBatchResponse, Self::Error>;

    // ── Models ──────────────────────────────────────────────────────────────

    /// GET /v1/models
    async fn list_models(
        &self,
        query: &[(&str, &str)],
    ) -> Result<ant::ListModelsResponse, Self::Error>;

    /// GET /v1/models/{model_id}
    async fn get_model(&self, model_id: &str) -> Result<ant::ModelInfo, Self::Error>;

    // ── Legacy Text Completion ───────────────────────────────────────────────

    /// POST /v1/complete — may stream.
    async fn create_completion(
        &self,
        req: &ant::CompletionRequest,
    ) -> Result<reqwest::Response, Self::Error>;

    // ── Files ───────────────────────────────────────────────────────────────

    /// GET /v1/files
    async fn list_files(
        &self,
        query: &[(&str, &str)],
    ) -> Result<ant::FileListResponse, Self::Error>;

    /// POST /v1/files  (multipart/form-data)
    async fn upload_file(
        &self,
        form: reqwest::multipart::Form,
    ) -> Result<ant::FileMetadataSchema, Self::Error>;

    /// DELETE /v1/files/{file_id}
    async fn delete_file(
        &self,
        file_id: &str,
    ) -> Result<ant::FileDeleteResponse, Self::Error>;

    /// GET /v1/files/{file_id}
    async fn get_file_metadata(
        &self,
        file_id: &str,
    ) -> Result<ant::FileMetadataSchema, Self::Error>;

    /// GET /v1/files/{file_id}/content — raw bytes.
    async fn download_file(
        &self,
        file_id: &str,
    ) -> Result<reqwest::Response, Self::Error>;

    // ── Skills ──────────────────────────────────────────────────────────────

    /// GET /v1/skills
    async fn list_skills(
        &self,
        query: &[(&str, &str)],
    ) -> Result<ant::ListSkillsResponse, Self::Error>;

    /// POST /v1/skills  (multipart/form-data)
    async fn create_skill(
        &self,
        form: reqwest::multipart::Form,
    ) -> Result<ant::Skill, Self::Error>;

    /// DELETE /v1/skills/{skill_id}
    async fn delete_skill(
        &self,
        skill_id: &str,
    ) -> Result<ant::DeleteSkillResponse, Self::Error>;

    /// GET /v1/skills/{skill_id}
    async fn get_skill(&self, skill_id: &str) -> Result<ant::Skill, Self::Error>;

    /// GET /v1/skills/{skill_id}/versions
    async fn list_skill_versions(
        &self,
        skill_id: &str,
        query: &[(&str, &str)],
    ) -> Result<ant::ListSkillVersionsResponse, Self::Error>;

    /// POST /v1/skills/{skill_id}/versions  (multipart/form-data)
    async fn create_skill_version(
        &self,
        skill_id: &str,
        form: reqwest::multipart::Form,
    ) -> Result<ant::SkillVersion, Self::Error>;

    /// DELETE /v1/skills/{skill_id}/versions/{version}
    async fn delete_skill_version(
        &self,
        skill_id: &str,
        version: &str,
    ) -> Result<ant::DeleteSkillVersionResponse, Self::Error>;

    /// GET /v1/skills/{skill_id}/versions/{version}
    async fn get_skill_version(
        &self,
        skill_id: &str,
        version: &str,
    ) -> Result<ant::SkillVersion, Self::Error>;
}
