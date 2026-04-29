//! Integration tests for `/v1/files` — upload, list, retrieve, download, delete.
//!
//! The Anthropic backend uses an in-proxy file store (no real Anthropic files
//! API call), so these tests are cheap and only require `ANTHROPIC_API_KEY`
//! for the Anthropic-backend path.  OpenAI-backend tests forward to the real
//! OpenAI Files API.

mod common;

use serde_json::json;

// ── helpers ───────────────────────────────────────────────────────────────────

/// Build a minimal JSONL batch file content (one line).
fn batch_jsonl() -> Vec<u8> {
    let line = json!({
        "custom_id": "req-1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "claude-haiku-4-5-20251001",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 5
        }
    });
    format!("{line}\n").into_bytes()
}

// ── Anthropic backend (in-proxy file store) ───────────────────────────────────

/// Full CRUD lifecycle on the Anthropic proxy file store.
#[tokio::test]
async fn files_crud_anthropic_backend() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP files_crud_anthropic_backend: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    // 1. Upload a file
    let form = reqwest::multipart::Form::new()
        .text("purpose", "batch")
        .part(
            "file",
            reqwest::multipart::Part::bytes(batch_jsonl())
                .file_name("batch.jsonl")
                .mime_str("application/json")
                .expect("mime"),
        );
    let upload_resp = client
        .post(format!("{base}/v1/files"))
        .header("x-bb-backend", "anthropic")
        .multipart(form)
        .send()
        .await
        .expect("upload file");
    assert_eq!(upload_resp.status(), 200, "upload should succeed");
    let uploaded: serde_json::Value = upload_resp.json().await.expect("parse upload response");
    let file_id = uploaded["id"].as_str().expect("file id");
    assert!(!file_id.is_empty());

    // 2. List files — our file should appear
    let list_resp = client
        .get(format!("{base}/v1/files"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("list files");
    assert_eq!(list_resp.status(), 200);
    let list: serde_json::Value = list_resp.json().await.expect("parse list");
    assert_eq!(list["object"], "list");
    let ids: Vec<&str> = list["data"]
        .as_array()
        .expect("data array")
        .iter()
        .filter_map(|f| f["id"].as_str())
        .collect();
    assert!(ids.contains(&file_id), "uploaded file should appear in list; ids={ids:?}");

    // 3. Retrieve file metadata
    let get_resp = client
        .get(format!("{base}/v1/files/{file_id}"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("get file");
    assert_eq!(get_resp.status(), 200);
    let meta: serde_json::Value = get_resp.json().await.expect("parse meta");
    assert_eq!(meta["id"], uploaded["id"]);

    // 4. Download file content
    let content_resp = client
        .get(format!("{base}/v1/files/{file_id}/content"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("get content");
    assert_eq!(content_resp.status(), 200);
    let bytes = content_resp.bytes().await.expect("read bytes");
    assert!(!bytes.is_empty(), "file content should not be empty");

    // 5. Delete the file
    let del_resp = client
        .delete(format!("{base}/v1/files/{file_id}"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("delete file");
    assert_eq!(del_resp.status(), 200);
    let del: serde_json::Value = del_resp.json().await.expect("parse delete");
    assert_eq!(del["deleted"], true);

    // 6. After deletion, GET should return 404
    let after_del_resp = client
        .get(format!("{base}/v1/files/{file_id}"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("get after delete");
    assert_eq!(after_del_resp.status(), 404);
}

/// Non-existent file returns 404 on the Anthropic proxy store.
#[tokio::test]
async fn files_get_nonexistent_anthropic_returns_404() {
    let config = common::anthropic_stub_config();
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .get(format!("{base}/v1/files/file-does-not-exist"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("send");
    assert_eq!(resp.status(), 404);
}

/// Deleting a non-existent file from the Anthropic proxy store returns 200
/// with `deleted: false`.
#[tokio::test]
async fn files_delete_nonexistent_anthropic_returns_200_not_deleted() {
    let config = common::anthropic_stub_config();
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .delete(format!("{base}/v1/files/file-ghost"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("send");
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse JSON");
    assert_eq!(body["deleted"], false);
}

/// Empty list on a fresh Anthropic proxy store.
#[tokio::test]
async fn files_list_empty_anthropic_returns_200() {
    let config = common::anthropic_stub_config();
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .get(format!("{base}/v1/files"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("send");
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse");
    assert_eq!(body["object"], "list");
    assert_eq!(body["data"].as_array().map(|a| a.len()).unwrap_or(99), 0);
}

// ── OpenAI backend (real Files API) ──────────────────────────────────────────

/// Full CRUD lifecycle against the real OpenAI Files API.
#[tokio::test]
async fn files_crud_openai_backend() {
    let Some(config) = common::openai_config() else {
        eprintln!("SKIP files_crud_openai_backend: OPENAI_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    // 1. Upload
    let form = reqwest::multipart::Form::new()
        .text("purpose", "batch")
        .part(
            "file",
            reqwest::multipart::Part::bytes(batch_jsonl())
                .file_name("batch.jsonl")
                .mime_str("application/json")
                .expect("mime"),
        );
    let upload_resp = client
        .post(format!("{base}/v1/files"))
        .header("x-bb-backend", "openai")
        .multipart(form)
        .send()
        .await
        .expect("upload file");
    assert_eq!(upload_resp.status(), 200, "upload should succeed");
    let uploaded: serde_json::Value = upload_resp.json().await.expect("parse upload");
    let file_id = uploaded["id"].as_str().expect("file id").to_string();
    assert!(file_id.starts_with("file-"), "OpenAI file id should start with 'file-'");

    // 2. Retrieve metadata
    let get_resp = client
        .get(format!("{base}/v1/files/{file_id}"))
        .header("x-bb-backend", "openai")
        .send()
        .await
        .expect("get file");
    assert_eq!(get_resp.status(), 200);
    let meta: serde_json::Value = get_resp.json().await.expect("parse meta");
    assert_eq!(meta["id"].as_str().unwrap_or(""), file_id);

    // 3. List files — uploaded file should appear
    let list_resp = client
        .get(format!("{base}/v1/files"))
        .header("x-bb-backend", "openai")
        .send()
        .await
        .expect("list files");
    assert_eq!(list_resp.status(), 200);
    let list: serde_json::Value = list_resp.json().await.expect("parse list");
    let ids: Vec<&str> = list["data"]
        .as_array()
        .expect("data array")
        .iter()
        .filter_map(|f| f["id"].as_str())
        .collect();
    assert!(ids.contains(&file_id.as_str()), "uploaded file should be in list");

    // 4. Delete
    let del_resp = client
        .delete(format!("{base}/v1/files/{file_id}"))
        .header("x-bb-backend", "openai")
        .send()
        .await
        .expect("delete file");
    assert_eq!(del_resp.status(), 200);
    let del: serde_json::Value = del_resp.json().await.expect("parse delete");
    assert_eq!(del["deleted"], true);
}
