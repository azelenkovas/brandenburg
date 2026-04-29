//! Integration tests for `/v1/batches` — the OpenAI-compatible batch surface.
//!
//! Anthropic backend: the proxy translates JSONL → Anthropic MessageBatch.
//! OpenAI backend:    the proxy forwards directly to the OpenAI Batches API.
//!
//! Both paths create a batch and immediately cancel it to keep costs minimal.

mod common;

use serde_json::json;

// ── helpers ───────────────────────────────────────────────────────────────────

/// One-line JSONL file for a single chat completion batch request.
fn batch_jsonl(model: &str) -> Vec<u8> {
    let line = json!({
        "custom_id": "req-1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 5
        }
    });
    format!("{line}\n").into_bytes()
}

async fn upload_batch_file(
    client: &reqwest::Client,
    base: &str,
    backend: &str,
    model: &str,
) -> String {
    let form = reqwest::multipart::Form::new()
        .text("purpose", "batch")
        .part(
            "file",
            reqwest::multipart::Part::bytes(batch_jsonl(model))
                .file_name("batch.jsonl")
                .mime_str("application/json")
                .expect("mime"),
        );
    let resp = client
        .post(format!("{base}/v1/files"))
        .header("x-bb-backend", backend)
        .multipart(form)
        .send()
        .await
        .expect("upload batch file");
    assert_eq!(resp.status(), 200, "file upload must succeed");
    let body: serde_json::Value = resp.json().await.expect("parse upload body");
    body["id"].as_str().expect("file id").to_string()
}

// ── Anthropic backend ────────────────────────────────────────────────────────

/// Create → list → get → cancel a batch via the Anthropic backend.
#[tokio::test]
async fn batches_create_list_get_cancel_anthropic() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP batches_anthropic: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    // Upload the input file to the proxy's in-memory file store
    let file_id = upload_batch_file(&client, &base, "anthropic", "claude-haiku-4-5-20251001").await;

    // Create the batch
    let create_resp = client
        .post(format!("{base}/v1/batches"))
        .header("x-bb-backend", "anthropic")
        .json(&json!({
            "input_file_id": file_id,
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h"
        }))
        .send()
        .await
        .expect("create batch");
    assert_eq!(create_resp.status(), 200, "batch create must return 200");
    let batch: serde_json::Value = create_resp.json().await.expect("parse batch");
    let batch_id = batch["id"].as_str().expect("batch id").to_string();
    assert!(!batch_id.is_empty());
    let status = batch["status"].as_str().unwrap_or("");
    assert!(
        matches!(status, "in_progress" | "validating" | "finalizing"),
        "unexpected status after create: {status}"
    );

    // List batches — our batch should appear
    let list_resp = client
        .get(format!("{base}/v1/batches"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("list batches");
    assert_eq!(list_resp.status(), 200);
    let list: serde_json::Value = list_resp.json().await.expect("parse list");
    assert_eq!(list["object"], "list");
    let batch_ids: Vec<&str> = list["data"]
        .as_array()
        .expect("data array")
        .iter()
        .filter_map(|b| b["id"].as_str())
        .collect();
    assert!(
        batch_ids.contains(&batch_id.as_str()),
        "created batch should appear in list; ids={batch_ids:?}"
    );

    // Retrieve the batch by ID
    let get_resp = client
        .get(format!("{base}/v1/batches/{batch_id}"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("get batch");
    assert_eq!(get_resp.status(), 200);
    let got: serde_json::Value = get_resp.json().await.expect("parse get");
    assert_eq!(got["id"].as_str().unwrap_or(""), batch_id);

    // Cancel the batch
    let cancel_resp = client
        .post(format!("{base}/v1/batches/{batch_id}/cancel"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("cancel batch");
    // Cancel may return 200 or a 4xx if already ended; both are acceptable.
    assert!(
        cancel_resp.status().as_u16() < 500,
        "cancel should not return a 5xx"
    );
}

// ── OpenAI backend ────────────────────────────────────────────────────────────

/// Create → get → cancel a batch via the OpenAI backend.
#[tokio::test]
async fn batches_create_get_cancel_openai() {
    let Some(config) = common::openai_config() else {
        eprintln!("SKIP batches_openai: OPENAI_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    // Upload the input file through the proxy to the real OpenAI Files API
    let file_id = upload_batch_file(&client, &base, "openai", "gpt-4o-mini").await;

    // Create the batch on OpenAI
    let create_resp = client
        .post(format!("{base}/v1/batches"))
        .header("x-bb-backend", "openai")
        .json(&json!({
            "input_file_id": file_id,
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h"
        }))
        .send()
        .await
        .expect("create batch");
    assert_eq!(create_resp.status(), 200, "OpenAI batch create must succeed");
    let batch: serde_json::Value = create_resp.json().await.expect("parse");
    let batch_id = batch["id"].as_str().expect("batch id").to_string();
    assert!(batch_id.starts_with("batch_"), "OpenAI batch id should start with 'batch_'");

    // Retrieve by ID
    let get_resp = client
        .get(format!("{base}/v1/batches/{batch_id}"))
        .header("x-bb-backend", "openai")
        .send()
        .await
        .expect("get batch");
    assert_eq!(get_resp.status(), 200);
    let got: serde_json::Value = get_resp.json().await.expect("parse");
    assert_eq!(got["id"].as_str().unwrap_or(""), batch_id);

    // Cancel to avoid processing charges
    let cancel_resp = client
        .post(format!("{base}/v1/batches/{batch_id}/cancel"))
        .header("x-bb-backend", "openai")
        .send()
        .await
        .expect("cancel batch");
    assert!(cancel_resp.status().as_u16() < 500, "cancel should not 5xx");

    // Clean up uploaded file
    let _ = client
        .delete(format!("{base}/v1/files/{file_id}"))
        .header("x-bb-backend", "openai")
        .send()
        .await;
}

/// GET /v1/batches (list) on OpenAI backend returns the standard list shape.
#[tokio::test]
async fn batches_list_openai() {
    let Some(config) = common::openai_config() else {
        eprintln!("SKIP batches_list_openai: OPENAI_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .get(format!("{base}/v1/batches"))
        .header("x-bb-backend", "openai")
        .send()
        .await
        .expect("list batches");
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse");
    assert_eq!(body["object"], "list");
    assert!(body["data"].is_array());
}
