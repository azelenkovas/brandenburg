//! Integration tests for `/v1/messages/batches` — Anthropic-native batch surface.
//!
//! All endpoints here are Anthropic-only; the OpenAI backend returns 501.
//! Tests create a batch and immediately cancel it to avoid processing charges.

mod common;

use serde_json::json;

const HAIKU: &str = "claude-haiku-4-5-20251001";

fn minimal_batch_params() -> serde_json::Value {
    json!({
        "requests": [{
            "custom_id": "req-1",
            "params": {
                "model": HAIKU,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 5
            }
        }]
    })
}

// ── create / cancel ───────────────────────────────────────────────────────────

/// Create and immediately cancel an Anthropic message batch.
#[tokio::test]
async fn message_batches_create_and_cancel() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP message_batches_create_and_cancel: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    // Create
    let create_resp = client
        .post(format!("{base}/v1/messages/batches"))
        .header("x-bb-backend", "anthropic")
        .json(&minimal_batch_params())
        .send()
        .await
        .expect("POST /v1/messages/batches");
    assert_eq!(create_resp.status(), 200, "batch create must succeed");
    let batch: serde_json::Value = create_resp.json().await.expect("parse batch");
    let batch_id = batch["id"].as_str().expect("batch id").to_string();
    assert!(!batch_id.is_empty());
    assert_eq!(batch["type"], "message_batch");
    let status = batch["processing_status"].as_str().unwrap_or("");
    assert!(
        matches!(status, "in_progress" | "ended"),
        "unexpected processing_status: {status}"
    );

    // Cancel
    let cancel_resp = client
        .post(format!("{base}/v1/messages/batches/{batch_id}/cancel"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("cancel batch");
    // Anthropic returns 200 or 422 if already ended; either is acceptable.
    assert!(
        cancel_resp.status().as_u16() < 500,
        "cancel should not return 5xx"
    );
}

// ── list ──────────────────────────────────────────────────────────────────────

/// List message batches — created batch appears.
#[tokio::test]
async fn message_batches_list() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP message_batches_list: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    // Create a batch so the list is non-trivial
    let create_resp = client
        .post(format!("{base}/v1/messages/batches"))
        .header("x-bb-backend", "anthropic")
        .json(&minimal_batch_params())
        .send()
        .await
        .expect("create batch for list test");
    assert_eq!(create_resp.status(), 200);
    let created: serde_json::Value = create_resp.json().await.expect("parse");
    let batch_id = created["id"].as_str().expect("batch id").to_string();

    // List
    let list_resp = client
        .get(format!("{base}/v1/messages/batches"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("GET /v1/messages/batches");
    assert_eq!(list_resp.status(), 200);
    let list: serde_json::Value = list_resp.json().await.expect("parse list");
    assert!(list["data"].is_array(), "list response must have data array");

    let ids: Vec<&str> = list["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|b| b["id"].as_str())
        .collect();
    assert!(
        ids.contains(&batch_id.as_str()),
        "created batch should appear in list; ids={ids:?}"
    );

    // Clean up
    let _ = client
        .post(format!("{base}/v1/messages/batches/{batch_id}/cancel"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await;
}

// ── retrieve ──────────────────────────────────────────────────────────────────

/// Retrieve a batch by ID.
#[tokio::test]
async fn message_batches_retrieve() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP message_batches_retrieve: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let create_resp = client
        .post(format!("{base}/v1/messages/batches"))
        .header("x-bb-backend", "anthropic")
        .json(&minimal_batch_params())
        .send()
        .await
        .expect("create batch");
    assert_eq!(create_resp.status(), 200);
    let created: serde_json::Value = create_resp.json().await.expect("parse");
    let batch_id = created["id"].as_str().expect("id").to_string();

    let get_resp = client
        .get(format!("{base}/v1/messages/batches/{batch_id}"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("GET /v1/messages/batches/{id}");
    assert_eq!(get_resp.status(), 200);
    let got: serde_json::Value = get_resp.json().await.expect("parse");
    assert_eq!(got["id"].as_str().unwrap_or(""), batch_id);
    assert_eq!(got["type"], "message_batch");

    // Clean up
    let _ = client
        .post(format!("{base}/v1/messages/batches/{batch_id}/cancel"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await;
}

// ── results (pass-through) ────────────────────────────────────────────────────

/// Requesting results of an in-progress batch returns a non-500 response.
///
/// If the batch hasn't finished yet Anthropic returns a 422; the proxy relays
/// it as-is.  We just verify the connection doesn't crash.
#[tokio::test]
async fn message_batches_results_in_progress() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP message_batches_results_in_progress: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let create_resp = client
        .post(format!("{base}/v1/messages/batches"))
        .header("x-bb-backend", "anthropic")
        .json(&minimal_batch_params())
        .send()
        .await
        .expect("create batch");
    assert_eq!(create_resp.status(), 200);
    let created: serde_json::Value = create_resp.json().await.expect("parse");
    let batch_id = created["id"].as_str().expect("id").to_string();

    let results_resp = client
        .get(format!("{base}/v1/messages/batches/{batch_id}/results"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("GET results");

    assert!(
        results_resp.status().as_u16() < 500,
        "results endpoint should not 5xx for an in-progress batch"
    );

    // Clean up
    let _ = client
        .post(format!("{base}/v1/messages/batches/{batch_id}/cancel"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await;
}

// ── delete ────────────────────────────────────────────────────────────────────

/// Delete a cancelled batch.
#[tokio::test]
async fn message_batches_delete() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP message_batches_delete: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    // Create
    let create_resp = client
        .post(format!("{base}/v1/messages/batches"))
        .header("x-bb-backend", "anthropic")
        .json(&minimal_batch_params())
        .send()
        .await
        .expect("create batch");
    assert_eq!(create_resp.status(), 200);
    let created: serde_json::Value = create_resp.json().await.expect("parse");
    let batch_id = created["id"].as_str().expect("id").to_string();

    // Cancel (required before deletion on some batch states)
    let _ = client
        .post(format!("{base}/v1/messages/batches/{batch_id}/cancel"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await;

    // Delete — Anthropic only allows deletion of ended batches; may return 422
    // if still in-progress.  Accept anything < 500.
    let del_resp = client
        .delete(format!("{base}/v1/messages/batches/{batch_id}"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("DELETE batch");
    assert!(
        del_resp.status().as_u16() < 500,
        "delete should not 5xx"
    );
}

// ── 501 when OpenAI backend selected ─────────────────────────────────────────

/// All message-batch endpoints return 501 when the OpenAI backend is selected.
#[tokio::test]
async fn message_batches_openai_backend_returns_501() {
    let Some(config) = common::both_config() else {
        eprintln!("SKIP: keys not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    for (method, path) in [
        ("GET", "/v1/messages/batches"),
        ("POST", "/v1/messages/batches"),
        ("GET", "/v1/messages/batches/batch_placeholder"),
        ("POST", "/v1/messages/batches/batch_placeholder/cancel"),
        ("GET", "/v1/messages/batches/batch_placeholder/results"),
        ("DELETE", "/v1/messages/batches/batch_placeholder"),
    ] {
        let url = format!("{base}{path}");
        let req = match method {
            "GET" => client.get(&url),
            "POST" => client
                .post(&url)
                .header("content-type", "application/json")
                .body(serde_json::to_string(&minimal_batch_params()).unwrap()),
            "DELETE" => client.delete(&url),
            _ => unreachable!(),
        };
        let resp = req
            .header("x-bb-backend", "openai")
            .send()
            .await
            .expect(path);
        assert_eq!(
            resp.status(),
            501,
            "{method} {path} should return 501 for OpenAI backend"
        );
    }
}
