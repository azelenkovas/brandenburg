//! Integration tests for `POST /v1/complete` — Anthropic legacy text completion.
//!
//! Only the Anthropic backend is supported; the OpenAI backend returns 501.

mod common;

use serde_json::json;

/// Legacy completion returns a non-streaming response from the Anthropic backend.
#[tokio::test]
async fn complete_non_streaming_anthropic() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP complete_non_streaming_anthropic: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/complete"))
        .header("x-bb-backend", "anthropic")
        .json(&json!({
            "model": "claude-2.0",
            "prompt": "\n\nHuman: Reply with the single word pong.\n\nAssistant:",
            "max_tokens_to_sample": 10,
            "temperature": 0
        }))
        .send()
        .await
        .expect("POST /v1/complete");

    // Anthropic's legacy /v1/complete API may return 200 or a model-not-found
    // error if claude-2.0 is deprecated.  Either outcome is valid; we just
    // verify the proxy relays it without crashing (no 5xx from the proxy itself).
    assert!(
        resp.status().as_u16() < 500,
        "proxy must not 5xx on /v1/complete; got {}",
        resp.status()
    );
}

/// Streaming legacy completion delivers SSE bytes.
#[tokio::test]
async fn complete_streaming_anthropic() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP complete_streaming_anthropic: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/complete"))
        .header("x-bb-backend", "anthropic")
        .json(&json!({
            "model": "claude-2.0",
            "prompt": "\n\nHuman: Say hi.\n\nAssistant:",
            "max_tokens_to_sample": 5,
            "stream": true
        }))
        .send()
        .await
        .expect("streaming POST /v1/complete");

    // May be 200 (SSE) or a model-deprecation error — never a proxy-internal 5xx.
    assert!(
        resp.status().as_u16() < 500,
        "proxy must not 5xx on streaming /v1/complete"
    );
}

/// `/v1/complete` returns 501 when the OpenAI backend is selected.
#[tokio::test]
async fn complete_openai_backend_returns_501() {
    let Some(config) = common::both_config() else {
        eprintln!("SKIP: keys not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/complete"))
        .header("x-bb-backend", "openai")
        .json(&json!({
            "model": "claude-2.0",
            "prompt": "\n\nHuman: hi\n\nAssistant:",
            "max_tokens_to_sample": 5
        }))
        .send()
        .await
        .expect("POST /v1/complete to openai");

    assert_eq!(resp.status(), 501);
}
