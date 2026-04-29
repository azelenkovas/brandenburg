//! Integration tests for `POST /v1/messages` — Anthropic-native endpoint.
//!
//! Routing:
//!  - `x-bb-backend: anthropic` → forwarded natively to Anthropic
//!  - `x-bb-backend: openai`    → translated to OpenAI chat completions
//!  - No header + `claude-*` model → Anthropic (model-name inference)
//!  - No header + `gpt-*` model   → OpenAI (model-name inference)

mod common;

use serde_json::json;

const HAIKU: &str = "claude-haiku-4-5-20251001";
const GPT_MINI: &str = "gpt-4o-mini";

// ── helpers ───────────────────────────────────────────────────────────────────

fn user_msg(text: &str) -> serde_json::Value {
    json!({ "role": "user", "content": text })
}

fn assert_ant_message(body: &serde_json::Value) {
    assert_eq!(body["type"], "message", "Anthropic response must have type=message");
    assert_eq!(body["role"], "assistant");
    let content = body["content"].as_array().expect("content must be an array");
    assert!(!content.is_empty(), "content must not be empty");
}

// ── Anthropic backend ────────────────────────────────────────────────────────

/// Non-streaming message to the Anthropic backend.
#[tokio::test]
async fn messages_non_streaming_anthropic() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/messages"))
        .header("x-bb-backend", "anthropic")
        .json(&json!({
            "model": HAIKU,
            "messages": [user_msg("Reply with the single word: pong")],
            "max_tokens": 10
        }))
        .send()
        .await
        .expect("POST /v1/messages");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse body");
    assert_ant_message(&body);
    let text = body["content"][0]["text"].as_str().unwrap_or("");
    assert!(!text.is_empty(), "response text must not be empty");
}

/// Streaming message to the Anthropic backend returns native Anthropic SSE.
#[tokio::test]
async fn messages_streaming_anthropic() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/messages"))
        .header("x-bb-backend", "anthropic")
        .json(&json!({
            "model": HAIKU,
            "messages": [user_msg("Say hello")],
            "max_tokens": 10,
            "stream": true
        }))
        .send()
        .await
        .expect("streaming POST /v1/messages");

    assert_eq!(resp.status(), 200);
    let ct = resp.headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(ct.contains("text/event-stream"), "expected SSE, got: {ct}");

    let text = resp.text().await.expect("read SSE body");
    assert!(text.contains("message_start"), "SSE should contain message_start event");
    assert!(text.contains("content_block_delta"), "SSE should contain content_block_delta");
    assert!(text.contains("message_stop"), "SSE should contain message_stop");
}

/// System prompt forwarded correctly via the Anthropic backend.
#[tokio::test]
async fn messages_system_prompt_anthropic() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/messages"))
        .header("x-bb-backend", "anthropic")
        .json(&json!({
            "model": HAIKU,
            "system": "You only ever respond with the single word YES.",
            "messages": [user_msg("Are you ready?")],
            "max_tokens": 10,
            "temperature": 0
        }))
        .send()
        .await
        .expect("POST /v1/messages");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse body");
    let text = body["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        text.to_uppercase().contains("YES"),
        "expected YES in response, got: {text}"
    );
}

/// Token counting via `POST /v1/messages/count_tokens`.
#[tokio::test]
async fn messages_count_tokens_anthropic() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/messages/count_tokens"))
        .header("x-bb-backend", "anthropic")
        .json(&json!({
            "model": HAIKU,
            "messages": [user_msg("Hello, how are you?")]
        }))
        .send()
        .await
        .expect("POST /v1/messages/count_tokens");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse body");
    let input_tokens = body["input_tokens"].as_u64().expect("input_tokens should be u64");
    assert!(input_tokens > 0, "expected positive token count, got {input_tokens}");
}

/// Tool call through the Anthropic-native endpoint.
#[tokio::test]
async fn messages_tool_call_anthropic() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/messages"))
        .header("x-bb-backend", "anthropic")
        .json(&json!({
            "model": HAIKU,
            "messages": [user_msg("What is the weather in Paris?")],
            "max_tokens": 50,
            "tools": [{
                "name": "get_weather",
                "description": "Get weather for a city",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"}
                    },
                    "required": ["city"]
                }
            }]
        }))
        .send()
        .await
        .expect("tool call request");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse body");
    let stop = body["stop_reason"].as_str().unwrap_or("");
    assert!(
        stop == "tool_use" || stop == "end_turn",
        "unexpected stop_reason: {stop}"
    );
}

// ── OpenAI backend (translation: Anthropic → OpenAI → Anthropic) ─────────────

/// Non-streaming message translated to OpenAI and back.
#[tokio::test]
async fn messages_non_streaming_openai_backend() {
    let Some(config) = common::both_config() else {
        eprintln!("SKIP: ANTHROPIC_API_KEY or OPENAI_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/messages"))
        .header("x-bb-backend", "openai")
        .json(&json!({
            "model": GPT_MINI,
            "messages": [user_msg("Reply with the single word: pong")],
            "max_tokens": 10
        }))
        .send()
        .await
        .expect("POST /v1/messages to OpenAI backend");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse body");
    assert_ant_message(&body);
    assert!(body["stop_reason"].is_string());
    assert!(body["usage"]["input_tokens"].as_u64().unwrap_or(0) > 0);
}

/// Streaming message translated from OpenAI SSE to Anthropic SSE format.
#[tokio::test]
async fn messages_streaming_openai_backend() {
    let Some(config) = common::both_config() else {
        eprintln!("SKIP: ANTHROPIC_API_KEY or OPENAI_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/messages"))
        .header("x-bb-backend", "openai")
        .json(&json!({
            "model": GPT_MINI,
            "messages": [user_msg("Say hi")],
            "max_tokens": 10,
            "stream": true
        }))
        .send()
        .await
        .expect("streaming POST /v1/messages to openai");

    assert_eq!(resp.status(), 200);
    let ct = resp.headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(ct.contains("text/event-stream"), "expected SSE, got: {ct}");

    let text = resp.text().await.expect("read SSE body");
    // The translator emits Anthropic-format events
    assert!(text.contains("message_start"), "missing message_start; body:\n{text}");
    assert!(text.contains("message_stop"), "missing message_stop; body:\n{text}");
}

// ── Model-name based routing ──────────────────────────────────────────────────

/// A `claude-*` model name without x-bb-backend routes to the Anthropic backend.
#[tokio::test]
async fn messages_claude_model_routes_to_anthropic() {
    let Some(config) = common::both_config() else {
        eprintln!("SKIP: keys not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/messages"))
        // No x-bb-backend header — model name should drive routing
        .json(&json!({
            "model": HAIKU,
            "messages": [user_msg("Say yes")],
            "max_tokens": 5
        }))
        .send()
        .await
        .expect("POST /v1/messages no header");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse body");
    // Anthropic response has `type: "message"` and native content blocks
    assert_ant_message(&body);
    // Model echoed back should be a claude model
    assert!(
        body["model"].as_str().map(|m| m.contains("claude")).unwrap_or(false),
        "model field should be a claude model; body={body}"
    );
}

/// A `gpt-*` model name without x-bb-backend routes to the OpenAI backend.
#[tokio::test]
async fn messages_gpt_model_routes_to_openai() {
    let Some(config) = common::both_config() else {
        eprintln!("SKIP: keys not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/messages"))
        // No x-bb-backend header — gpt-* should route to openai
        .json(&json!({
            "model": GPT_MINI,
            "messages": [user_msg("Say yes")],
            "max_tokens": 5
        }))
        .send()
        .await
        .expect("POST /v1/messages gpt model");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse body");
    assert_ant_message(&body);
    // The model echoed back is the OpenAI model name
    assert!(
        body["model"].as_str().map(|m| m.contains("gpt")).unwrap_or(false),
        "model field should be a gpt model; body={body}"
    );
}

// ── Multi-turn conversation ───────────────────────────────────────────────────

/// Multi-turn conversation through the Anthropic-native endpoint.
#[tokio::test]
async fn messages_multi_turn_anthropic() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/messages"))
        .header("x-bb-backend", "anthropic")
        .json(&json!({
            "model": HAIKU,
            "messages": [
                {"role": "user", "content": "My name is Bob."},
                {"role": "assistant", "content": "Hi Bob!"},
                {"role": "user", "content": "What is my name?"}
            ],
            "max_tokens": 20,
            "temperature": 0
        }))
        .send()
        .await
        .expect("multi-turn request");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse body");
    let text = body["content"][0]["text"].as_str().unwrap_or("");
    assert!(text.contains("Bob"), "expected Bob in response, got: {text}");
}
