//! Integration tests for `POST /v1/chat/completions`.

mod common;

use serde_json::json;

const HAIKU: &str = "claude-haiku-4-5-20251001";
const GPT_MINI: &str = "gpt-4o-mini";

// ── helpers ───────────────────────────────────────────────────────────────────

fn minimal_chat_body(model: &str) -> serde_json::Value {
    json!({
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the single word: pong"}],
        "max_completion_tokens": 5,
        "temperature": 0
    })
}

// ── Anthropic backend ────────────────────────────────────────────────────────

/// Non-streaming chat completion routed to the Anthropic backend.
#[tokio::test]
async fn chat_completions_non_streaming_anthropic() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-bb-backend", "anthropic")
        .json(&minimal_chat_body(HAIKU))
        .send()
        .await
        .expect("POST /v1/chat/completions");

    assert_eq!(resp.status(), 200, "expected 200 from Anthropic backend");
    let body: serde_json::Value = resp.json().await.expect("parse JSON");
    assert_eq!(body["object"], "chat.completion");
    assert!(body["choices"][0]["message"]["content"].is_string());
    assert!(body["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0);
}

/// Streaming chat completion routed to the Anthropic backend returns SSE.
#[tokio::test]
async fn chat_completions_streaming_anthropic() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-bb-backend", "anthropic")
        .json(&json!({
            "model": HAIKU,
            "messages": [{"role": "user", "content": "Say hi"}],
            "max_completion_tokens": 5,
            "stream": true
        }))
        .send()
        .await
        .expect("streaming request");

    assert_eq!(resp.status(), 200);
    let ct = resp.headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(ct.contains("text/event-stream"), "expected SSE content-type, got: {ct}");

    let text = resp.text().await.expect("read SSE body");
    assert!(text.contains("data:"), "SSE body should contain data: lines");
    assert!(text.contains("[DONE]"), "SSE body should end with [DONE]");
}

/// System prompt is forwarded correctly to the Anthropic backend.
#[tokio::test]
async fn chat_completions_system_prompt_anthropic() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-bb-backend", "anthropic")
        .json(&json!({
            "model": HAIKU,
            "messages": [
                {"role": "system", "content": "You only respond with the word YES."},
                {"role": "user", "content": "Are you ready?"}
            ],
            "max_completion_tokens": 10,
            "temperature": 0
        }))
        .send()
        .await
        .expect("POST /v1/chat/completions");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse JSON");
    let content = body["choices"][0]["message"]["content"].as_str().unwrap_or("");
    assert!(
        content.to_uppercase().contains("YES"),
        "expected 'YES' in response, got: {content}"
    );
}

/// Tool call round-trip through the Anthropic backend.
#[tokio::test]
async fn chat_completions_tool_call_anthropic() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-bb-backend", "anthropic")
        .json(&json!({
            "model": HAIKU,
            "messages": [
                {"role": "user", "content": "What is the weather in London?"}
            ],
            "max_completion_tokens": 50,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"}
                        },
                        "required": ["city"]
                    }
                }
            }],
            "tool_choice": "auto"
        }))
        .send()
        .await
        .expect("tool call request");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse JSON");
    // Model may choose to call the tool or answer directly; either is valid.
    let finish = body["choices"][0]["finish_reason"].as_str().unwrap_or("");
    assert!(
        finish == "tool_calls" || finish == "stop",
        "unexpected finish_reason: {finish}"
    );
}

// ── OpenAI backend ───────────────────────────────────────────────────────────

/// Non-streaming chat completion routed to the OpenAI backend.
#[tokio::test]
async fn chat_completions_non_streaming_openai() {
    let Some(config) = common::openai_config() else {
        eprintln!("SKIP: OPENAI_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-bb-backend", "openai")
        .json(&minimal_chat_body(GPT_MINI))
        .send()
        .await
        .expect("POST /v1/chat/completions");

    assert_eq!(resp.status(), 200, "expected 200 from OpenAI backend");
    let body: serde_json::Value = resp.json().await.expect("parse JSON");
    assert_eq!(body["object"], "chat.completion");
    assert!(body["choices"][0]["message"]["content"].is_string());
}

/// Streaming chat completion routed to the OpenAI backend.
#[tokio::test]
async fn chat_completions_streaming_openai() {
    let Some(config) = common::openai_config() else {
        eprintln!("SKIP: OPENAI_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-bb-backend", "openai")
        .json(&json!({
            "model": GPT_MINI,
            "messages": [{"role": "user", "content": "Say hi"}],
            "max_completion_tokens": 5,
            "stream": true
        }))
        .send()
        .await
        .expect("streaming request");

    assert_eq!(resp.status(), 200);
    let ct = resp.headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(ct.contains("text/event-stream"), "expected SSE, got: {ct}");
    let text = resp.text().await.expect("read body");
    assert!(text.contains("data:"));
}

// ── Multi-turn conversation ───────────────────────────────────────────────────

/// Multi-turn conversation works correctly with Anthropic backend.
#[tokio::test]
async fn chat_completions_multi_turn_anthropic() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-bb-backend", "anthropic")
        .json(&json!({
            "model": HAIKU,
            "messages": [
                {"role": "user", "content": "My name is Alice."},
                {"role": "assistant", "content": "Nice to meet you, Alice!"},
                {"role": "user", "content": "What is my name?"}
            ],
            "max_completion_tokens": 20,
            "temperature": 0
        }))
        .send()
        .await
        .expect("multi-turn request");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse JSON");
    let content = body["choices"][0]["message"]["content"].as_str().unwrap_or("");
    assert!(
        content.contains("Alice"),
        "expected Alice in response, got: {content}"
    );
}
