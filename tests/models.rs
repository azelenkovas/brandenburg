//! Integration tests for `GET /v1/models`.

mod common;

/// List models via the Anthropic backend — response is translated to OpenAI format.
#[tokio::test]
async fn list_models_anthropic_backend() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP list_models_anthropic_backend: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .get(format!("{base}/v1/models"))
        .header("x-bb-backend", "anthropic")
        .send()
        .await
        .expect("GET /v1/models");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse JSON");
    assert_eq!(body["object"], "list");
    let data = body["data"].as_array().expect("data should be an array");
    assert!(!data.is_empty(), "expected at least one model");
    assert!(data[0]["id"].is_string(), "each model should have an id");
}

/// List models via the OpenAI backend — response comes back in OpenAI format.
#[tokio::test]
async fn list_models_openai_backend() {
    let Some(config) = common::openai_config() else {
        eprintln!("SKIP list_models_openai_backend: OPENAI_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .get(format!("{base}/v1/models"))
        .header("x-bb-backend", "openai")
        .send()
        .await
        .expect("GET /v1/models");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse JSON");
    assert_eq!(body["object"], "list");
    let data = body["data"].as_array().expect("data should be an array");
    assert!(!data.is_empty());
    let ids: Vec<&str> = data.iter().filter_map(|m| m["id"].as_str()).collect();
    assert!(
        ids.iter().any(|id| id.contains("gpt")),
        "OpenAI model list should contain at least one gpt-* model; got {ids:?}"
    );
}

/// Default backend selection follows `routing.default_backend` from config.
#[tokio::test]
async fn list_models_default_backend_is_config_default() {
    let Some(config) = common::anthropic_config() else {
        eprintln!("SKIP list_models_default_backend: ANTHROPIC_API_KEY not set");
        return;
    };
    let base = common::spawn_server(config).await;
    let client = common::client();

    // No x-bb-backend header — should use the config default (anthropic)
    let resp = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .expect("GET /v1/models");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("parse JSON");
    assert_eq!(body["object"], "list");
}

/// Unknown x-bb-backend header value returns 400 with a descriptive error.
#[tokio::test]
async fn list_models_unknown_backend_returns_400() {
    let config = common::anthropic_stub_config();
    let base = common::spawn_server(config).await;
    let client = common::client();

    let resp = client
        .get(format!("{base}/v1/models"))
        .header("x-bb-backend", "invalid-backend")
        .send()
        .await
        .expect("send");

    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = resp.json().await.expect("parse JSON");
    assert!(body["error"]["message"].as_str().unwrap_or("").contains("invalid-backend"));
}
