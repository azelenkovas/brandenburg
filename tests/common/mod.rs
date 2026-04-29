//! Shared helpers for integration tests.
//!
//! Each test file declares `mod common;` to pull this in.  The helpers here
//! start a real proxy server bound to a random port, provide pre-built
//! `reqwest::Client` instances, and expose config builders that read API keys
//! from the environment.

use std::env;

use axum::Router;
use tokio::net::TcpListener;

use brandenburg::config::{BackendConfig, Config, RoutingConfig, ServerConfig};
use brandenburg::proxy;

// ============================================================
// Config builders
// ============================================================

/// Return the value of `var` if it is set and non-empty, otherwise `None`.
pub fn api_key(var: &str) -> Option<String> {
    env::var(var).ok().filter(|v| !v.is_empty())
}

/// Config routed entirely through the Anthropic backend.
/// Returns `None` when `ANTHROPIC_API_KEY` is unset.
pub fn anthropic_config() -> Option<Config> {
    let key = api_key("ANTHROPIC_API_KEY")?;
    Some(Config {
        server: ServerConfig::default(),
        anthropic: Some(BackendConfig { api_key: key, base_url: None }),
        openai: None,
        routing: RoutingConfig { default_backend: "anthropic".to_string() },
    })
}

/// Config routed entirely through the OpenAI backend.
/// Returns `None` when `OPENAI_API_KEY` is unset.
pub fn openai_config() -> Option<Config> {
    let key = api_key("OPENAI_API_KEY")?;
    Some(Config {
        server: ServerConfig::default(),
        anthropic: None,
        openai: Some(BackendConfig { api_key: key, base_url: None }),
        routing: RoutingConfig { default_backend: "openai".to_string() },
    })
}

/// Config with both backends available, defaulting to Anthropic.
/// Returns `None` when either key is missing.
pub fn both_config() -> Option<Config> {
    let ant = api_key("ANTHROPIC_API_KEY")?;
    let oai = api_key("OPENAI_API_KEY")?;
    Some(Config {
        server: ServerConfig::default(),
        anthropic: Some(BackendConfig { api_key: ant, base_url: None }),
        openai: Some(BackendConfig { api_key: oai, base_url: None }),
        routing: RoutingConfig { default_backend: "anthropic".to_string() },
    })
}

/// Config with both backends; default backend is OpenAI.
pub fn both_config_oai_default() -> Option<Config> {
    let ant = api_key("ANTHROPIC_API_KEY")?;
    let oai = api_key("OPENAI_API_KEY")?;
    Some(Config {
        server: ServerConfig::default(),
        anthropic: Some(BackendConfig { api_key: ant, base_url: None }),
        openai: Some(BackendConfig { api_key: oai, base_url: None }),
        routing: RoutingConfig { default_backend: "openai".to_string() },
    })
}

/// Config with only Anthropic configured but a dummy key — suitable for
/// testing 501 responses without hitting a real backend.
pub fn anthropic_stub_config() -> Config {
    Config {
        server: ServerConfig::default(),
        anthropic: Some(BackendConfig {
            api_key: "stub-key".to_string(),
            base_url: None,
        }),
        openai: None,
        routing: RoutingConfig { default_backend: "anthropic".to_string() },
    }
}

// ============================================================
// Server lifecycle
// ============================================================

/// Spawn a proxy server on a random port and return its base URL.
///
/// The server task runs inside the caller's `tokio` runtime and is cancelled
/// automatically when the runtime shuts down at the end of the test.
pub async fn spawn_server(config: Config) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind random port");
    let port = listener.local_addr().expect("local addr").port();
    let router = proxy::make_router(config);
    tokio::spawn(serve(listener, router));
    format!("http://127.0.0.1:{port}")
}

async fn serve(listener: TcpListener, router: Router) {
    axum::serve(listener, router).await.ok();
}

// ============================================================
// HTTP client
// ============================================================

/// A `reqwest::Client` suitable for tests (no proxy, short timeout).
pub fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .expect("build reqwest client")
}
