//! Configuration structures loaded from a TOML file.
//!
//! API keys may be written as `"${ENV_VAR_NAME}"` and will be resolved from
//! the environment at runtime via [`resolve_env`].

use serde::Deserialize;

// ============================================================
// Top-level
// ============================================================

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub server: ServerConfig,
    pub anthropic: Option<BackendConfig>,
    pub openai: Option<BackendConfig>,
    #[serde(default)]
    pub routing: RoutingConfig,
}

// ============================================================
// Server
// ============================================================

#[derive(Debug, Clone, Deserialize)]
pub struct ServerConfig {
    /// Bind address (default: `"127.0.0.1"`).
    #[serde(default = "default_host")]
    pub host: String,
    /// Bind port (default: `8080`).
    #[serde(default = "default_port")]
    pub port: u16,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
        }
    }
}

fn default_host() -> String {
    "127.0.0.1".to_string()
}
fn default_port() -> u16 {
    8080
}

// ============================================================
// Backend
// ============================================================

#[derive(Debug, Clone, Deserialize)]
pub struct BackendConfig {
    /// API key literal or `"${ENV_VAR}"` reference.
    pub api_key: String,
    /// Override the default base URL for this backend.
    pub base_url: Option<String>,
}

// ============================================================
// Routing
// ============================================================

#[derive(Debug, Clone, Deserialize, Default)]
pub struct RoutingConfig {
    /// Which backend to proxy to: `"anthropic"` (default) or `"openai"`.
    #[serde(default = "default_backend")]
    pub default_backend: String,
}

fn default_backend() -> String {
    "anthropic".to_string()
}

// ============================================================
// Helpers
// ============================================================

/// Resolves `"${VAR_NAME}"` references to their environment-variable values.
/// Returns the original string unchanged if it is not an env-var reference or
/// if the variable is not set.
pub fn resolve_env(value: &str) -> String {
    if let Some(var) = value.strip_prefix("${").and_then(|s| s.strip_suffix('}')) {
        std::env::var(var).unwrap_or_else(|_| value.to_string())
    } else {
        value.to_string()
    }
}
