use serde::Deserialize;
use url::Url;

#[derive(Debug)]
pub struct ConfigError {
    pub message: String,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ConfigError {}

pub trait Validated {
    fn is_valid(&self) -> Option<Vec<ConfigError>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    OpenAI,
    Anthropic,
    Mistral,
    Gemini,
    Bedrock,
}

#[derive(Debug, Deserialize)]
pub struct MainConfiguration {
    pub endpoints: Vec<Endpoint>,
}

#[derive(Debug, Deserialize)]
pub struct Endpoint {
    pub name: String,
    pub endpoint_url: String,
    pub endpoint_type: Provider,
}

impl Validated for MainConfiguration {
    fn is_valid(&self) -> Option<Vec<ConfigError>> {
        let mut errors = vec![];
        for endpoint in &self.endpoints {
            if let Some(endpoint_errors) = endpoint.is_valid() {
                errors.extend(endpoint_errors);
            }
        }
        if errors.is_empty() {
            None
        } else {
            Some(errors)
        }
    }
}

impl Validated for Endpoint {
    fn is_valid(&self) -> Option<Vec<ConfigError>> {
        let mut errors = vec![];

        // Check if endpoint is valid URL
        if let Err(e) = Url::parse(&self.endpoint_url) {
            errors.push(ConfigError {
                message: format!("Invalid URL '{}': {}", self.endpoint_url, e),
            });
        }

        if errors.is_empty() {
            None
        } else {
            Some(errors)
        }
    }
}
