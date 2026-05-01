use config::{Config, File};
use serde::Deserialize;

pub fn load_config<T>(file_path: &str) -> Result<T, Box<dyn std::error::Error>>
where
    T: for<'a> Deserialize<'a>,
{
    let settings = Config::builder()
        .add_source(File::with_name(file_path))
        .build()?;

    let config: T = settings.try_deserialize()?;

    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use derive_builder::Builder;
    use serde::Deserialize;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[derive(Deserialize, Debug, PartialEq, Builder)]
    struct MainConfig {
        servers: Vec<Server>,
    }

    #[derive(Deserialize, Debug, PartialEq, Clone, Builder)]
    struct Server {
        host: String,

        #[serde(default)]
        port: u16,

        timeout: u64,

        api_key: Option<String>,
    }

    #[test]
    fn test_load_config() {
        let config_data = r#"
[[servers]]
host = "prod.example.com"
port = 443
timeout = 60
api_key = "ABC"

[[servers]]
host = "staging.example.com"
timeout = 30
"#;

        let test_config = MainConfigBuilder::create_empty()
            .servers(vec![
                ServerBuilder::create_empty()
                    .host("prod.example.com".to_string())
                    .port(443)
                    .timeout(60)
                    .api_key(Some("ABC".to_string()))
                    .build()
                    .unwrap(),
                ServerBuilder::create_empty()
                    .host("staging.example.com".to_string())
                    .timeout(30)
                    .port(0)
                    .api_key(None)
                    .build()
                    .unwrap(),
            ])
            .build()
            .unwrap();

        let mut temp_file = NamedTempFile::with_suffix(".toml").unwrap();
        write!(temp_file, "{}", config_data).unwrap();
        temp_file.flush().unwrap();

        let path = temp_file.path().to_str().unwrap();
        let loaded_config: MainConfig = load_config(path).unwrap();

        assert_eq!(loaded_config, test_config);
    }
}
