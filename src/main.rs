mod config;
mod file_store;
mod models;
mod proxy;
mod translators;

use std::net::SocketAddr;
use std::path::PathBuf;

use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder as AutoBuilder;
use hyper_util::service::TowerToHyperService;
use tokio::net::TcpListener;
use tracing::info;

/// Brandenburg AI Gateway — translating OpenAI-compatible requests to Anthropic
/// or OpenAI backends.
#[derive(argh::FromArgs)]
struct Args {
    /// path to the TOML configuration file (default: config.toml)
    #[argh(option, short = 'c', default = "PathBuf::from(\"config.toml\")")]
    config: PathBuf,

    /// override the bind host from the config file
    #[argh(option)]
    host: Option<String>,

    /// override the bind port from the config file
    #[argh(option, short = 'p')]
    port: Option<u16>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Initialise structured logging from RUST_LOG (default: info).
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args: Args = argh::from_env();

    // Load configuration.
    let raw = std::fs::read_to_string(&args.config)
        .map_err(|e| anyhow::anyhow!("cannot read config file {:?}: {e}", args.config))?;
    let mut cfg: config::Config = toml::from_str(&raw)
        .map_err(|e| anyhow::anyhow!("invalid config file {:?}: {e}", args.config))?;

    // CLI flags override config-file values.
    if let Some(h) = args.host {
        cfg.server.host = h;
    }
    if let Some(p) = args.port {
        cfg.server.port = p;
    }

    let addr: SocketAddr = format!("{}:{}", cfg.server.host, cfg.server.port)
        .parse()
        .map_err(|e| anyhow::anyhow!("invalid bind address: {e}"))?;

    let router = proxy::make_router(cfg);
    let listener = TcpListener::bind(addr).await?;
    info!("Brandenburg listening on http://{addr}");

    // Use hyper-util `auto::Builder` so the same TCP listener accepts both
    // HTTP/1.1 and HTTP/2 cleartext (h2c) connections.
    loop {
        let (tcp_stream, remote_addr) = listener.accept().await?;
        tracing::debug!("accepted connection from {remote_addr}");
        let io = TokioIo::new(tcp_stream);

        // Each call to `router.call()` requires a fresh `Service` handle;
        // `Router` is `Clone`, so we clone once per connection.
        let tower_service = router.clone();
        tokio::spawn(async move {
            let hyper_service = TowerToHyperService::new(tower_service);
            if let Err(e) = AutoBuilder::new(TokioExecutor::new())
                .serve_connection_with_upgrades(io, hyper_service)
                .await
            {
                tracing::debug!("connection error from {remote_addr}: {e}");
            }
        });
    }
}
