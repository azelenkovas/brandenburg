mod client;
mod config;
mod translators;
use config::app_config::{MainConfiguration, Validated};

use clap::Parser;
use config::loader::load_config;

#[derive(Parser, Debug)]
#[command(name = "brandenburg")]
#[command(version = "0.1")]
#[command(about = "Brandenburg AI gateway", long_about = None)]
#[command(version, about, long_about = None)]
struct Args {
    /// Configuration file path
    #[arg(short, long)]
    config_file: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    println!("Config file: {}", args.config_file);

    let config: MainConfiguration = load_config(&args.config_file)?;

    if let Some(errors) = config.is_valid() {
        for error in errors {
            eprintln!("{}", error)
        }
    }

    Ok(())
}
