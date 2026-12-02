use anyhow::Result;
use rad_sdk::{ChatRequest, RemoteClient};

fn main() -> Result<()> {
    let endpoint = std::env::var("RAD_ENDPOINT").unwrap_or_else(|_| "http://127.0.0.1:8080/v1".into());
    let model = std::env::var("RAD_MODEL").unwrap_or_else(|_| "inkling-2-mini".into());
    let api_key = std::env::var("RAD_API_KEY").ok();
    let client = RemoteClient::new(endpoint, model, api_key);
    let resp = client.chat(&ChatRequest::user("Write a 1-line Rust hello world.").with_max_tokens(64))?;
    println!("{} ({:.1} tok/s, ttft {:.1}ms)", resp.content, resp.decode_tok_s, resp.ttft_ms);
    Ok(())
}
