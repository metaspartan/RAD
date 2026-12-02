# RAD SDK & Library Reference

RAD can be embedded directly into Rust, Python, or C/C++/Go/Swift applications via `rad-sdk` (Rust crate + C ABI `cdylib`) and `sdk/python/rad_sdk` (zero-dependency Python SDK).

## Rust SDK (`crates/rad-sdk`)

Add `rad-sdk` to your `Cargo.toml`:

```toml
[dependencies]
rad-sdk = { path = "crates/rad-sdk" }
```

### Local In-Process GPU Inference (with Optional LoRA)

```rust
use anyhow::Result;
use rad_sdk::{ChatRequest, LocalClient};

fn main() -> Result<()> {
    let mut client = LocalClient::builder("./models/Inkling-2-Mini-UD-Q4_K_XL-v2.gguf")
        .with_lora("./adapters/inkling2_dsv41.radlora")
        .with_max_ctx(8192)
        .build()?;

    let resp = client.chat_stream(
        &ChatRequest::user("Write a Rust binary search function.").with_max_tokens(256),
        |delta| print!("{delta}"),
    )?;
    println!("\n({:.1} tok/s, TTFT {:.1} ms)", resp.decode_tok_s, resp.ttft_ms);
    Ok(())
}
```

### Remote OpenAI-Compatible Client (RAD Server, 2x DGX Spark, etc.)

```rust
use anyhow::Result;
use rad_sdk::{ChatRequest, RemoteClient};

fn main() -> Result<()> {
    let client = RemoteClient::new(
        "http://192.168.1.149:8888/v1",
        "deepseek-v4-flash-vision-exp",
        std::env::var("RAD_API_KEY").ok(),
    );
    let resp = client.chat(&ChatRequest::user("Explain TCP BBR in 3 bullets.").with_max_tokens(256))?;
    println!("{}", resp.content);
    Ok(())
}
```

### C ABI Shared Library (`librad_sdk.dylib` / `librad_sdk.so` / `rad_sdk.dll`)

Build the shared library:

```bash
cargo build --release -p rad-sdk --lib
```

Exported C symbols:
- `const char* rad_sdk_version(void);`
- `void* rad_sdk_remote_create(const char* endpoint, const char* model, const char* api_key);`
- `char* rad_sdk_remote_chat(const void* client, const char* prompt, size_t max_tokens);`
- `void rad_sdk_string_free(char* s);`
- `void rad_sdk_remote_free(void* client);`

## Python SDK (`sdk/python/rad_sdk`)

Zero external dependencies (Python 3.9+ standard library only):

```bash
pip install -e sdk/python
```

```python
from rad_sdk import RadClient, RadRunner

client = RadClient(
    base_url="http://127.0.0.1:6733/v1",
    model="inkling-2-mini",
    api_key=None,
)

# Synchronous chat
res = client.chat("Write a Python quicksort.", max_tokens=256)
print(res.content, f"({res.decode_tok_s:.1f} tok/s)")

# Token streaming
for chunk in client.stream("List 5 Linux perf tools.", max_tokens=128):
    print(chunk, end="", flush=True)

# Concurrent multi-user batching
results = client.batch_chat(
    ["Explain B-trees.", "Explain LSM-trees.", "Explain WAL.", "Explain MVCC."],
    concurrency=4,
    max_tokens=128,
)

# Distill -> Train LoRA -> Evaluate Base vs LoRA
runner = RadRunner("./target/release/rad")
runner.distill(
    teacher_endpoint="http://192.168.1.149:8888/v1",
    teacher_model="deepseek-v4-flash-vision-exp",
    out_jsonl="distill.jsonl",
    concurrency=4,
)
runner.train_lora(
    model_path="./models/Inkling-2-Mini-UD-Q4_K_XL-v2.gguf",
    dataset_jsonl="distill.jsonl",
    out_lora="inkling2_dsv41.radlora",
    rank=16,
    epochs=15,
)
print(runner.evaluate(
    model_path="./models/Inkling-2-Mini-UD-Q4_K_XL-v2.gguf",
    compare_lora="inkling2_dsv41.radlora",
    suites=("humaneval", "terminal-bench", "swe-bench", "gsm8k"),
))
```
