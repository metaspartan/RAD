# API Reference & Configuration

All endpoints are served on `--port` (default `6733`). When `--api-key` or `RAD_API_KEY` is set, pass either `Authorization: Bearer <key>` or `x-api-key: <key>`. Health probes are always unauthenticated; `/metrics` is unauthenticated unless `--metrics-auth` is passed. Request body limit is `64 MB`.

## LLM Endpoints

| Method | Endpoint | Protocol | Features |
| --- | --- | --- | --- |
| `POST` | `/v1/chat/completions` | OpenAI Chat (sync & SSE) | Continuous batching, vision (`image_url`), tools (`tools`, `tool_choice`), JSON schema grammar, `stream_options.include_usage`, `chat_template_kwargs.enable_thinking`, `cached_tokens`, SSE cancel |
| `POST` | `/v1/completions` | OpenAI Legacy (sync & SSE) | Single or batched `prompt`, SSE streaming with `include_usage`, sampling params |
| `POST` | `/v1/responses` | OpenAI Responses (sync & SSE) | Structured `input` / `instructions`, `function_call`, `reasoning`, `cached_tokens` |
| `GET` | `/v1/responses` | OpenAI Responses (WebSocket) | Persistent WebSocket streaming (`?api_key=` or auth header) |
| `POST` | `/v1/messages` | Anthropic Messages (sync & SSE) | System prompts, `thinking`, `tools` / `tool_use` / `tool_result`, `stop_sequences`, `cache_read_input_tokens` |
| `POST` | `/v1/messages/count_tokens` | Anthropic Token Counting | Exact tokenizer input token count |

## Image Generation & Editing Endpoints (FLUX.3 Klein, FLUX.2, Z-Image-Turbo, Qwen-Image-2.1)

| Method | Endpoint | Style | Description |
| --- | --- | --- | --- |
| `POST` | `/v1/images/generations` | OpenAI | Supports `prompt`, `size` (`512x512`, `1024x1024`, `2048x2048`, `3840x2160`, `2k`, `4k`), `steps`, `seed`, `guidance_scale`, `response_format` (`b64_json` / `url`) |
| `POST` | `/v1/images/edits` | OpenAI | Single/multi-image editing (`image` or `images` as base64, `data:image/...`, or local path) |
| `POST` | `/fal-ai/flux-3-klein`, `/fal-ai/flux-2-dev`, `/fal-ai/flux-2-klein`, `/fal-ai/z-image-turbo`, `/fal-ai/qwen-image-2.1`, `/fal-ai/qwen-image-2.1-turbo` | fal.ai | Synchronous JSON response with `images`, `timings`, `seed`, `image_size`, and `image_urls` editing |
| `POST` | `/prompt` | ComfyUI | Submit workflow prompt; returns `prompt_id` |
| `GET` | `/history/{prompt_id}` | ComfyUI | Poll generation status & output filename |
| `GET` | `/view` | ComfyUI | Download generated PNG (`?filename=...`) |

## Audio Generation Endpoints (TTS, Music & SFX)

| Method | Endpoint | Style | Description |
| --- | --- | --- | --- |
| `POST` | `/v1/audio/speech` | OpenAI | Text-to-speech (`model`, `input`, `voice`, `language`, `instructions`, `speed`, `temperature`, `top_k`, `seed`, `reference_audio`, `response_format`: `wav` / `pcm` / `b64_json`); returns `audio/wav` or `audio/pcm` with `X-Rad-Audio-*` headers |
| `POST` | `/v1/audio/generations`, `/v1/audio/music` | OpenAI / RAD | Music, SFX, or speech generation (`prompt`/`input`, `lyrics`, `duration_seconds`, `steps`, `guidance_scale`, `bpm`, `voice`, `midi_pitches`, `seed`, `response_format`); returns JSON (`audio.url`, `data[0].b64_json`, timing/RTF) or raw `audio/wav` |
| `GET` | `/v1/audio/voices` | RAD | Lists loaded audio architecture, sample rate, channels, frame rate, speakers/voices, languages, and styles |
| `POST` | `/fal-ai/voxcpm2`, `/fal-ai/qwen3-tts`, `/fal-ai/fish-drama-3`, `/fal-ai/libra-tts`, `/fal-ai/kokoro-82m`, `/fal-ai/omnivoice`, `/fal-ai/chatterbox`, `/fal-ai/vibevoice`, `/fal-ai/yue2-3b`, `/fal-ai/minimax-music3`, `/fal-ai/stable-audio-3`, `/fal-ai/magenta-realtime-2`, `/fal-ai/ace-step-1.5`, `/fal-ai/heartmula`, `/fal-ai/diffrhythm2` | fal.ai | Synchronous JSON response with `audio.url` (`data:audio/wav;base64,...`), `sample_rate`, `duration_seconds`, `elapsed_ms`, and `rtf` |

## Tokenization, Models & Introspection

| Method | Endpoint | Compatibility | Description |
| --- | --- | --- | --- |
| `POST` | `/tokenize`, `/v1/tokenize` | vLLM / SGLang / `llama.cpp` | Tokenize text into IDs and count |
| `POST` | `/detokenize`, `/v1/detokenize` | vLLM / SGLang / `llama.cpp` | Detokenize token ID array into text |
| `GET` | `/v1/models`, `/models`, `/v1/models/:id` | OpenAI / `llama.cpp` | List or retrieve served models |
| `GET` | `/props`, `/slots` | `llama.cpp` | Server properties, live continuous-batching slots & Paged KV blocks |
| `GET` | `/version` | vLLM / SGLang | Engine version, spec mode, and GPU architecture |
| `GET` | `/metrics` | Prometheus | Request counts, TTFT/decode histograms, prefix-cache hits, spec stats |
| `GET` | `/health`, `/ping`, `/ready`, `/live` | Kubernetes / vLLM | Liveness and readiness probes (`200 OK`) |

## Configuration

| Environment Variable | Default | Description |
| --- | --- | --- |
| `RAD_MODEL` | *(none)* | Target LLM GGUF or Safetensors directory |
| `RAD_IMAGE_MODEL` | *(none)* | FLUX.3 Klein, FLUX.2 (`dev` / `klein`), Z-Image-Turbo, Qwen-Image-2.1, Krea-2-Turbo, MiniMax-H3-Image, MOSS-Image-SFT, or SenseNova-U1.6 model path/alias |
| `RAD_VIDEO_MODEL` | *(none)* | MiniMax H3 Turbo, Wan2.2-TI2V-5B, or LTX-2.5 model path/alias |
| `RAD_AUDIO_MODEL` | *(none)* | Audio TTS / Music / SFX model path or alias (`voxcpm2`, `qwen3-tts`, `fish-drama-3`, `libra-tts`, `yue2-3b`, `minimax-music3`, `stable-audio-3-medium`, `magenta-realtime-2`, `ace-step-1.5`, etc.) |
| `RAD_TOKENIZER` | *(auto-detected)* | HuggingFace `tokenizer.json` path |
| `RAD_DFLASH2` | *(auto-detected)* | DFlash 2 safetensors dir/file |
| `RAD_DSPARK` | *(auto-detected)* | DSpark drafter GGUF path |
| `RAD_MMPROJ` | *(auto-detected)* | Vision `mmproj-F16.gguf` path (Inkling-2-Mini & Qwen4-VL / Qwen3-VL `qwen3vl_merger`; auto-detected in model or parent dir; fails loudly if explicitly passed for an incompatible model) |
| `RAD_VISION_MAX_PIXELS` | `1048576` | Max dynamic pixel budget for Qwen4-VL / Qwen3-VL `smart_resize` (default `1024` merged visual tokens) |
| `RAD_SPEC` | `1` | Enable (`1`) or disable (`0`) speculative decoding |
| `RAD_VISION` | `1` | Enable (`1`) or disable (`0`) GPU vision encoder |
| `RAD_CTX` | `8192` | Per-sequence KV context length (tested up to `262144`) |
| `RAD_MAX_SEQS` | `32` | Maximum concurrent sequences in KV pool |
| `RAD_PORT` | `6733` | HTTP/WebSocket bind port |
| `RAD_GPUS` | `0` | Comma-separated GPU IDs (`0,1`) or `auto` |
| `RAD_API_KEY` | *(empty)* | Optional comma-separated Bearer / `x-api-key` tokens |
| `RAD_FLUX_FP16` | *(unset)* | Set to `1` on Apple Silicon to force FP16 NAX instead of W8A8 INT8 NAX |
| `RAD_FLUX_SAGE2` | `1` | Enable (`1`) or disable (`0`) SageAttention2 (`INT8 QK^T` + `INT8 PV`) on Metal 4 NAX |
| `RAD_PREFILL_I8` | `0` | Set to `1` on Metal 4 NAX to cache `Q4 -> INT8` weights for `116 TOPS` LLM prefill (`B >= 256`) |
| `RAD_ARCH` | `auto` | Target AMD GPU architecture(s) for `kernels/rocm/build.sh` (`auto`, `all`, or comma-separated `gfx906`..`gfx1201`) |
| `RAD_CUDA_ARCH` | `auto` | Target NVIDIA SM architecture(s) for `kernels/cuda/build_rad_ops.sh` (`auto`, `all`, or comma-separated `80`..`121`) |
| `RAD_METAL_VERSION` | `auto` | Override Metal shader language version on Apple Silicon (`4.0` or `4.1`) |
| `RAD_TREE_B` | `16` | DFlash 2 speculation tree size on Apple Silicon (`0` for linear, `2`-`32` for tree) |
