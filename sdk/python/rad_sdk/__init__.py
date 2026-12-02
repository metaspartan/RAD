import concurrent.futures
import json
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence


@dataclass
class ChatResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    total_ms: float
    decode_tok_s: float


class RadClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "inkling-2-mini",
        api_key: Optional[str] = None,
        timeout: float = 180.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def chat(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        enable_thinking: bool = False,
    ) -> ChatResult:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, headers=self._headers()
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        content = data["choices"][0]["message"].get("content", "") or ""
        usage = data.get("usage", {})
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", max(1, len(content) // 4)))
        return ChatResult(
            content=content,
            prompt_tokens=pt,
            completion_tokens=ct,
            ttft_ms=dt * 1000.0,
            total_ms=dt * 1000.0,
            decode_tok_s=ct / max(dt, 1e-6),
        )

    def stream(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        enable_thinking: bool = False,
    ) -> Iterator[str]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, headers=self._headers()
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                delta = chunk["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield delta

    def batch_chat(
        self,
        prompts: Sequence[str],
        max_tokens: int = 256,
        temperature: float = 0.0,
        concurrency: int = 8,
        enable_thinking: bool = False,
    ) -> List[ChatResult]:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(concurrency, max(1, len(prompts)))
        ) as ex:
            futs = [
                ex.submit(
                    self.chat,
                    p,
                    None,
                    max_tokens,
                    temperature,
                    enable_thinking,
                )
                for p in prompts
            ]
            return [f.result() for f in futs]


class RadRunner:
    def __init__(self, rad_bin: str = "rad"):
        self.rad_bin = rad_bin

    def distill(
        self,
        teacher_endpoint: str,
        teacher_model: str,
        out_jsonl: str,
        api_key: Optional[str] = None,
        prompts_file: Optional[str] = None,
        concurrency: int = 4,
        max_tokens: int = 512,
    ) -> str:
        cmd = [
            self.rad_bin,
            "distill",
            "--endpoint",
            teacher_endpoint,
            "--teacher-model",
            teacher_model,
            "--out",
            out_jsonl,
            "--concurrency",
            str(concurrency),
            "--max-tokens",
            str(max_tokens),
        ]
        if api_key:
            cmd += ["--api-key", api_key]
        if prompts_file:
            cmd += ["--prompts", prompts_file]
        return subprocess.check_output(cmd, text=True)

    def train_lora(
        self,
        model_path: str,
        dataset_jsonl: str,
        out_lora: str,
        rank: int = 16,
        alpha: float = 32.0,
        epochs: int = 12,
        lr: float = 2.5e-3,
        tokenizer: Optional[str] = None,
    ) -> str:
        cmd = [
            self.rad_bin,
            "train",
            "--model",
            model_path,
            "--dataset",
            dataset_jsonl,
            "--out",
            out_lora,
            "--rank",
            str(rank),
            "--alpha",
            str(alpha),
            "--epochs",
            str(epochs),
            "--lr",
            str(lr),
        ]
        if tokenizer:
            cmd += ["--tokenizer", tokenizer]
        return subprocess.check_output(cmd, text=True)

    def evaluate(
        self,
        suites: Sequence[str] = ("humaneval", "terminal-bench", "swe-bench", "gsm8k"),
        model_path: Optional[str] = None,
        lora_path: Optional[str] = None,
        compare_lora: Optional[str] = None,
        endpoint: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        out_json: Optional[str] = None,
    ) -> str:
        cmd = [self.rad_bin, "eval", "--suite", ",".join(suites)]
        if model_path:
            cmd += ["--model", model_path]
        if lora_path:
            cmd += ["--lora", lora_path]
        if compare_lora:
            cmd += ["--compare-lora", compare_lora]
        if endpoint:
            cmd += ["--endpoint", endpoint]
        if model_name:
            cmd += ["--model-name", model_name]
        if api_key:
            cmd += ["--api-key", api_key]
        if out_json:
            cmd += ["--out", out_json]
        return subprocess.check_output(cmd, text=True)


__all__ = ["ChatResult", "RadClient", "RadRunner"]
