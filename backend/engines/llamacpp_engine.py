from .base import BaseEngine
from typing import Dict, Any, List
import os
import requests
import time
import json


class LlamaCppEngine(BaseEngine):
    name = "llama_cpp"
    default_port = 9008

    def build_launch_cmd(self) -> List[str]:
        c = self.config
        model = c["model_path"]
        if not model.endswith(".gguf"):
            gguf_files = []
            for root, dirs, files in os.walk(model):
                for f in files:
                    if f.endswith(".gguf"):
                        gguf_files.append(os.path.join(root, f))
            if gguf_files:
                model = gguf_files[0]

        cmd = [
            "llama-server",
            "-m", model,
            "--port", str(self.port),
            "-np", str(c.get("tp", 1)),
            "-c", str(c.get("session_len", 65536)),
            "-ngl", str(c.get("n_gpu_layers", 999)),
            "-b", str(c.get("batch_size", 512)),
        ]
        for k, v in c.get("extra_args", {}).items():
            cmd.extend([f"--{k}", str(v)])
        return cmd

    def is_healthy(self) -> bool:
        try:
            r = requests.get(f"{self.api_url}/health", timeout=2)
            return r.status_code == 200
        except Exception:
            return False

    def benchmark_streaming(
        self, input_tokens: int, output_tokens: int = 128
    ) -> Dict[str, Any] | None:
        prompt = "你好 " * (input_tokens // 2)
        prompt = prompt[: input_tokens * 2]

        payload = {
            "prompt": prompt,
            "n_predict": output_tokens,
            "temperature": 0.0,
            "stream": True,
        }

        try:
            start_time = time.time()
            response = requests.post(
                f"{self.api_url}/completion",
                json=payload,
                timeout=600,
                stream=True,
            )
            if response.status_code != 200:
                return None

            first_token_time = None
            token_count = 0
            prompt_tokens = 0

            for line in response.iter_lines(decode_unicode=True):
                if line:
                    try:
                        data = json.loads(line)
                        if data.get("stop", False):
                            break
                        content = data.get("content", "")
                        if content:
                            token_count += 1
                            if first_token_time is None:
                                first_token_time = time.time()
                        prompt_tokens = data.get("tokens_evaluated", input_tokens)
                        if data.get("timings"):
                            prompt_tokens = data["timings"].get(
                                "prompt_n", prompt_tokens
                            )
                    except json.JSONDecodeError:
                        pass

            if first_token_time is None:
                return None

            prefill_time = first_token_time - start_time
            decode_time = time.time() - first_token_time

            prefill_speed = prompt_tokens / prefill_time if prefill_time > 0 else 0
            decode_speed = token_count / decode_time if decode_time > 0 else 0

            return {
                "input_tokens": prompt_tokens,
                "output_tokens": token_count,
                "prefill_time": prefill_time,
                "decode_time": decode_time,
                "total_time": time.time() - start_time,
                "prefill_speed": prefill_speed,
                "decode_speed": decode_speed,
            }
        except Exception:
            return None

    def get_label(self) -> str:
        ngl = self.config.get("n_gpu_layers", 999)
        sess = self.config.get("session_len", 65536)
        return f"llamacpp_ngl{ngl}_sess{sess}"

