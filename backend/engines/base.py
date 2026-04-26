from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import subprocess
import time
import requests
import json


class BaseEngine(ABC):
    name: str = "base"
    default_port: int = 23333

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.process: Optional[subprocess.Popen] = None
        self.port = config.get("port", self.default_port)
        self.api_url = f"http://localhost:{self.port}"

    @abstractmethod
    def build_launch_cmd(self) -> List[str]:
        pass

    @abstractmethod
    def get_label(self) -> str:
        pass

    def launch(self) -> bool:
        cmd = self.build_launch_cmd()
        env_str = self.config.get("cuda_devices", "0,2")
        import os
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = env_str

        self.process = subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        for _ in range(120):
            if self.is_healthy():
                return True
            time.sleep(3)
        return False

    def stop(self):
        if self.process:
            self.process.terminate()
            self.process.wait(timeout=30)
            self.process = None
        subprocess.run(["pkill", "-f", f"port {self.port}"], capture_output=True)

    def is_healthy(self) -> bool:
        try:
            r = requests.get(f"{self.api_url}/v1/models", timeout=2)
            return r.status_code == 200
        except Exception:
            return False

    def benchmark_streaming(
        self, input_tokens: int, output_tokens: int = 128
    ) -> Optional[Dict[str, Any]]:
        prompt = "你好 " * (input_tokens // 2)
        prompt = prompt[: input_tokens * 2]

        payload = {
            "model": self.config.get("model_path", ""),
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": output_tokens,
            "temperature": 0.0,
            "stream": True,
        }

        try:
            start_time = time.time()
            response = requests.post(
                f"{self.api_url}/v1/chat/completions",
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
                if line and line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        if "usage" in data and data["usage"]:
                            prompt_tokens = data["usage"].get("prompt_tokens", 0)
                        choices = data.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})
                            if delta.get("content", ""):
                                token_count += 1
                                if first_token_time is None:
                                    first_token_time = time.time()
                    except json.JSONDecodeError:
                        pass

            if first_token_time is None:
                return None

            prefill_time = first_token_time - start_time
            decode_time = time.time() - first_token_time
            if prompt_tokens == 0:
                prompt_tokens = input_tokens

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
        except Exception as e:
            return None
