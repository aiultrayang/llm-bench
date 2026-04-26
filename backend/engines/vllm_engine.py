from .base import BaseEngine
from typing import Dict, Any, List


class VLLMEngine(BaseEngine):
    name = "vllm"
    default_port = 8000

    def build_launch_cmd(self) -> List[str]:
        c = self.config
        cmd = [
            "python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", c["model_path"],
            "--tensor-parallel-size", str(c.get("tp", 2)),
            "--port", str(self.port),
            "--max-model-len", str(c.get("session_len", 65536)),
            "--dtype", c.get("dtype", "float16"),
        ]
        gpu_mem = c.get("gpu_memory_utilization", 0.9)
        cmd.extend(["--gpu-memory-utilization", str(gpu_mem)])

        if c.get("kv_cache_dtype") == "fp8":
            cmd.extend(["--kv-cache-dtype", "fp8"])
        if c.get("enable_prefix_caching", False):
            cmd.append("--enable-prefix-caching")
        if c.get("max_num_seqs"):
            cmd.extend(["--max-num-seqs", str(c["max_num_seqs"])])

        for k, v in c.get("extra_args", {}).items():
            cmd.extend([f"--{k}", str(v)])
        return cmd

    def get_label(self) -> str:
        gpu_util = self.config.get("gpu_memory_utilization", 0.9)
        sess = self.config.get("session_len", 65536)
        kv = self.config.get("kv_cache_dtype", "auto")
        return f"vllm_gpu{gpu_util}_sess{sess}_kv{kv}"
