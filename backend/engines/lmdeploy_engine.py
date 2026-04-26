from .base import BaseEngine
from typing import Dict, Any, List


class LMDeployEngine(BaseEngine):
    name = "lmdeploy"
    default_port = 23333

    def build_launch_cmd(self) -> List[str]:
        c = self.config
        cmd = [
            "lmdeploy", "serve", "api_server",
            c["model_path"],
            "--backend", "turbomind",
            "--tp", str(c.get("tp", 2)),
            "--server-port", str(self.port),
            "--max-batch-size", str(c.get("max_batch_size", 8)),
            "--cache-max-entry-count", str(c.get("cache_max_entry_count", 0.8)),
            "--session-len", str(c.get("session_len", 65536)),
            "--quant-policy", str(c.get("quant_policy", 0)),
            "--dtype", c.get("dtype", "float16"),
            "--max-prefill-token-num", str(c.get("max_prefill_token_num", 8192)),
        ]
        for k, v in c.get("extra_args", {}).items():
            cmd.extend([f"--{k}", str(v)])
        return cmd

    def get_label(self) -> str:
        qp = self.config.get("quant_policy", 0)
        cache = self.config.get("cache_max_entry_count", 0.8)
        sess = self.config.get("session_len", 65536)
        kv = "FP16" if qp == 0 else f"KV{qp}"
        return f"lmdeploy_{kv}_cache{cache}_sess{sess}"
