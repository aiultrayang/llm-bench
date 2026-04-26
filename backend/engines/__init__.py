from .lmdeploy_engine import LMDeployEngine
from .vllm_engine import VLLMEngine
from .llamacpp_engine import LlamaCppEngine

ENGINES = {
    "lmdeploy": LMDeployEngine,
    "vllm": VLLMEngine,
    "llama_cpp": LlamaCppEngine,
}


def get_engine(name: str, config: dict):
    cls = ENGINES.get(name)
    if not cls:
        raise ValueError(f"Unknown engine: {name}. Available: {list(ENGINES.keys())}")
    return cls(config)
