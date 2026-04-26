from pydantic import BaseModel
from typing import Optional, List, Dict, Any


class EngineConfig(BaseModel):
    engine: str
    model_path: str
    tp: int = 2
    max_batch_size: int = 8
    cache_max_entry_count: float = 0.8
    session_len: int = 65536
    quant_policy: int = 0
    dtype: str = "float16"
    max_prefill_token_num: int = 8192
    extra_args: Dict[str, Any] = {}


class BenchRequest(BaseModel):
    name: str
    model_path: str
    engines: List[str] = ["lmdeploy"]
    configs: List[EngineConfig] = []
    input_tokens_start: int = 1024
    input_tokens_step: int = 1024
    input_tokens_max: int = 65536
    output_tokens: int = 128
    auto_optimize: bool = True
    base_config: Dict[str, Any] = {}
    engine_configs: Dict[str, Dict[str, Any]] = {}


class PrefillBenchResult(BaseModel):
    input_tokens: int
    output_tokens: int
    prefill_time: float
    decode_time: float
    total_time: float
    prefill_speed: float
    decode_speed: float
    tflops: Optional[float] = None
    gpu_util: Optional[float] = None


class BenchSessionResponse(BaseModel):
    id: int
    name: str
    model_path: str
    engine: str
    config: Dict[str, Any]
    status: str
    recommendation: Optional[str] = None
    created_at: str


class ComparisonResponse(BaseModel):
    config_a_label: str
    config_b_label: str
    metric: str
    improvement_pct: float
    winner: str


class OptimizationSuggestion(BaseModel):
    parameter: str
    current_value: Any
    suggested_value: Any
    reason: str
    expected_improvement: str
