import subprocess
import re
import shutil
from typing import Dict, List, Any, Optional
from pathlib import Path
import os


ENGINE_CONFIGS = {
    "lmdeploy": {
        "executable": "lmdeploy",
        "help_cmd": ["lmdeploy", "serve", "api_server", "--help"],
        "search_names": ["lmdeploy", "lmdeploy.py"],
        "search_paths": [
            "/usr/local/bin",
            "/usr/bin",
            "/opt/conda/bin",
            os.path.expanduser("~/.local/bin"),
            os.path.expanduser("~/miniconda3/bin"),
            os.path.expanduser("~/anaconda3/bin"),
        ],
        "known_params": {
            "tp": {"type": "int", "default": 1, "desc": "Tensor parallel size"},
            "server-port": {"type": "int", "default": 23333, "desc": "Server port"},
            "max-batch-size": {"type": "int", "default": 128, "desc": "Maximum batch size"},
            "cache-max-entry-count": {"type": "float", "default": 0.8, "desc": "Cache max entry count ratio"},
            "session-len": {"type": "int", "default": 2048, "desc": "Session length"},
            "quant-policy": {"type": "int", "default": 0, "desc": "Quantization policy (0=FP16, 4=KV4, 8=KV8)"},
            "dtype": {"type": "str", "default": "float16", "desc": "Data type"},
            "max-prefill-token-num": {"type": "int", "default": 8192, "desc": "Max prefill token num"},
            "backend": {"type": "str", "default": "turbomind", "desc": "Backend type"},
            "model-format": {"type": "str", "default": "hf", "desc": "Model format"},
            "num-tokens-per-iter": {"type": "int", "default": 0, "desc": "Number of tokens per iteration"},
            "max-context-len": {"type": "int", "default": 0, "desc": "Max context length"},
            "rope-scaling-factor": {"type": "float", "default": 0.0, "desc": "Rope scaling factor"},
            "log-level": {"type": "str", "default": "ERROR", "desc": "Log level"},
            "api-keys": {"type": "str", "default": "", "desc": "API keys"},
            "ssl": {"type": "bool", "default": False, "desc": "Enable SSL"},
            "ssl-certfile": {"type": "str", "default": "", "desc": "SSL certificate file"},
            "ssl-keyfile": {"type": "str", "default": "", "desc": "SSL key file"},
            "dispatch-policy": {"type": "str", "default": "priority", "desc": "Dispatch policy"},
            "eager-mode": {"type": "bool", "default": False, "desc": "Eager mode"},
        }
    },
    "vllm": {
        "executable": "python",
        "help_cmd": ["python", "-m", "vllm.entrypoints.openai.api_server", "--help"],
        "search_names": ["vllm"],
        "search_paths": [
            "/usr/local/bin",
            "/usr/bin",
            "/opt/conda/bin",
            os.path.expanduser("~/.local/bin"),
            os.path.expanduser("~/miniconda3/bin"),
            os.path.expanduser("~/anaconda3/bin"),
        ],
        "known_params": {
            "host": {"type": "str", "default": "localhost", "desc": "Host address"},
            "port": {"type": "int", "default": 8000, "desc": "Port"},
            "tensor-parallel-size": {"type": "int", "default": 1, "desc": "Tensor parallel size"},
            "gpu-memory-utilization": {"type": "float", "default": 0.9, "desc": "GPU memory utilization"},
            "max-model-len": {"type": "int", "default": 8192, "desc": "Max model length"},
            "dtype": {"type": "str", "default": "auto", "desc": "Data type"},
            "kv-cache-dtype": {"type": "str", "default": "auto", "desc": "KV cache dtype"},
            "max-num-seqs": {"type": "int", "default": 256, "desc": "Max number of sequences"},
            "max-num-batched-tokens": {"type": "int", "default": 8192, "desc": "Max batched tokens"},
            "enable-prefix-caching": {"type": "bool", "default": False, "desc": "Enable prefix caching"},
            "enforce-eager": {"type": "bool", "default": False, "desc": "Enforce eager mode"},
            "max-context-len-to-capture": {"type": "int", "default": 8192, "desc": "Max context len to capture"},
            "block-size": {"type": "int", "default": 16, "desc": "Block size"},
            "swap-space": {"type": "int", "default": 4, "desc": "Swap space in GB"},
            "pipeline-parallel-size": {"type": "int", "default": 1, "desc": "Pipeline parallel size"},
            "seed": {"type": "int", "default": 0, "desc": "Random seed"},
            "trust-remote-code": {"type": "bool", "default": False, "desc": "Trust remote code"},
            "download-dir": {"type": "str", "default": "", "desc": "Download directory"},
            "load-format": {"type": "str", "default": "auto", "desc": "Load format"},
            "tokenizer-mode": {"type": "str", "default": "auto", "desc": "Tokenizer mode"},
            "enable-chunked-prefill": {"type": "bool", "default": False, "desc": "Enable chunked prefill"},
            "speculative-model": {"type": "str", "default": "", "desc": "Speculative model"},
            "num-speculative-tokens": {"type": "int", "default": 0, "desc": "Num speculative tokens"},
        }
    },
    "llama_cpp": {
        "executable": "llama-server",
        "help_cmd": ["llama-server", "--help"],
        "search_names": ["llama-server", "llama.cpp", "main"],
        "search_paths": [
            "/usr/local/bin",
            "/usr/bin",
            "/opt/llama.cpp",
            os.path.expanduser("~/.local/bin"),
            os.path.expanduser("~/llama.cpp"),
        ],
        "known_params": {
            "model": {"type": "str", "default": "", "desc": "Model path"},
            "port": {"type": "int", "default": 8080, "desc": "Port"},
            "host": {"type": "str", "default": "127.0.0.1", "desc": "Host address"},
            "ctx-size": {"type": "int", "default": 512, "desc": "Context size"},
            "n-gpu-layers": {"type": "int", "default": 0, "desc": "Number of GPU layers"},
            "batch-size": {"type": "int", "default": 512, "desc": "Batch size"},
            "ubatch-size": {"type": "int", "default": 512, "desc": "Micro batch size"},
            "n-threads": {"type": "int", "default": 8, "desc": "Number of threads"},
            "n-threads-batch": {"type": "int", "default": 8, "desc": "Threads for batch"},
            "rope-scaling": {"type": "str", "default": "none", "desc": "Rope scaling type"},
            "rope-freq-base": {"type": "float", "default": 0.0, "desc": "Rope frequency base"},
            "rope-freq-scale": {"type": "float", "default": 0.0, "desc": "Rope frequency scale"},
            "yarn-ext-factor": {"type": "float", "default": 1.0, "desc": "YaRN extension factor"},
            "yarn-attn-factor": {"type": "float", "default": 1.0, "desc": "YaRN attention factor"},
            "yarn-beta-fast": {"type": "float", "default": 32.0, "desc": "YaRN beta fast"},
            "yarn-beta-slow": {"type": "float", "default": 1.0, "desc": "YaRN beta slow"},
            "memory-f32": {"type": "bool", "default": False, "desc": "Use f32 memory"},
            "no-mmap": {"type": "bool", "default": False, "desc": "Disable mmap"},
            "mlock": {"type": "bool", "default": False, "desc": "Enable mlock"},
            "numa": {"type": "bool", "default": False, "desc": "Enable NUMA"},
            "verbose": {"type": "bool", "default": False, "desc": "Verbose output"},
            "log-disable": {"type": "bool", "default": False, "desc": "Disable logging"},
            "override-kv": {"type": "str", "default": "", "desc": "Override key-value pairs"},
        }
    }
}


def check_engine_available(engine_name: str) -> Dict[str, Any]:
    """Check if engine executable is available in PATH"""
    config = ENGINE_CONFIGS.get(engine_name)
    if not config:
        return {"available": False, "error": f"Unknown engine: {engine_name}"}
    
    executable = config["executable"]
    if executable == "python":
        try:
            result = subprocess.run(
                ["python", "-c", "import vllm"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                return {"available": True, "path": "python (vllm installed)"}
            return {"available": False, "error": "vllm not installed"}
        except Exception as e:
            return {"available": False, "error": str(e)}
    
    path = shutil.which(executable)
    if path:
        return {"available": True, "path": path}
    return {"available": False, "error": f"{executable} not found in PATH"}


def scan_engine_paths(engine_name: str) -> List[Dict[str, Any]]:
    """Scan system for possible engine executable paths"""
    config = ENGINE_CONFIGS.get(engine_name)
    if not config:
        return []
    
    found_paths = []
    search_names = config.get("search_names", [config.get("executable")])
    search_paths = config.get("search_paths", [])
    
    # 从系统 PATH 中查找
    for name in search_names:
        path = shutil.which(name)
        if path and path not in [p["path"] for p in found_paths]:
            found_paths.append({
                "path": path,
                "source": "PATH",
                "name": name
            })
    
    # 扫描预设路径
    for base_path in search_paths:
        if not os.path.exists(base_path):
            continue
        for name in search_names:
            candidate = os.path.join(base_path, name)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                if candidate not in [p["path"] for p in found_paths]:
                    found_paths.append({
                        "path": candidate,
                        "source": "scan",
                        "name": name
                    })
    
    # 对于 vllm，检查 Python 包
    if engine_name == "vllm":
        try:
            import importlib.util
            spec = importlib.util.find_spec("vllm")
            if spec and spec.origin:
                vllm_path = os.path.dirname(spec.origin)
                if vllm_path not in [p["path"] for p in found_paths]:
                    found_paths.append({
                        "path": f"python -m vllm (package: {vllm_path})",
                        "source": "python",
                        "name": "vllm"
                    })
        except ImportError:
            pass
    
    # 检查 conda 环境
    conda_envs = []
    conda_root = os.environ.get("CONDA_EXE")
    if conda_root:
        conda_root = os.path.dirname(os.path.dirname(conda_root))
        envs_dir = os.path.join(conda_root, "envs")
        if os.path.exists(envs_dir):
            for env_name in os.listdir(envs_dir):
                env_path = os.path.join(envs_dir, env_name)
                bin_path = os.path.join(env_path, "bin")
                if os.path.exists(bin_path):
                    for name in search_names:
                        candidate = os.path.join(bin_path, name)
                        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                            if candidate not in [p["path"] for p in found_paths]:
                                found_paths.append({
                                    "path": candidate,
                                    "source": f"conda:{env_name}",
                                    "name": name
                                })
    
    return found_paths


def scan_all_engines() -> Dict[str, List[Dict[str, Any]]]:
    """Scan all engines for possible paths"""
    result = {}
    for engine_name in ENGINE_CONFIGS:
        result[engine_name] = scan_engine_paths(engine_name)
    return result


def parse_help_output(engine_name: str, custom_path: str = None) -> List[Dict[str, Any]]:
    """Parse engine --help output to extract parameters"""
    config = ENGINE_CONFIGS.get(engine_name)
    if not config:
        return []
    
    params = []
    known = config.get("known_params", {})
    
    for param_name, param_info in known.items():
        param_type = param_info.get("type", "str")
        default = param_info.get("default")
        desc = param_info.get("desc", "")
        
        param_entry = {
            "name": param_name,
            "cli_arg": f"--{param_name}",
            "type": param_type,
            "default": default,
            "description": desc,
            "category": categorize_param(param_name),
        }
        
        if param_type == "bool":
            param_entry["input_type"] = "checkbox"
        elif param_type == "int":
            param_entry["input_type"] = "number"
        elif param_type == "float":
            param_entry["input_type"] = "number"
        else:
            param_entry["input_type"] = "text"
        
        params.append(param_entry)
    
    return sorted(params, key=lambda x: (x["category"], x["name"]))


def categorize_param(param_name: str) -> str:
    """Categorize parameter for UI grouping"""
    if any(k in param_name for k in ["tp", "tensor", "parallel", "pipeline"]):
        return "parallelism"
    elif any(k in param_name for k in ["cache", "memory", "kv"]):
        return "memory"
    elif any(k in param_name for k in ["batch", "seq", "ctx", "context", "session", "token"]):
        return "batching"
    elif any(k in param_name for k in ["quant", "dtype", "format"]):
        return "precision"
    elif any(k in param_name for k in ["port", "host", "server", "api", "ssl"]):
        return "network"
    elif any(k in param_name for k in ["log", "verbose", "debug"]):
        return "logging"
    else:
        return "other"


def get_all_engine_params() -> Dict[str, List[Dict[str, Any]]]:
    """Get parameters for all engines"""
    result = {}
    for engine_name in ENGINE_CONFIGS:
        result[engine_name] = parse_help_output(engine_name)
    return result


def get_engine_status() -> Dict[str, Dict[str, Any]]:
    """Get availability status for all engines"""
    result = {}
    for engine_name in ENGINE_CONFIGS:
        result[engine_name] = check_engine_available(engine_name)
    return result
