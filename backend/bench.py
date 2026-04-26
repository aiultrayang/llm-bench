import json
import time
import threading
from typing import List, Dict, Any, Optional
from backend.database import SessionLocal, BenchResult, BenchSession, ComparisonResult
from backend.engines import get_engine


def run_benchmark(
    session_id: int,
    engine_name: str,
    config: Dict[str, Any],
    input_tokens_list: List[int],
    output_tokens: int = 128,
    callback=None,
) -> List[Dict[str, Any]]:
    engine = get_engine(engine_name, config)
    label = engine.get_label()
    results = []

    if not engine.launch():
        return [{"error": f"Failed to launch {engine_name}"}]

    try:
        for inp_tokens in input_tokens_list:
            r = engine.benchmark_streaming(inp_tokens, output_tokens)
            if r:
                r["config_label"] = label
                r["engine"] = engine_name
                r["tflops"] = 2 * 27e9 * r["input_tokens"] / r["prefill_time"] / 1e12 if r["prefill_time"] > 0 else 0
                results.append(r)
                _save_result(session_id, r)
                if callback:
                    callback(r)
            time.sleep(1)
    finally:
        engine.stop()

    return results


def _save_result(session_id: int, result: Dict[str, Any]):
    db = SessionLocal()
    try:
        db_result = BenchResult(
            session_id=session_id,
            config_label=result.get("config_label", ""),
            engine=result.get("engine", ""),
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            prefill_time=result["prefill_time"],
            decode_time=result["decode_time"],
            total_time=result["total_time"],
            prefill_speed=result["prefill_speed"],
            decode_speed=result["decode_speed"],
            tflops=result.get("tflops"),
            config=result.get("config", {}),
        )
        db.add(db_result)
        db.commit()
    finally:
        db.close()


def run_comparison(
    session_id: int,
    model_path: str,
    engine_name: str,
    configs: List[Dict[str, Any]],
    input_tokens_list: List[int],
    output_tokens: int = 128,
    callback=None,
) -> Dict[str, Any]:
    all_results = {}

    for config in configs:
        label = get_engine(engine_name, config).get_label()
        if callback:
            callback({"status": "running", "config": label})
        results = run_benchmark(
            session_id, engine_name, config, input_tokens_list, output_tokens
        )
        all_results[label] = results

    comparison = _compare_results(all_results)
    _save_comparisons(session_id, comparison)
    recommendation = _generate_recommendation(comparison, engine_name)

    db = SessionLocal()
    try:
        session = db.query(BenchSession).filter(BenchSession.id == session_id).first()
        if session:
            session.status = "completed"
            session.recommendation = recommendation
            db.commit()
    finally:
        db.close()

    return {
        "all_results": all_results,
        "comparison": comparison,
        "recommendation": recommendation,
    }


def _compare_results(all_results: Dict[str, List[Dict]]) -> List[Dict[str, Any]]:
    comparisons = []
    labels = list(all_results.keys())

    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a_label, b_label = labels[i], labels[j]
            a_data = all_results[a_label]
            b_data = all_results[b_label]

            for metric in ["prefill_speed", "decode_speed"]:
                a_vals = [r[metric] for r in a_data if r.get(metric)]
                b_vals = [r[metric] for r in b_data if r.get(metric)]
                if not a_vals or not b_vals:
                    continue

                a_avg = sum(a_vals) / len(a_vals)
                b_avg = sum(b_vals) / len(b_vals)

                if a_avg >= b_avg:
                    winner, improvement = a_label, (a_avg - b_avg) / b_avg * 100
                else:
                    winner, improvement = b_label, (b_avg - a_avg) / a_avg * 100

                comparisons.append({
                    "config_a_label": a_label,
                    "config_b_label": b_label,
                    "metric": metric,
                    "improvement_pct": round(improvement, 2),
                    "winner": winner,
                })

            if a_data and b_data:
                a_max = max(r["input_tokens"] for r in a_data)
                b_max = max(r["input_tokens"] for r in b_data)
                max_winner = a_label if a_max >= b_max else b_label
                comparisons.append({
                    "config_a_label": a_label,
                    "config_b_label": b_label,
                    "metric": "max_context_length",
                    "improvement_pct": round(abs(a_max - b_max) / min(a_max, b_max) * 100, 2),
                    "winner": max_winner,
                })

    return comparisons


def _save_comparisons(session_id: int, comparisons: List[Dict]):
    db = SessionLocal()
    try:
        for c in comparisons:
            db.add(ComparisonResult(session_id=session_id, **c))
        db.commit()
    finally:
        db.close()


def _generate_recommendation(comparisons: List[Dict], engine_name: str) -> str:
    if not comparisons:
        return "No comparison data available."

    winners = {}
    for c in comparisons:
        w = c["winner"]
        winners[w] = winners.get(w, 0) + 1

    best = max(winners, key=winners.get)
    decode_cmps = [c for c in comparisons if c["metric"] == "decode_speed"]
    context_cmps = [c for c in comparisons if c["metric"] == "max_context_length"]

    lines = [f"Based on {len(comparisons)} comparisons using {engine_name}:\n"]
    lines.append(f"Best overall configuration: {best}\n")

    if decode_cmps:
        best_decode = max(decode_cmps, key=lambda x: x["improvement_pct"])
        lines.append(
            f"Decode speed: {best_decode['winner']} is {best_decode['improvement_pct']}% faster"
        )

    if context_cmps:
        best_ctx = max(context_cmps, key=lambda x: x["improvement_pct"])
        lines.append(
            f"Max context: {best_ctx['winner']} supports {best_ctx['improvement_pct']}% longer sequences"
        )

    lines.append("\nKey insights from testing:")
    if "kv8" in best.lower() or "quant_policy" in best.lower():
        lines.append("- KV8 quantization significantly improves long-context decode speed")
    if "cache" in best.lower():
        lines.append("- Cache allocation tuning affects maximum context length")
    lines.append("- For V100 GPUs, bandwidth is the bottleneck; reducing data transfer is key")

    return "\n".join(lines)


def get_auto_configs(engine_name: str, model_path: str, base_config: Dict[str, Any] = None) -> List[Dict[str, Any]]:
    base = base_config or {}
    configs = []

    if engine_name == "lmdeploy":
        common = {
            "engine": "lmdeploy",
            "model_path": model_path,
            "tp": base.get("tp", 2),
            "max_batch_size": base.get("max_batch_size", 8),
            "dtype": base.get("dtype", "float16"),
            "max_prefill_token_num": base.get("max_prefill_token_num", 8192),
            "cuda_devices": base.get("cuda_devices", "0,2"),
            **{k: v for k, v in base.items() if k not in [
                "tp", "max_batch_size", "dtype", "max_prefill_token_num", "cuda_devices",
                "cache_max_entry_count", "session_len", "quant_policy"
            ]},
        }
        configs = [
            {
                **common,
                "cache_max_entry_count": 0.3,
                "session_len": 32768,
                "quant_policy": 0,
            },
            {
                **common,
                "cache_max_entry_count": 0.6,
                "session_len": 65536,
                "quant_policy": 0,
            },
            {
                **common,
                "cache_max_entry_count": 0.8,
                "session_len": 65536,
                "quant_policy": 8,
            },
        ]
    elif engine_name == "vllm":
        common = {
            "engine": "vllm",
            "model_path": model_path,
            "tp": base.get("tp", 2),
            "dtype": base.get("dtype", "float16"),
            "cuda_devices": base.get("cuda_devices", "0,2"),
            **{k: v for k, v in base.items() if k not in [
                "tp", "dtype", "cuda_devices",
                "session_len", "gpu_memory_utilization", "kv_cache_dtype"
            ]},
        }
        configs = [
            {
                **common,
                "session_len": 32768,
                "gpu_memory_utilization": 0.9,
            },
            {
                **common,
                "session_len": 65536,
                "gpu_memory_utilization": 0.95,
                "kv_cache_dtype": "fp8",
            },
        ]
    elif engine_name == "llama_cpp":
        common = {
            "engine": "llama_cpp",
            "model_path": model_path,
            "cuda_devices": base.get("cuda_devices", "0"),
            **{k: v for k, v in base.items() if k not in [
                "cuda_devices", "tp", "session_len", "n_gpu_layers", "batch_size"
            ]},
        }
        configs = [
            {
                **common,
                "tp": 1,
                "session_len": 32768,
                "n_gpu_layers": 999,
                "batch_size": 512,
            },
        ]

    return configs
