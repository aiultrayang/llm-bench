import json
import asyncio
import threading
from typing import List, Optional, Dict, Any
from pathlib import Path
from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from backend.database import init_db, get_db, BenchSession, BenchResult, ComparisonResult, EngineEnvConfig
from backend.models import (
    BenchRequest,
    BenchSessionResponse,
    ComparisonResponse,
    OptimizationSuggestion,
)
from backend.bench import run_comparison, get_auto_configs
from backend.engine_params import (
    parse_help_output,
    get_engine_status,
    get_all_engine_params,
    check_engine_available,
    scan_engine_paths,
    scan_all_engines,
)

app = FastAPI(title="LLM Bench", description="LLM Performance Benchmark System")

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.on_event("startup")
def startup():
    init_db()


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = FRONTEND_DIR / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(), status_code=200)
    return HTMLResponse(content="<h1>LLM Bench</h1><p>Frontend not found.</p>")


@app.get("/api/sessions", response_model=List[BenchSessionResponse])
async def list_sessions(db: Session = Depends(get_db)):
    sessions = db.query(BenchSession).order_by(BenchSession.id.desc()).all()
    return [
        BenchSessionResponse(
            id=s.id,
            name=s.name,
            model_path=s.model_path,
            engine=s.engine,
            config=s.config,
            status=s.status,
            recommendation=s.recommendation,
            created_at=s.created_at.isoformat() if s.created_at else "",
        )
        for s in sessions
    ]


@app.post("/api/sessions")
async def create_session(req: BenchRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    session = BenchSession(
        name=req.name,
        model_path=req.model_path,
        engine=",".join(req.engines),
        config={"engines": req.engines, "output_tokens": req.output_tokens, "auto_optimize": req.auto_optimize},
        status="running",
    )
    db.add(session)
    db.commit()
    db.refresh(session)

    sid = session.id
    background_tasks.add_task(_run_bench_background, sid, req)

    return {"session_id": sid, "status": "started"}


def _run_bench_background(session_id: int, req: BenchRequest):
    # Generate input_tokens_list from start/step/max
    input_tokens_list = list(range(
        req.input_tokens_start,
        req.input_tokens_max + 1,
        req.input_tokens_step
    ))

    for engine_name in req.engines:
        # 获取该引擎的独立配置，优先使用 engine_configs，否则使用 base_config
        engine_config = req.engine_configs.get(engine_name, req.base_config)
        
        if req.auto_optimize:
            configs = get_auto_configs(engine_name, req.model_path, engine_config)
        else:
            configs = [c.dict() for c in req.configs] if req.configs else get_auto_configs(engine_name, req.model_path, engine_config)

        run_comparison(
            session_id=session_id,
            model_path=req.model_path,
            engine_name=engine_name,
            configs=configs,
            input_tokens_list=input_tokens_list,
            output_tokens=req.output_tokens,
        )


@app.get("/api/sessions/{session_id}/results")
async def get_results(session_id: int, db: Session = Depends(get_db)):
    results = db.query(BenchResult).filter(BenchResult.session_id == session_id).all()
    return [
        {
            "id": r.id,
            "config_label": r.config_label,
            "engine": r.engine,
            "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens,
            "prefill_time": r.prefill_time,
            "decode_time": r.decode_time,
            "total_time": r.total_time,
            "prefill_speed": r.prefill_speed,
            "decode_speed": r.decode_speed,
            "tflops": r.tflops,
            "config": r.config,
        }
        for r in results
    ]


@app.get("/api/sessions/{session_id}/comparisons")
async def get_comparisons(session_id: int, db: Session = Depends(get_db)):
    comparisons = db.query(ComparisonResult).filter(ComparisonResult.session_id == session_id).all()
    return [
        ComparisonResponse(
            config_a_label=c.config_a_label,
            config_b_label=c.config_b_label,
            metric=c.metric,
            improvement_pct=c.improvement_pct,
            winner=c.winner,
        )
        for c in comparisons
    ]


@app.get("/api/sessions/{session_id}/chart")
async def get_chart_data(session_id: int, db: Session = Depends(get_db)):
    results = db.query(BenchResult).filter(BenchResult.session_id == session_id).order_by(BenchResult.input_tokens).all()
    labels = list(set(r.config_label for r in results))
    datasets = {}
    for label in labels:
        label_results = sorted(
            [r for r in results if r.config_label == label],
            key=lambda x: x.input_tokens
        )
        datasets[label] = {
            "prefill_speed": [
                {"x": r.input_tokens, "y": r.prefill_speed} for r in label_results
            ],
            "decode_speed": [
                {"x": r.input_tokens, "y": r.decode_speed} for r in label_results
            ],
            "prefill_time": [
                {"x": r.input_tokens, "y": r.prefill_time} for r in label_results
            ],
            "decode_time": [
                {"x": r.input_tokens, "y": r.decode_time} for r in label_results
            ],
        }
    return {"labels": labels, "datasets": datasets}


@app.get("/api/sessions/{session_id}/recommendation")
async def get_recommendation(session_id: int, db: Session = Depends(get_db)):
    session = db.query(BenchSession).filter(BenchSession.id == session_id).first()
    if not session:
        raise HTTPException(404)
    return {"recommendation": session.recommendation or "Pending..."}


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: int, db: Session = Depends(get_db)):
    db.query(BenchResult).filter(BenchResult.session_id == session_id).delete()
    db.query(ComparisonResult).filter(ComparisonResult.session_id == session_id).delete()
    db.query(BenchSession).filter(BenchSession.id == session_id).delete()
    db.commit()
    return {"status": "deleted"}


@app.post("/api/import")
async def import_results(data: dict, db: Session = Depends(get_db)):
    file_path = data.get("file_path")
    if not file_path or not Path(file_path).exists():
        raise HTTPException(400, "File not found")

    with open(file_path) as f:
        results = json.load(f)

    session = BenchSession(
        name=data.get("name", Path(file_path).stem),
        model_path=data.get("model_path", "unknown"),
        engine=data.get("engine", "lmdeploy"),
        config=data.get("config", {}),
        status="completed",
    )
    db.add(session)
    db.commit()
    db.refresh(session)

    for r in results:
        if r.get("status") != "success":
            continue
        db.add(BenchResult(
            session_id=session.id,
            config_label=r.get("config", data.get("config_label", "imported")),
            engine=data.get("engine", "lmdeploy"),
            input_tokens=r.get("input_tokens", 0),
            output_tokens=r.get("output_tokens", 0),
            prefill_time=r.get("prefill_time", 0),
            decode_time=r.get("decode_time", 0),
            total_time=r.get("total_time", 0),
            prefill_speed=r.get("prefill_speed", 0),
            decode_speed=r.get("decode_speed", 0),
            tflops=r.get("tflops"),
        ))
    db.commit()
    return {"session_id": session.id, "imported": len(results)}


# ============ Engine Configuration APIs ============

@app.get("/api/engines/status")
async def get_engines_status():
    """Get availability status for all engines"""
    return get_engine_status()


@app.get("/api/engines/{engine_name}/params")
async def get_engine_params(engine_name: str):
    """Get all configurable parameters for an engine"""
    params = parse_help_output(engine_name)
    if not params:
        raise HTTPException(404, f"Engine {engine_name} not found or has no params")
    return {"engine": engine_name, "params": params}


@app.get("/api/engines/{engine_name}/params/{category}")
async def get_engine_params_by_category(engine_name: str, category: str):
    """Get parameters for an engine filtered by category"""
    all_params = parse_help_output(engine_name)
    filtered = [p for p in all_params if p.get("category") == category]
    return {"engine": engine_name, "category": category, "params": filtered}


@app.get("/api/engines/params/all")
async def get_all_params():
    """Get parameters for all engines"""
    return get_all_engine_params()


@app.get("/api/engines/{engine_name}/env")
async def get_engine_env(engine_name: str, db: Session = Depends(get_db)):
    """Get environment configuration for an engine"""
    config = db.query(EngineEnvConfig).filter(EngineEnvConfig.engine == engine_name).first()
    if not config:
        return {"engine": engine_name, "executable_path": None, "env_vars": {}, "extra_paths": None}
    return {
        "engine": config.engine,
        "executable_path": config.executable_path,
        "env_vars": config.env_vars or {},
        "extra_paths": config.extra_paths,
    }


@app.post("/api/engines/{engine_name}/env")
async def set_engine_env(engine_name: str, data: Dict[str, Any], db: Session = Depends(get_db)):
    """Set environment configuration for an engine"""
    config = db.query(EngineEnvConfig).filter(EngineEnvConfig.engine == engine_name).first()
    if config:
        config.executable_path = data.get("executable_path")
        config.env_vars = data.get("env_vars", {})
        config.extra_paths = data.get("extra_paths")
    else:
        config = EngineEnvConfig(
            engine=engine_name,
            executable_path=data.get("executable_path"),
            env_vars=data.get("env_vars", {}),
            extra_paths=data.get("extra_paths"),
        )
        db.add(config)
    db.commit()
    return {"status": "saved", "engine": engine_name}


@app.get("/api/engines/{engine_name}/check")
async def check_engine(engine_name: str):
    """Check if an engine is available"""
    return check_engine_available(engine_name)


@app.get("/api/engines/{engine_name}/scan")
async def scan_engine(engine_name: str):
    """Scan system for engine executable paths"""
    paths = scan_engine_paths(engine_name)
    return {"engine": engine_name, "paths": paths}


@app.get("/api/engines/scan/all")
async def scan_all():
    """Scan all engines for possible paths"""
    return scan_all_engines()
