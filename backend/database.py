from sqlalchemy import create_engine, Column, Integer, Float, String, JSON, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime

DATABASE_URL = "sqlite:///./llm_bench.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class BenchSession(Base):
    __tablename__ = "bench_sessions"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    model_path = Column(String(512), nullable=False)
    engine = Column(String(50), nullable=False)
    config = Column(JSON, nullable=False)
    status = Column(String(20), default="pending")
    recommendation = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class BenchResult(Base):
    __tablename__ = "bench_results"
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, nullable=False, index=True)
    config_label = Column(String(255), nullable=False)
    engine = Column(String(50), nullable=False)
    input_tokens = Column(Integer, nullable=False)
    output_tokens = Column(Integer, nullable=False)
    prefill_time = Column(Float, nullable=False)
    decode_time = Column(Float, nullable=False)
    total_time = Column(Float, nullable=False)
    prefill_speed = Column(Float, nullable=False)
    decode_speed = Column(Float, nullable=False)
    tflops = Column(Float, nullable=True)
    gpu_util = Column(Float, nullable=True)
    config = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class ComparisonResult(Base):
    __tablename__ = "comparison_results"
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, nullable=False, index=True)
    config_a_label = Column(String(255), nullable=False)
    config_b_label = Column(String(255), nullable=False)
    metric = Column(String(50), nullable=False)
    improvement_pct = Column(Float, nullable=False)
    winner = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class EngineEnvConfig(Base):
    __tablename__ = "engine_env_configs"
    id = Column(Integer, primary_key=True, index=True)
    engine = Column(String(50), nullable=False, unique=True)
    executable_path = Column(String(512), nullable=True)
    env_vars = Column(JSON, nullable=True)
    extra_paths = Column(String(1024), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
