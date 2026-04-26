#!/bin/bash
# LLM Bench - LLM 性能基准测试系统启动脚本

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

cd "$PROJECT_DIR"

# 检查虚拟环境
if [ ! -d "llm-bench-venv" ]; then
    echo "创建虚拟环境..."
    python3 -m venv llm-bench-venv
fi

source llm-bench-venv/bin/activate

# 安装依赖
pip install fastapi uvicorn sqlalchemy aiosqlite jinja2 pydantic -q

# 启动服务
echo "启动 LLM Bench 服务..."
echo "访问 http://localhost:9608"
uvicorn backend.main:app --host 0.0.0.0 --port 9608 --reload
