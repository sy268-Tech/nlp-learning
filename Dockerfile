# MiniGPT Dockerfile
# 用法:
#   docker build -t minigpt .
#   docker run -p 8000:8000 -v ./mini-gpt-data:/app/mini-gpt/data minigpt

FROM python:3.11-slim

WORKDIR /app

# ── 系统依赖 ──
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ \
    && rm -rf /var/lib/apt/lists/*

# ── Python 依赖 ──
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 安装 FastAPI 服务器额外依赖
RUN pip install --no-cache-dir fastapi uvicorn[standard]

# ── 项目文件 ──
COPY . .

# ── 暴露端口 ──
EXPOSE 8000

# ── 启动 ──
# 默认启动 API server，可覆盖为 Gradio GUI
CMD ["python", "server/main.py", "--host", "0.0.0.0", "--port", "8000"]

# 启动 Gradio GUI:
# CMD ["python", "gui.py"]
