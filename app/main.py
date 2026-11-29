from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.routers import decision, evidence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = PROJECT_ROOT / "static"
(STATIC_DIR / "annotated").mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="智赔 ClaimAgent 微服务接口",
    description=(
        "第十一届华为ICT大赛（2026-2027）创新赛·赛题二（华为云 AgentArts）\n"
        "提供 E1-E5 视觉取证、SIGMA 证据冲突推理、确定性定损报价、反欺诈评分与报告质控 API，"
        "支持直接导出 /openapi.json 注册为 AgentArts 插件/MCP 工具。"
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(evidence.router)
app.include_router(decision.router)


@app.get("/", include_in_schema=False)
def root_redirect():
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["System"])
def health_check():
    return {"status": "ok", "service": "claim-agent-api"}
