"""
Servidor FastAPI — punto de entrada de la aplicación.
Sirve el frontend y expone el endpoint /chat para el agente.
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

from src.agent import CopayAgent

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class MessageIn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[MessageIn] = Field(default_factory=list)


class ChatResponse(BaseModel):
    response: str


# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

_agent: CopayAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent
    _agent = CopayAgent()  # inicializa RAG y cliente LLM una sola vez
    yield


app = FastAPI(
    title="CopayBot — Estimador Agéntico de Copago",
    version="1.0.0",
    description="Agente IA que calcula tu copago médico según síntomas y plan de seguro.",
    lifespan=lifespan,
)

# Archivos estáticos
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(str(static_dir / "index.html"))


@app.post("/chat", response_model=ChatResponse, summary="Enviar mensaje al agente")
async def chat(req: ChatRequest):
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agente no inicializado.")

    # Sanitizar historial: solo roles válidos
    valid_roles = {"user", "assistant"}
    history = [
        {"role": m.role, "content": m.content}
        for m in req.history
        if m.role in valid_roles
    ]

    try:
        reply = _agent.chat(history, req.message)
        return ChatResponse(response=reply)
    except EnvironmentError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error del agente: {exc}")


@app.get("/health", summary="Estado del servicio")
async def health():
    return {
        "status": "ok",
        "model": os.environ.get("GITHUB_MODEL", "gpt-4o-mini"),
        "agent_ready": _agent is not None,
    }


# ---------------------------------------------------------------------------
# Ejecución directa
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8001, reload=True)
