"""HTTP front end of the tool service (a separate process in cluster mode)."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .service import ToolBusy, ToolService, UnknownTool


class CallRequest(BaseModel):
    name: str
    args: dict[str, Any] = {}
    key: Optional[str] = None
    workflow_id: Optional[str] = None
    step_seq: Optional[int] = None


def create_app(service: ToolService) -> FastAPI:
    app = FastAPI(title="durable-agent tool service")

    @app.post("/call")
    def call(req: CallRequest) -> dict:
        try:
            return service.call(req.name, req.args, key=req.key,
                                workflow_id=req.workflow_id, step_seq=req.step_seq)
        except ToolBusy:
            raise HTTPException(status_code=409, detail="idempotency key in progress")
        except UnknownTool:
            raise HTTPException(status_code=404, detail=f"unknown tool {req.name}")

    @app.get("/effects")
    def effects(workflow_id: Optional[str] = None) -> list[dict]:
        return service.effects(workflow_id)

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    return app
