"""A small API: send HDFS log lines, get normal or abnormal for each block.

Run: uvicorn src.service:app --port 8000
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.detector import LogDetector

LogLine = Annotated[str, Field(max_length=5000)]


class LogRequest(BaseModel):
    lines: list[LogLine] = Field(min_length=1, max_length=5000)


class BlockResult(BaseModel):
    block_id: str
    label: str
    score: float
    log_lines: int


class LogResponse(BaseModel):
    model: str
    threshold: float
    results: list[BlockResult]


@asynccontextmanager
async def load_model(app):
    torch.set_num_threads(1)
    app.state.detector = LogDetector(Path(os.getenv("MODEL_DIR", "models")))
    yield


app = FastAPI(title="Cloud Log Anomaly Detection", lifespan=load_model)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model": request.app.state.detector.name}


@app.post("/predict")
def predict(body: LogRequest, request: Request) -> LogResponse:
    detector = request.app.state.detector
    results = detector.predict(body.lines)
    if not results:
        raise HTTPException(422, "No HDFS block ID (like blk_123) was found in the log lines.")
    return LogResponse(model=detector.name, threshold=detector.threshold, results=results)
