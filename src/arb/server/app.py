"""FastAPI server for the Adversarial Robustness Benchmark."""

from __future__ import annotations

import hashlib
import logging
import os
import time
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "data/results"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

async def require_api_key(key: str | None = Depends(_api_key_header)) -> str:
    valid = {k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()}
    if not valid:
        return "dev"
    if not key:
        raise HTTPException(401, "Missing X-API-Key header")
    if key not in valid:
        raise HTTPException(403, "Invalid API key")
    return key

class _RateLimiter:
    def __init__(self, rpm: int = 60) -> None:
        self.rpm = rpm
        self._hits: dict[str, list[float]] = defaultdict(list)

    def check(self, request: Request) -> None:
        ip = (request.headers.get("x-forwarded-for", "").split(",")[0].strip()
              or (request.client.host if request.client else "?"))
        key = hashlib.sha256(ip.encode()).hexdigest()[:16]
        now = time.time()
        self._hits[key] = [t for t in self._hits[key] if t > now - 60]
        if len(self._hits[key]) >= self.rpm:
            raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": "60"})
        self._hits[key].append(now)

_rl = _RateLimiter(int(os.getenv("RATE_LIMIT_RPM", "60")))

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="Adversarial Robustness Benchmark", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:8501").split(","),
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    version: str
    attacks: list[str]

class AuditStatusResponse(BaseModel):
    audit_id: str
    status: str
    model_name: str
    created_at: str
    results: dict[str, Any] | None = None

class LeaderboardEntrySchema(BaseModel):
    model_name: str
    clean_accuracy: float
    robust_accuracy: float
    worst_class_robust: float
    false_champion_count: int
    inference_latency_ms: float
    attack_suite: str
    submitted_at: str

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/v1/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    _rl.check(request)
    from arb.models import AttackType
    return HealthResponse(
        status="healthy" if RESULTS_DIR.exists() else "degraded",
        version="0.1.0",
        attacks=[a.value for a in AttackType],
    )

@app.post("/api/v1/audit", response_model=AuditStatusResponse)
async def create_audit(
    request: Request,
    model_name: str = Form(...),
    model_type: str = Form("pytorch"),
    attacks: str = Form("fgsm,pgd"),
    epsilon: float = Form(0.03),
    model_file: UploadFile = File(...),
    data_file: UploadFile = File(...),
    _k: str = Depends(require_api_key),
) -> AuditStatusResponse:
    _rl.check(request)

    # Validate
    model_bytes = await model_file.read()
    data_bytes = await data_file.read()
    max_mb = int(os.getenv("MAX_UPLOAD_MB", "200"))
    if len(model_bytes) > max_mb * 1024 * 1024:
        raise HTTPException(413, f"Model file exceeds {max_mb}MB limit")

    audit_id = str(uuid.uuid4())
    audit_dir = RESULTS_DIR / audit_id
    audit_dir.mkdir(parents=True, exist_ok=True)

    m_ext = (model_file.filename or "bin").rsplit(".", 1)[-1]
    d_ext = (data_file.filename or "npz").rsplit(".", 1)[-1]
    (audit_dir / f"model.{m_ext}").write_bytes(model_bytes)
    (audit_dir / f"data.{d_ext}").write_bytes(data_bytes)

    meta = {
        "audit_id": audit_id, "status": "pending", "model_name": model_name,
        "model_type": model_type, "attacks": attacks.split(","),
        "epsilon": epsilon, "created_at": datetime.utcnow().isoformat(),
    }
    import json
    (audit_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

    return AuditStatusResponse(
        audit_id=audit_id, status="pending",
        model_name=model_name, created_at=meta["created_at"],
    )

@app.get("/api/v1/audit/{audit_id}", response_model=AuditStatusResponse)
async def get_audit(audit_id: str, request: Request) -> AuditStatusResponse:
    _rl.check(request)
    import json
    meta_path = RESULTS_DIR / audit_id / "metadata.json"
    if not meta_path.exists():
        raise HTTPException(404, f"Audit {audit_id} not found")
    meta = json.loads(meta_path.read_text())
    report_path = RESULTS_DIR / audit_id / "report.json"
    results = json.loads(report_path.read_text()) if report_path.exists() else None
    return AuditStatusResponse(
        audit_id=meta["audit_id"], status=meta.get("status", "pending"),
        model_name=meta["model_name"], created_at=meta["created_at"], results=results,
    )

@app.get("/api/v1/leaderboard", response_model=list[LeaderboardEntrySchema])
async def get_leaderboard(
    request: Request, sort_by: str = "robust_accuracy", limit: int = 50,
) -> list[LeaderboardEntrySchema]:
    _rl.check(request)
    from arb.evaluation.evaluator import Leaderboard
    lb = Leaderboard(str(RESULTS_DIR / "_leaderboard.json"))
    return [LeaderboardEntrySchema(**e) for e in lb.get(sort_by, limit)]

@app.post("/api/v1/leaderboard", response_model=LeaderboardEntrySchema)
async def submit_leaderboard(
    entry: LeaderboardEntrySchema, request: Request, _k: str = Depends(require_api_key),
) -> LeaderboardEntrySchema:
    _rl.check(request)
    from arb.evaluation.evaluator import Leaderboard
    from arb.models import LeaderboardEntry
    lb = Leaderboard(str(RESULTS_DIR / "_leaderboard.json"))
    lb.submit(LeaderboardEntry(**entry.model_dump()))
    return entry
