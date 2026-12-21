from fastapi import APIRouter
from datetime import datetime, timezone

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check() -> dict:
    return {
        "status": "healthy",
        "service": "electricity-demand-forecasting-api",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
