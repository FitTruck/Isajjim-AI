"""/health, /gpu-status."""

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from common.gpu_pool_manager import get_gpu_pool

router = APIRouter()


@router.get("/")
async def root():
    """Root liveness response so health/uptime probes hitting `/` get 200, not 404."""
    return {
        "service": "Boxer Furniture Analysis API",
        "status": "ok",
        "endpoints": {"health": "/health", "gpu_status": "/gpu-status", "docs": "/docs"},
    }


@router.get("/health")
async def health_check():
    try:
        ready = get_gpu_pool().ready_devices
    except RuntimeError:
        ready = []
    # Keep the public "cuda" spelling even for cuda:N.
    device = ready[0].partition(":")[0] if ready else "unavailable"
    return {"status": "healthy", "device": device}


@router.get("/gpu-status")
async def gpu_status():
    try:
        return JSONResponse(get_gpu_pool().get_status())
    except RuntimeError as e:
        return JSONResponse(
            {
                "error": str(e),
                "total_devices": 0,
                "available_devices": 0,
                "devices": {},
                # Legacy keys for probes that run before startup.
                "total_gpus": 0,
                "available_gpus": 0,
                "pipelines_initialized": 0,
                "gpus": {},
            }
        )
