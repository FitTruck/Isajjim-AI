"""One pipeline per initialized device. Only idle, ready devices enter the FIFO."""

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class _Slot:
    pipeline: object = None
    task_id: Optional[str] = None


class GPUPoolManager:
    def __init__(self, devices: List[str]):
        self.devices = list(dict.fromkeys(devices or ["cpu"]))
        self._slots = {device: _Slot() for device in self.devices}
        self._idle: asyncio.Queue[str] = asyncio.Queue()
        self._image_slots = asyncio.Semaphore(0)

    @property
    def ready_devices(self) -> List[str]:
        """Initialized devices, including those currently busy."""
        return [d for d in self.devices if self.has_pipeline(d)]

    def has_pipeline(self, device: str) -> bool:
        return device in self._slots and self._slots[device].pipeline is not None

    @property
    def image_slots(self) -> asyncio.Semaphore:
        """Limit downloads and decoded images across all estimates."""
        if not self.ready_devices:
            raise RuntimeError("AI pipeline is not ready")
        return self._image_slots

    async def initialize_pipelines(
        self,
        factory: Callable[[str], object],
        skip_on_error: bool = True,
    ) -> int:
        """Load each device once. Keep failures visible but out of dispatch."""
        for device, slot in self._slots.items():
            if slot.pipeline is not None:
                continue
            try:
                logger.info("[%s] initializing pipeline...", device)
                pipeline = factory(device)
                if pipeline is None:
                    raise RuntimeError("factory returned no pipeline")
            except Exception:
                if not skip_on_error:
                    raise
                logger.exception("[%s] pipeline init failed", device)
                continue
            slot.pipeline = pipeline
            self._idle.put_nowait(device)
            # Bound memory across all estimates: one active image and one
            # prefetched image per initialized device.
            self._image_slots.release()
            self._image_slots.release()
        return len(self.ready_devices)

    async def acquire(self, task_id: str, wait_timeout: float = 300.0) -> str:
        if not self.ready_devices:
            raise RuntimeError("AI pipeline is not ready")
        try:
            async with asyncio.timeout(wait_timeout):
                device = await self._idle.get()
        except asyncio.TimeoutError:
            raise RuntimeError(f"GPU pool acquire timeout (task={task_id})") from None
        self._slots[device].task_id = task_id
        return device

    async def release(self, device: str) -> None:
        slot = self._slots.get(device)
        if slot is None or slot.task_id is None:
            return
        slot.task_id = None
        self._idle.task_done()
        self._idle.put_nowait(device)

    @asynccontextmanager
    async def pipeline_context(self, task_id: str):
        device = await self.acquire(task_id)
        try:
            yield device, self._slots[device].pipeline
        finally:
            await self.release(device)

    def get_status(self) -> Dict:
        try:
            import torch

            mem_for_cuda = torch.cuda.is_available()
        except Exception:
            mem_for_cuda = False

        devices: Dict[str, Dict] = {}
        for device, slot in self._slots.items():
            mem_mb = 0
            if mem_for_cuda and device.startswith("cuda:"):
                try:
                    idx = int(device.split(":")[1])
                    mem_mb = int(torch.cuda.memory_allocated(idx) / (1024 * 1024))
                except Exception:
                    pass
            devices[device] = {
                "available": slot.pipeline is not None and slot.task_id is None,
                "task_id": slot.task_id,
                "memory_used_mb": mem_mb,
                "has_pipeline": slot.pipeline is not None,
            }

        return {
            "total_devices": len(self.devices),
            "available_devices": self._idle.qsize(),
            "pipelines_initialized": len(self.ready_devices),
            "devices": devices,
        }


# -----------------------------------------------------------------------------
# Module-level singleton
# -----------------------------------------------------------------------------
_pool: Optional[GPUPoolManager] = None


def initialize_gpu_pool(devices: List[str]) -> GPUPoolManager:
    global _pool
    _pool = GPUPoolManager(devices)
    return _pool


def get_gpu_pool() -> GPUPoolManager:
    if _pool is None:
        raise RuntimeError("GPU pool not initialized")
    return _pool


async def shutdown_gpu_pool() -> None:
    global _pool
    _pool = None
