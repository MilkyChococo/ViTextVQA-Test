"""Measure pipeline stages and PyTorch allocations on each CUDA device."""

from time import perf_counter


class StageTimer:
    """Record consecutive, non-overlapping stages of one graph build."""

    def __init__(self, devices):
        self.devices = devices
        self.timings = {}
        self.started = self.previous = perf_counter()

    def finish(self, stage: str, *, synchronize: bool = False) -> None:
        if synchronize and self.devices:
            import torch

            for device in self.devices:
                torch.cuda.synchronize(device)
        now = perf_counter()
        self.timings[f"{stage}_ms"] = (now - self.previous) * 1000
        self.previous = now

    @property
    def total_ms(self) -> float:
        return (self.previous - self.started) * 1000


def start_memory_measurement():
    import torch

    devices = range(torch.cuda.device_count()) if torch.cuda.is_available() else ()
    for device in devices:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    return devices


def peak_memory(devices):
    import torch

    peaks = {str(d): torch.cuda.max_memory_allocated(d) / 2**20 for d in devices}
    return {
        "peak_gpu_memory_mib": max(peaks.values(), default=None),
        "peak_gpu_memory_mib_by_device": peaks,
    }
