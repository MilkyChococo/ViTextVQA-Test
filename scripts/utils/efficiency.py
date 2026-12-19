"""Measure PyTorch allocations separately on each CUDA device."""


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
