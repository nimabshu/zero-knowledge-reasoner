"""Device helper: CUDA when available (e.g. a Colab GPU runtime), otherwise CPU.
On CPU every script behaves exactly as in the CPU experiments reported in docs/REPORT.md."""
import torch

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def autocast():
    return torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16)


def to_dev(*tensors):
    out = tuple(t.to(DEVICE) for t in tensors)
    return out if len(out) > 1 else out[0]
