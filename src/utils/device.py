"""Runtime device selection with safe CPU fallback."""
import logging
import torch

log = logging.getLogger(__name__)

def get_device(preference: str = "auto") -> torch.device:
    preference = preference.lower()
    if preference == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(preference)
        if device.type == "cuda" and not torch.cuda.is_available():
            log.warning("CUDA requested but unavailable; using CPU")
            device = torch.device("cpu")
    if device.type == "cuda":
        log.info("Using %s (%s)", device, torch.cuda.get_device_name(device))
    return device
