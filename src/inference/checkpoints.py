"""Safe, explicit loading of locally supplied model checkpoints."""
from pathlib import Path
import torch


def load_checkpoint(model, checkpoint_path, device=None, strict=True):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Checkpoints are local research artifacts; never download or execute arbitrary files.
    payload = torch.load(path, map_location=device, weights_only=True)
    state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict):
        raise ValueError("Checkpoint must contain a state dictionary")
    model.load_state_dict(state, strict=strict)
    model.to(device).eval()
    return model, payload if isinstance(payload, dict) else {"model_state_dict": state}
