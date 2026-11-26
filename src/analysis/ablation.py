"""Controlled visual/model ablation configuration helpers."""


ABLATIONS = {
    "visual_only": ["visual"],
    "metadata_only": ["metadata"],
    "fusion": ["visual", "metadata", "fusion"],
    "fusion_set": ["visual", "metadata", "fusion", "set_transformer"],
    "full_supported": ["visual", "metadata", "fusion", "set_transformer", "outlier", "uncertainty"],
}


def validate_ablation(name: str) -> list[str]:
    if name not in ABLATIONS:
        raise KeyError(f"Unknown ablation: {name}")
    return list(ABLATIONS[name])
