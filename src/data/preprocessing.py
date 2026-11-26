"""Image preprocessing and deterministic Color Jitter-free inference transform."""
from PIL import Image
import torch
from torchvision import transforms

def build_transform(image_size: int = 384, train: bool = False):
    if image_size < 32: raise ValueError("image_size must be >= 32")
    ops = [transforms.Resize((image_size, image_size))]
    if train:
        ops += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                transforms.RandomRotation(20), transforms.ColorJitter(brightness=.12, contrast=.12, saturation=.08)]
    ops += [transforms.ToTensor(), transforms.Normalize((.485, .456, .406), (.229, .224, .225))]
    return transforms.Compose(ops)

def load_image(path, image_size=384, train=False) -> torch.Tensor:
    with Image.open(path) as im:
        image = im.convert("RGB")
    return build_transform(image_size, train)(image)
