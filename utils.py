import torch
from torchvision.transforms import Normalize
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from models.dinov3.dinov3_vit import vit_large
from models.dinov3.dinov3_vit_3d import vit_large as vit_large_3d


def extract_model_state_dict(ckpt):
    """Model weights from a checkpoint: its 'ema' entry, else 'model', else the dict itself."""
    if not isinstance(ckpt, dict):
        raise ValueError("Unsupported checkpoint format: expected a dict")
    if 'ema' in ckpt and isinstance(ckpt['ema'], dict):
        return ckpt['ema']
    if 'model' in ckpt and isinstance(ckpt['model'], dict):
        return ckpt['model']
    if all(torch.is_tensor(v) for v in ckpt.values()):
        return ckpt
    raise ValueError("Unsupported checkpoint dict format")


def load_dinov3_weights(model, path, checkpoint_key="teacher"):
    state_dict = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint_key is not None and checkpoint_key in state_dict:
        state_dict = state_dict[checkpoint_key]
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    state_dict = {k.replace("backbone.", ""): v for k, v in state_dict.items()}
    msg = model.load_state_dict(state_dict, strict=False)
    print(f"Loaded DINOv3 weights from {path}: {len(msg.missing_keys)} missing, "
          f"{len(msg.unexpected_keys)} unexpected keys")
    if msg.missing_keys:
        print(f"  missing keys: {msg.missing_keys}")


def load_encoders(ckpt_path_2d, ckpt_path_3d, device, resolution=256):
    """The frozen REPA teachers: a 2D DINOv3 ViT-L/16 and its 3D (slice-group) variant."""
    encoder_2d = vit_large(img_size=resolution, patch_size=16)
    load_dinov3_weights(encoder_2d, ckpt_path_2d)
    encoder_2d.head = torch.nn.Identity()
    encoder_2d = encoder_2d.to(device).eval()

    encoder_3d = vit_large_3d(img_size=resolution, patch_size=16)
    load_dinov3_weights(encoder_3d, ckpt_path_3d)
    encoder_3d.head = torch.nn.Identity()
    encoder_3d = encoder_3d.to(device).eval()
    return encoder_2d, encoder_3d


def preprocess_raw_image(x):
    """[B, 3, H, W] in [0, 255] -> ImageNet-normalized input for the DINOv3 2D teacher."""
    x = x / 255.
    return Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)


def requires_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag
