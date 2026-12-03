# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math
from typing import Callable, Tuple, Union

from torch import Tensor, nn


def make_2tuple(x):
    if isinstance(x, tuple):
        assert len(x) == 2
        return x

    assert isinstance(x, int)
    return (x, x)

def make_2tuple_3d(x):
    if isinstance(x, tuple):
        assert len(x) == 3
        return x

    assert isinstance(x, int)
    return (x, x, x)


class PatchEmbed(nn.Module):
    """
    2D image to patch embedding: (B,C,H,W) -> (B,N,D)

    Args:
        img_size: Image size.
        patch_size: Patch token size.
        in_chans: Number of input image channels.
        embed_dim: Number of linear projection output channels.
        norm_layer: Normalization layer.
    """

    def __init__(
        self,
        img_size: Union[int, Tuple[int, int]] = 224,
        patch_size: Union[int, Tuple[int, int]] = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer: Callable | None = None,
        flatten_embedding: bool = True,
    ) -> None:
        super().__init__()

        image_HW = make_2tuple(img_size)
        patch_HW = make_2tuple(patch_size)
        patch_grid_size = (
            image_HW[0] // patch_HW[0],
            image_HW[1] // patch_HW[1],
        )

        self.img_size = image_HW
        self.patch_size = patch_HW
        self.patches_resolution = patch_grid_size
        self.num_patches = patch_grid_size[0] * patch_grid_size[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.flatten_embedding = flatten_embedding

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_HW, stride=patch_HW)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        _, _, H, W = x.shape
        # patch_H, patch_W = self.patch_size
        # assert H % patch_H == 0, f"Input image height {H} is not a multiple of patch height {patch_H}"
        # assert W % patch_W == 0, f"Input image width {W} is not a multiple of patch width: {patch_W}"

        x = self.proj(x)  # B C H W
        H, W = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)  # B HW C
        x = self.norm(x)
        if not self.flatten_embedding:
            x = x.reshape(-1, H, W, self.embed_dim)  # B H W C
        return x

    def flops(self) -> float:
        Ho, Wo = self.patches_resolution
        flops = Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1])
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops

    def reset_parameters(self):
        k = 1 / (self.in_chans * (self.patch_size[0] ** 2))
        nn.init.uniform_(self.proj.weight, -math.sqrt(k), math.sqrt(k))
        if self.proj.bias is not None:
            nn.init.uniform_(self.proj.bias, -math.sqrt(k), math.sqrt(k))

class PatchEmbed3D(PatchEmbed):
    """
    3D image to patch embedding: (B,C,D,H,W) -> (B,N,D)

    Args:
        img_size: Image size = (D, H, W)
        patch_size: Patch token size = (D, H, W)
        in_chans: Number of input image channels.
        embed_dim: Number of linear projection output channels.
        norm_layer: Normalization layer.
    """

    def __init__(
        self,
        img_size: Union[int, Tuple[int, int, int]] = 224,
        patch_size: Union[int, Tuple[int, int]] = 16,
        frame_patch_size: int = 3,
        embed_dim: int = 768,
        norm_layer: Callable | None = None,
        flatten_embedding: bool = True,
    ) -> None:
        
        img_size = make_2tuple_3d(img_size)
        self.depth = img_size[0]
        H, W = img_size[1], img_size[2]
        patch_size = make_2tuple(patch_size)
        self.frame_patch_size = frame_patch_size
    
        super().__init__(
            img_size=(H, W),
            patch_size=patch_size,
            in_chans=frame_patch_size,
            embed_dim=embed_dim,
            norm_layer=norm_layer,
            flatten_embedding=flatten_embedding,
        )
    
    def forward(self, x: Tensor) -> Tensor:
        B, C, D, H, W = x.shape
        # patch_D, patch_H, patch_W = self.frame_patch_size, self.patch_size[0], self.patch_size[1]
        # assert D % patch_D == 0, f"Input image depth {D} is not a multiple of patch depth {patch_D}"
        # assert H % patch_H == 0, f"Input image height {H} is not a multiple of patch height {patch_H}"
        # assert W % patch_W == 0, f"Input image width {W} is not a multiple of patch width: {patch_W}"

        if C != 1:
            raise NotImplementedError("Only support single-channel 3D input")
        
        if D % self.frame_patch_size != 0: 
            raise NotImplementedError(f"Only support image depth as a multiple of frame patch size. Depth was {D} and frame patch size was {self.frame_patch_size}")
        
        x = x.squeeze(1) # B D H W
        x = x.reshape(B * D//self.frame_patch_size, self.frame_patch_size, H, W).contiguous()  # B*D/3 3 H W
        return super().forward(x)  # B*D/3 N C



def unpatchify(x: Tensor, patch_size: Tuple[int, int], img_size: Tuple[int, int], in_chans: int) -> Tensor:
    """
    x: (B, N, D)
    img_size: (H, W)
    patch_size: (pH, pW)
    return: (B, D, H, W)
    """
    pH, pW = patch_size
    H, W = img_size
    B, N, D = x.shape
    h, w = H // pH, W // pW
    assert N == h * w
    assert D == in_chans * pH * pW

    x = x.transpose(1, 2).contiguous()
    x = x.reshape(B, in_chans, pH, pW, h, w).contiguous()
    x = x.permute(0, 1, 4, 2, 5, 3).contiguous()
    x = x.reshape(B, in_chans, H, W).contiguous()
    return x

def unpatchify3D(x: Tensor, frame_patch_size: int, patch_size: Tuple[int, int], img_size: Tuple[int, int, int]) -> Tensor:
    """
    x: (B, N, D)
    img_size: (D, H, W)
    patch_size: (pH, pW)
    return: (B, D, H, W)
    """
    x = unpatchify(x, patch_size, img_size[1:], frame_patch_size).contiguous()  # B C H W
    B2D, C, H, W = x.shape
    D = img_size[0]
    assert C == frame_patch_size
    x = x.reshape(B2D // (D // frame_patch_size), D, H, W).contiguous()  # B H W
    return x.unsqueeze(1)  # B 1 D H W
