from typing import Any, NamedTuple

import jax
from jax import Array
import jax.numpy as jnp
import jax.random as jrand
import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionPatchEmbed, Qwen2_5_VLForConditionalGeneration

# from qwen2_5_vl_jax.array_conversion import jax2pt, pt2jax
from .array_conversion import jax2pt, pt2jax
# from qwen2_5_vl_jax.conv3d import Conv3dParams, convert_conv3d_params, forward_conv3d
from .conv3d import Conv3dParams, convert_conv3d_params, forward_conv3d

class PatchEmbedParams(NamedTuple):
    embed_dim: int
    in_channels: int
    patch_size: int
    temporal_patch_size: int

    conv3: Conv3dParams

def convert_patch_embed_params(patch_embed: Qwen2_5_VisionPatchEmbed) -> PatchEmbedParams:
    return PatchEmbedParams(
        patch_embed.embed_dim,
        patch_embed.in_channels,
        patch_embed.patch_size,
        patch_embed.temporal_patch_size,
        convert_conv3d_params(patch_embed.proj)
    )

def forward_patch_embed(params: PatchEmbedParams, input_: Array) -> Array:
    embed_dim, in_channels, patch_size, temporal_patch_size, conv3d_params = params
    input_ = jnp.reshape(input_, (-1, in_channels, temporal_patch_size, patch_size, patch_size))
    out = forward_conv3d(conv3d_params, input_)
    return out.reshape(-1, embed_dim)

def test_forward_patch_embed(model: Qwen2_5_VLForConditionalGeneration):
    patch_embed = model.model.visual.patch_embed
    n = 1000
    a = 2
    b = 14
    channels = 3

    key = jrand.key(42)
    key, subkey = jrand.split(key)
    x = jrand.normal(subkey, (n, channels * a * b * b))
    x_pt = jax2pt(x)
    out_pt = patch_embed(x_pt)

    params = convert_patch_embed_params(patch_embed)
    out = forward_patch_embed(params, x)

    assert jnp.allclose(out, pt2jax(out_pt), atol=1e-5)
