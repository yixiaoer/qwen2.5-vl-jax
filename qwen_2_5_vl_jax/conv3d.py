from typing import Any, NamedTuple

import jax
from jax import Array, lax
import jax.numpy as jnp
import jax.random as jrand
import torch
from torch.nn.modules.conv import Conv3d
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

# from qwen2_5_vl_jax.array_conversion import jax2pt, pt2jax
from .array_conversion import jax2pt, pt2jax

class Conv3dParams(NamedTuple):
    weight: Array
    strides: tuple[Any]
    dilation: tuple[Any]
    group: int
    pad_mode: str

def convert_conv3d_params(conv3d: Conv3dParams) -> Conv3dParams:
    return Conv3dParams(
            pt2jax(conv3d.weight.data),
            conv3d.stride,
            conv3d.dilation,
            conv3d.groups,
            conv3d.padding_mode,
    )

def forward_conv3d(params: Conv3dParams, input_: Array) -> Array:
    weight, strides, dilation, groups, pad_mode = params

    if pad_mode != 'zeros':
        raise NotImplementedError

    out = lax.conv_general_dilated(
        lhs=input_,
        rhs=weight,
        window_strides=strides,
        padding='VALID',
        lhs_dilation=None,
        rhs_dilation=dilation,
        dimension_numbers=('NCDHW', 'OIDHW', 'NCDHW'),
        feature_group_count=groups,
    )
    return out

def test_forward_conv3d(model: Qwen2_5_VLForConditionalGeneration):
    conv3_pt = model.model.visual.patch_embed.proj
    n = 1000
    channels = 3
    b = 28
    c = 31

    key = jrand.key(42)
    key, subkey = jrand.split(key)
    x = jrand.normal(subkey, (n, channels, b, c, c))
    x_pt = jax2pt(x)
    out_pt = conv3_pt(x_pt)

    params = convert_conv3d_params(conv3_pt)
    out = forward_conv3d(params, x)

    assert jnp.allclose(out, pt2jax(out_pt), atol=1e-5)
