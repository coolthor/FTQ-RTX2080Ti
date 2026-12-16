# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.
"""
Reference PyTorch inference layer backed by an FTQ blob.

A single CPU activation uses native GEMV. Batched and GPU calls lazily decode
and cache the logical FP32 matrix on the target device. Checkpoints save the
FTQ blob so both paths preserve the encoded weights across a reload.
Pass cache_decoded=False to free the FP32 matrix after each batched or GPU call.

Legacy checkpoints contain only padded INT8 weights, scales and optional
rotation signs. They use these stored buffers for every batch size. When
produced by a native build with overflow verification enabled, overflowing
INT8 grid rows use absmax requantization. The default build saturates them.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn

from . import FTQ_FLAG_ROT_IN_128, FTQ_FLAG_ROT_OUT_128, Tensor, _row_col_alignments
from .torch_encode import _fwht128_rows


class FTQLinear(nn.Module):
    """Reference PyTorch linear layer backed by an encoded `ftq.Tensor`."""

    def __init__(
        self,
        ftq_tensor: Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        device: Optional[Union[str, torch.device]] = None,
        cache_decoded: bool = True,
    ) -> None:
        super().__init__()
        self.ftq_tensor = Tensor.from_buffer(ftq_tensor.to_bytes())
        self.cache_decoded = cache_decoded
        self.out_features, self.in_features = ftq_tensor.shape
        self._set_layout(ftq_tensor)
        dev = torch.device(device) if device is not None else torch.device("cpu")
        self.register_buffer("_device", torch.empty(0, device=dev), persistent=False)
        self.register_buffer("_decoded_weight", None, persistent=False)
        # Only checkpoints predating blob serialization require these buffers.
        for name in ("w_q8_padded", "w_scales_padded", "signs_in", "signs_out"):
            self.register_buffer(name, None)

        if bias is not None:
            if bias.ndim != 1 or bias.shape[0] != self.out_features:
                raise ValueError(f"bias must have shape ({self.out_features},), got {tuple(bias.shape)}")
            self.register_buffer("bias", bias.detach().to(device=dev, dtype=torch.float32).clone())
        else:
            self.bias = None

    def _set_layout(self, tensor: Tensor) -> None:
        self.rot_in = bool(tensor.fmt.flags & FTQ_FLAG_ROT_IN_128)
        self.rot_out = bool(tensor.fmt.flags & FTQ_FLAG_ROT_OUT_128)
        r, c = _row_col_alignments(tensor.fmt)
        self.padded_out = (self.out_features + r - 1) // r * r
        self.padded_in = (self.in_features + c - 1) // c * c

    @classmethod
    def from_ftq_tensor(
        cls,
        ftq_tensor: Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        device: Optional[Union[str, torch.device]] = None,
        cache_decoded: bool = True,
    ) -> "FTQLinear":
        return cls(ftq_tensor, bias=bias, device=device, cache_decoded=cache_decoded)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        extra_key = prefix + "_extra_state"
        legacy = state_dict.get(extra_key) is None and prefix + "w_q8_padded" in state_dict
        if legacy:
            if ((prefix + "signs_in" in state_dict) != self.rot_in or
                    (prefix + "signs_out" in state_dict) != self.rot_out):
                error_msgs.append(f"{prefix}legacy FTQLinear rotation flags do not match the layer")
                return
            if prefix + "w_scales_padded" not in state_dict:
                error_msgs.append(f"{prefix}incomplete legacy FTQLinear checkpoint")
                return
            dev = self._device.device
            self.w_q8_padded = torch.empty((self.padded_out, self.padded_in), dtype=torch.int8, device=dev)
            self.w_scales_padded = torch.empty(self.padded_out, dtype=torch.float32, device=dev)
            if self.rot_in:
                self.signs_in = torch.empty(self.padded_in, dtype=torch.float32, device=dev)
            if self.rot_out:
                self.signs_out = torch.empty(self.padded_out, dtype=torch.float32, device=dev)
        elif state_dict.get(extra_key) is not None:
            self.w_q8_padded = self.w_scales_padded = self.signs_in = self.signs_out = None
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if legacy and extra_key not in state_dict:
            if extra_key in missing_keys:
                missing_keys.remove(extra_key)
            self.set_extra_state(None)

    def get_extra_state(self):
        if self.ftq_tensor is None:
            return None
        blob = np.frombuffer(self.ftq_tensor.to_bytes(), dtype=np.uint8).copy()
        return torch.from_numpy(blob)

    def set_extra_state(self, state) -> None:
        ftq_tensor = None
        if state is not None:
            if not isinstance(state, torch.Tensor) or state.dtype != torch.uint8 or state.ndim != 1:
                raise ValueError("FTQLinear extra state must contain a 1D uint8 blob")
            ftq_tensor = Tensor.from_buffer(state.detach().cpu().contiguous().numpy().tobytes())
            if ftq_tensor.shape != (self.out_features, self.in_features):
                raise ValueError(f"FTQLinear checkpoint has incompatible shape {ftq_tensor.shape}")
            self._set_layout(ftq_tensor)
        elif self.w_q8_padded is None:
            raise ValueError("legacy FTQLinear state requires padded weights")
        self.ftq_tensor = ftq_tensor
        self._decoded_weight = None

    def _apply(self, fn, recurse=True):
        # Recreate the lazy FP32 cache on the target device, including after dtype conversions.
        self._decoded_weight = None
        return super()._apply(fn, recurse=recurse)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected last dim {self.in_features}, got {x.shape[-1]}")
        orig_shape = x.shape[:-1]
        orig_dtype = x.dtype
        dev = self._device.device
        x2d = x.reshape(-1, self.in_features).to(device=dev, dtype=torch.float32)
        M = x2d.shape[0]

        if self.ftq_tensor is not None:
            if M == 1 and dev.type == "cpu":
                y_np = self.ftq_tensor.gemv(x2d[0].detach().contiguous().numpy())
                y = torch.from_numpy(y_np).unsqueeze(0)
            else:
                weight = self._decoded_weight
                if weight is None:
                    weight = torch.from_numpy(self.ftq_tensor.decode()).to(dev)
                    if self.cache_decoded:
                        self._decoded_weight = weight
                y = torch.matmul(x2d, weight.T)
        else:
            y = self._forward_legacy(x2d)
        if self.bias is not None:
            y = y + self.bias[None, :]
        return y.reshape(*orig_shape, self.out_features).to(dtype=orig_dtype)

    def _forward_legacy(self, x2d: torch.Tensor) -> torch.Tensor:
        dev = x2d.device
        M = x2d.shape[0]

        # Pad input activations to padded_in and apply forward input FWHT-128: R_in x = H_128 diag(s_in) x
        if self.padded_in != self.in_features:
            x_pad = torch.zeros((M, self.padded_in), dtype=torch.float32, device=dev)
            x_pad[:, : self.in_features] = x2d
        else:
            x_pad = x2d
        if self.signs_in is not None:
            x_pad = _fwht128_rows(x_pad, self.signs_in)

        # Stored-domain GEMM against full [padded_out, padded_in] weights
        # For CUDA W8A8 integer Tensor Cores, x_pad can be dynamically quantized per-token to int8
        # and multiplied with w_q8_padded via torch._int_mm, then scaled before inverse FWHT_out.
        w_f32 = self.w_q8_padded.to(torch.float32)
        y_pad = torch.matmul(x_pad, w_f32.T) * self.w_scales_padded[None, :]

        # Output inverse FWHT-128: R_out^T y' = diag(s_out) H_128 y'
        if self.signs_out is not None:
            # H_128 without pre-sign, then post-sign multiply by signs_out
            ones = torch.ones((self.padded_out,), dtype=torch.float32, device=dev)
            y_pad = _fwht128_rows(y_pad, ones) * self.signs_out[None, :]

        return y_pad[:, : self.out_features]
