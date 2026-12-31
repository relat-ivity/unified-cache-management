import logging
import math
import os
import struct
import time
from collections import OrderedDict, defaultdict
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass, field, replace
from functools import wraps
from inspect import signature
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar
from uuid import uuid4

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorRole,
)
from vllm.forward_context import ForwardContext
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)

from ucm.integration.vllm.device import create_device
from ucm.integration.vllm.hla_connector import (
    HLARequestDispatchMeta,
    HLARequestMeta,
    UCMHybridLinearAttentionConnector,
    block_size_from_kv_cache_spec,
    extend_non_null,
    layer_name_to_kv_cache_spec,
)
from ucm.integration.vllm.request_hasher import (
    RequestHasher,
    _request_has_extra_hash_semantics,
)
from ucm.integration.vllm.ucm_connector import (
    UCMDirectConnector,
    UCMWorkerMetadata,
    _record_counter,
    _use_ucm_connector_cpu_affinity,
)
from ucm.logger import init_logger
from ucm.shared.metrics import ucmmetrics

if TYPE_CHECKING:
    from vllm.v1.request import Request

logger = init_logger(__name__)

MIN_CHUNK_LEN = 512
MAX_CLUSTER_NUM = 100000
KVB_CACHE_FORMAT = b"UCM_KVB_ALL_V091_FP32_CHECKPOINTS"
KVB_BETA_CACHE_FORMAT = b"UCM_KVB_ALL_V091_FP32_BETA_LOG_DECAY_V1"
END_PREFIX_FORMAT = b"UCM_KVB_END_PREFIX_V1"
END_PREFIX_COMMIT = struct.Struct(f"!{len(END_PREFIX_FORMAT)}sQ16s")
END_PREFIX_LOAD_ADMISSION = 1
# Older mixed decode/prefill requests could publish an invalid cut checkpoint.
KVB_RECOMPUTE_CHECKPOINT = b"UCM_KVB_RECOMPUTE_CHECKPOINT_V2"
KVB_RECOMPUTE_POLICY = b"UCM_KVB_RECOMPUTE_PER_SOURCE_BLOCK_V4"
DEFAULT_KVB_RECOMPUTE_TOKENS = 64
KVB_GDN_TILE_SIZE = 64
DEFAULT_KVB_REUSE_BLOCK_SIZE = 512
KVB_PHYSICAL_BLOCK_SIZE = 1536
LEGACY_KVB_RECOMPUTE_TOKENS = 128
KVB_LOGICAL_FORMAT = b"UCM_KVB_LOGICAL_V1"


def validate_kvb_recompute_tokens(value):
    if type(value) is not int or value < 0:
        raise ValueError("kvb_recompute_tokens must be a non-negative integer")
    return value


def adaptive_head_policy(config, size, head):
    """Zero (or an omitted ratio) preserves fixed heads and their cache namespace."""
    ratio = config.get("kvb_adaptive_recompute_ratio", 0)
    if type(ratio) not in (int, float) or not 0 <= ratio <= 1:
        raise ValueError("kvb_adaptive_recompute_ratio must be a number in [0, 1]")
    if not ratio:
        return 0.0, (head,)
    tile = KVB_GDN_TILE_SIZE
    if type(size) is not int or size <= 0 or size % tile:
        raise ValueError(f"Adaptive KVB block size must be a positive multiple of {tile}")
    return float(ratio), tuple(range(0, size + 1, tile))


def allocate_chunk_heads(scores, cuts, budget):
    """Spend whole GDN tiles within one chunk, including zero and full heads."""
    if not scores:
        return []
    tile = KVB_GDN_TILE_SIZE
    count = len(scores)
    capacity = min(budget // tile, count * (len(cuts) - 1))
    heads = [0] * count
    known = [i for i, row in enumerate(scores) if row is not None]
    # Reserve a proportional share for unscored blocks, distributed evenly.
    unknown = [i for i, row in enumerate(scores) if row is None]
    reserved = capacity * len(unknown) // count
    if unknown:
        base, extra = divmod(reserved, len(unknown))
        for j, i in enumerate(unknown):
            heads[i] = (base + int(j < extra)) * tile
    if not known:
        return heads
    remaining = capacity - reserved
    # Prefix D is non-increasing. Equal-cost tiles can be ranked directly.
    # Clamp roundoff and prefer earlier tile indices on ties to keep prefixes.
    gains = np.diff([scores[i] for i in known], axis=1, prepend=0.0)
    np.minimum.accumulate(gains, axis=1, out=gains)
    best = np.argsort(-gains.T.ravel(), kind="stable")[:remaining]
    for i, n in zip(known, np.bincount(best % len(known), minlength=len(known))):
        heads[i] = int(n) * tile
    return heads


def prefix_d_gains(shards, cuts):
    """Exact linearly interpolated P90 over all GDN layers and TP heads.

    Each rank need only retain the upper tail of prefix log-D for each token.
    Interpolate in D space, then integrate tokens (base, cut].
    """
    total = sum(count for count, _ in shards)
    upper, remainder = divmod(total - 1, 10)  # descending order
    data = np.concatenate([values for _, values in shards], axis=-1)
    indices = [upper, upper + int(bool(remainder))]
    pair = np.exp(-np.partition(-data, indices, axis=-1)[..., indices])
    curve = pair[..., 0] + (pair[..., 1] - pair[..., 0]) * (remainder / 10)
    sums = np.cumsum(curve, axis=-1, dtype=np.float64)
    return sums[..., [c - cuts[0] - 1 for c in cuts[1:]]]


def kvb_reuse_size(physical, requested, head, *, adaptive=False):
    """Keep physical-only mode for disabled recomputation and other layouts."""
    if requested is None:
        requested = DEFAULT_KVB_REUSE_BLOCK_SIZE if (
            physical == KVB_PHYSICAL_BLOCK_SIZE and (adaptive or head == DEFAULT_KVB_RECOMPUTE_TOKENS)
        ) else physical
    if type(requested) is not int or requested <= 0 or physical % requested:
        raise ValueError("kvb_reuse_block_size must be a positive divisor of the physical block size")
    if (not adaptive and not head) or requested == physical:
        return physical
    if adaptive:
        return requested  # adaptive_head_policy validates tile alignment
    if requested % KVB_GDN_TILE_SIZE or not KVB_GDN_TILE_SIZE <= head <= requested - KVB_GDN_TILE_SIZE:
        raise ValueError("Logical KVB blocks require 64-token alignment and at least 64 tokens on each side of the cut")
    return requested


def full_source_block_range(start, length, block_size):
    """Return the token range covered by complete source blocks in a chunk."""
    first = start + (-start) % block_size
    last = (start + length) // block_size * block_size
    return first, max(first, last)


@dataclass(frozen=True)
class EndPrefix:
    tokens: int
    key: bytes


@dataclass
class _KVBWrite:
    """One in-flight dump owns [first, stop) in the registered staging pool."""
    first: int
    stop: int
    requests: set[str]
    keys: set[bytes]  # unscoped keys used to detect dependencies on every TP rank
    task: object | None = None
    event: int = 0
    end: EndPrefix | None = None
    attempt: bytes = b""


class _KVBStageTiming:
    """One prefill dispatch. Share event boundaries and never wait for a timestamp."""

    STAGES = ("load", "denoise", "rope", "gdn_pack", "gdn_core", "fa_pack", "fa_core", "fa_proj", "save", "prefix_io")
    MAX_POOL = 1024
    MAX_OPERATOR_POOL = 2048

    def __init__(self, device, requests, totals, pool, *, operators=False):
        self.device = device
        self.requests = frozenset(requests)
        self.batch = self.requests
        self.totals = totals
        self.pool = pool
        self.events = []
        self.spans = []
        self.stage = None
        self.stage_start = None
        self.operator = None
        self.operator_start = None
        self.operators = operators
        self.owners = ()
        self.failed = False

    def add(self, stage, owners, ms):
        # A fused operation is observed by every participating request. Never
        # divide by batch size or charge it to a request outside that batch.
        for rid in owners:
            if rid in self.requests:
                row = self.totals.setdefault(rid, {})
                row[stage] = row.get(stage, 0.0) + ms
                if stage.startswith("op_"):
                    key = stage + "_calls"
                    row[key] = row.get(key, 0) + 1
                if len(owners) > 1:
                    row["shared"] = True

    def begin(self, stage, rid=None):
        self.switch(stage, self.batch if rid is None else (rid,))

    def _record(self):
        if not self.failed:
            try:
                if self.pool:
                    event = self.pool.pop()
                    event.record()
                else:
                    event = self.device.record_timing_event()
                self.events.append(event)
            except Exception:
                # Profiling is optional. Do not fall back to a blocking clock.
                self.failed = True
        return len(self.events) - 1

    @property
    def op(self):
        return self._operator_boundary if self.operators else None

    def _operator_boundary(self, name=None, *, at=None):
        """Record a nested operator span without splitting its parent stage."""
        if self.stage is None or (self.operator is None and name is None):
            return
        boundary = self._record() if at is None else at
        if self.operator is not None:
            self.spans.append((self.operator, self.owners, self.operator_start, boundary))
        self.operator = "op_" + name if name else None
        self.operator_start = boundary

    def switch(self, stage=None, owners=None):
        """Close the previous interval, optionally starting another at the same event."""
        if self.stage is None and stage is None:
            return
        boundary = self._record()
        if self.operator is not None:
            self._operator_boundary(at=boundary)
        if self.stage is not None:
            self.spans.append((self.stage, self.owners, self.stage_start, boundary))
        self.stage = stage
        self.stage_start = boundary
        if owners is not None:
            self.owners = owners

    def collect(self):
        # Called only after the connector's existing cleanup barrier. Do not
        # record a new event here, even if a forward exited unexpectedly.
        if self.operator is not None:
            self.add(self.operator, self.owners, float("nan"))
            self.operator = None
        if self.stage is not None:
            self.add(self.stage, self.owners, float("nan"))
        ready = []
        for event in self.events:
            try:
                ready.append(bool(event.query()))
            except Exception:
                ready.append(False)
        for stage, owners, start, end in self.spans:
            ms = float("nan")
            if not self.failed and ready[start] and ready[end]:
                try:
                    ms = self.device.elapsed_time_ms(self.events[start], self.events[end])
                except Exception:
                    pass
            self.add(stage, owners, ms)
        pool_limit = self.MAX_OPERATOR_POOL if self.operators else self.MAX_POOL
        for event, done in zip(self.events, ready):
            if done and len(self.pool) < pool_limit:
                self.pool.append(event)
        self.events.clear()
        self.spans.clear()
        self.stage = None

    @classmethod
    def summary(cls, row):
        # Missing hooks on older workers must not look like zero compute time.
        row = {"fa_core": float("nan"), "fa_proj": float("nan"), **row}
        fields = " ".join(f"{stage}_ms={row.get(stage, 0.0):.2f}" for stage in cls.STAGES)
        fields += f" fa_compute_ms={row['fa_core'] + row['fa_proj']:.2f}"
        for name in sorted(k for k in row if k.startswith("op_") and not k.endswith("_calls")):
            fields += f" {name}_ms={row[name]:.3f} {name}_calls={row[name + '_calls']}"
        return f" {fields} shared_batch={int(row.get('shared', False))}"


def end_prefixes(tokens, block_size, end_ids, hasher, namespace):
    """Derive END keys from target tokens, independently of block availability."""
    parent = namespace
    for start in range(0, len(tokens), block_size):
        block = tuple(tokens[start : start + block_size])
        for offset, token in enumerate(block, 1):
            if token in end_ids:
                yield EndPrefix(
                    start + offset,
                    hasher((END_PREFIX_FORMAT, parent, offset, block[:offset])),
                )
        parent = hasher((parent, block))


def install_end_prefix_recovery():
    """Release the private block table before retrying a failed snapshot load."""
    from vllm.v1.core.sched.scheduler import Scheduler

    original = Scheduler._update_waiting_for_remote_kv
    if not getattr(original, "_ucm_end_prefix_recovery", False):
        @wraps(original)
        def update_waiting(self, request):
            if getattr(request, "_ucm_end_prefix_load_failed", False):
                request.num_computed_tokens = 0
                request.num_external_computed_tokens = 0
                self.failed_recving_kv_req_ids.add(request.request_id)
                request._ucm_end_prefix_load_failed = False
            return original(self, request)

        update_waiting._ucm_end_prefix_recovery = True
        Scheduler._update_waiting_for_remote_kv = update_waiting

    original_split = getattr(Scheduler, "_mamba_block_aligned_split", None)
    if original_split is None or getattr(original_split, "_ucm_end_prefix_split", False):
        return

    @wraps(original_split)
    def split(self, request, num_new_tokens, *args, **kwargs):
        if getattr(request, "_ucm_end_prefix_pending", None) is not None and num_new_tokens == 0:
            # The scheduler rejects a zero result before admitting async loads.
            # The private allocator restores zero compute tokens; the scheduler
            # then queues WAITING_FOR_REMOTE_KVS without scheduling a forward.
            return END_PREFIX_LOAD_ADMISSION
        if getattr(request, "_ucm_end_prefix_resumed", False):
            return num_new_tokens
        return original_split(self, request, num_new_tokens, *args, **kwargs)

    split._ucm_end_prefix_split = True
    Scheduler._mamba_block_aligned_split = split


def make_end_prefix_private_allocation(original):
    """A complete snapshot owns its FA pages, including any local PC prefix."""
    call_signature = signature(original)

    @wraps(original)
    def allocate(self, request, *args, **kwargs):
        point = getattr(request, "_ucm_end_prefix_pending", None)
        if point is None:
            return original(self, request, *args, **kwargs)
        call = call_signature.bind(self, request, *args, **kwargs)
        call.arguments.update(
            num_new_computed_tokens=0,
            new_computed_blocks=self.empty_kv_cache_blocks,
            num_external_computed_tokens=point.tokens,
        )
        if "delay_cache_blocks" in call_signature.parameters:
            call.arguments["delay_cache_blocks"] = True
            call.arguments["num_new_tokens"] = 0
        result = original(*call.args, **call.kwargs)
        if result is None or result is False:
            request._ucm_end_prefix_pending = None
            request._ucm_end_prefix_rejected_key = point.key
            logger.debug(
                "KVB END fallback request=%s reason=private_page_capacity",
                request.request_id,
            )
        return result

    allocate._ucm_end_prefix_private_allocation = True
    return allocate


def install_end_prefix_private_allocation():
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    for name in ("allocate_slots", "can_fit_full_sequence"):
        original = getattr(KVCacheManager, name, None)
        if original is not None and not getattr(
            original, "_ucm_end_prefix_private_allocation", False
        ):
            setattr(KVCacheManager, name, make_end_prefix_private_allocation(original))


def limit_kvb_cache_writes(request, prefix_tokens):
    """Keep the safe prefix limit across retries and preemption."""
    previous = getattr(request, "_ucm_kvb_cache_write_limit", None)
    limit = prefix_tokens if previous is None else min(previous, prefix_tokens)
    request._ucm_kvb_cache_write_limit = limit
    return limit


def install_kvb_cache_write_policy():
    """Limit PC registration in every cache group while retaining live blocks."""
    from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager

    original = SingleTypeKVCacheManager.cache_blocks
    if getattr(original, "_ucm_kvb_cache_write_policy", False):
        return

    @wraps(original)
    def cache_blocks(self, request, num_tokens):
        limit = getattr(request, "_ucm_kvb_cache_write_limit", None)
        if limit is not None:
            num_tokens = min(num_tokens, limit)
        return original(self, request, num_tokens)

    cache_blocks._ucm_kvb_cache_write_policy = True
    SingleTypeKVCacheManager.cache_blocks = cache_blocks


def _kvb_layer_batches(rows, max_elements):
    """Group consecutive compatible layers and cap each packed operand."""
    start = 0
    signature = None
    width = 1
    for i, row in enumerate(rows):
        layout = tuple((x.shape, x.dtype, x.device) if x is not None else None for x in row)
        if layout != signature or i - start >= width:
            if i:
                yield rows[start:i]
            signature = layout
            start = i
            largest = max(x.numel() for x in row if x is not None)
            width = max(1, max_elements // max(1, largest))
    if rows:
        yield rows[start:]


class RotaryEmbedding3D:
    """沿用原 KVB 的半维拆分 RoPE，对历史 K 做相对位置旋转。"""

    # Up to 8 MiB per packed FP32 operand. Larger single layers run as-is.
    _BATCH_ELEMENTS = 2 * 1024 * 1024

    @classmethod
    def from_config(cls, config, head_dim, max_position, device="cpu"):
        """读取实际文本 RoPE 参数；Qwen3.5 将参数保存在 rope_parameters。"""
        parameters = getattr(config, "rope_parameters", None) or {}
        if not isinstance(parameters, dict):
            raise TypeError("KVB requires a single text rope_parameters dictionary")
        scaling = getattr(config, "rope_scaling", None) or {}
        if not isinstance(scaling, dict):
            raise TypeError("KVB requires a rope_scaling dictionary")
        rope_type = parameters.get(
            "rope_type", scaling.get("rope_type", scaling.get("type", "default"))
        )
        if rope_type not in ("default", "mrope"):
            raise ValueError(
                f"KVB relative text RoPE does not support rope_type={rope_type!r}"
            )
        factor = parameters.get(
            "partial_rotary_factor", getattr(config, "partial_rotary_factor", 1.0)
        )
        if not 0 < factor <= 1:
            raise ValueError("KVB partial_rotary_factor must be in (0, 1]")
        return cls(
            head_dim=int(head_dim * factor),
            max_position=getattr(config, "max_position_embeddings", max_position),
            base=parameters.get("rope_theta", getattr(config, "rope_theta", 1000000.0)),
            device=device,
            dtype=torch.float32,
        )

    def __init__(
        self,
        head_dim: int,
        max_position: int,
        base: float = 10000.0,
        dtype: torch.dtype = torch.float32,
        device="cpu",
        *,
        use_yarn: bool = False,
        scaling_factor: float = 1.0,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        extrapolation_factor: float = 1.0,
    ):
        """校验旋转参数并初始化相位缓存，head_dim 可小于完整 head 维度。"""
        if head_dim <= 0 or head_dim % 2:
            raise ValueError("RoPE rotary dimension must be positive and even")
        if max_position <= 0 or base <= 1 or scaling_factor <= 0:
            raise ValueError("invalid RoPE position, base or scaling factor")
        if beta_fast <= 0 or beta_slow <= 0:
            raise ValueError("YaRN beta values must be positive")
        self.head_dim = head_dim
        self.max_position = max_position
        self.base = base
        self.dtype = dtype
        self.device = torch.device(device)
        self.use_yarn = use_yarn
        self.scaling_factor = scaling_factor
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.extrapolation_factor = extrapolation_factor
        self._build_cache()

    def _yarn_linear_ramp_mask(self, min_v: float, max_v: float, d: int):
        """生成 YaRN 插值与外推频率之间的线性过渡权重。"""
        if min_v == max_v:
            max_v += 0.001
        linear_func = (
            torch.arange(d, dtype=torch.float32, device=self.device) - min_v
        ) / (max_v - min_v)
        return torch.clamp(linear_func, 0, 1)

    def _compute_inv_freq(self):
        """计算 RoPE 逆频率，启用 YaRN 时混合插值与外推频率。"""
        pos_freqs = self.base ** (
            torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=self.device)
            / self.head_dim
        )
        inv_freq_standard = 1.0 / pos_freqs
        if not self.use_yarn:
            return inv_freq_standard
        inv_freq_extrapolation = inv_freq_standard
        inv_freq_interpolation = 1.0 / (self.scaling_factor * pos_freqs)
        low = math.floor(
            self.head_dim
            * math.log(self.max_position / (self.beta_fast * 2 * math.pi))
            / (2 * math.log(self.base))
        )
        high = math.ceil(
            self.head_dim
            * math.log(self.max_position / (self.beta_slow * 2 * math.pi))
            / (2 * math.log(self.base))
        )
        low, high = max(low, 0), max(high, 0)
        inv_freq_mask = (
            1 - self._yarn_linear_ramp_mask(low, high, self.head_dim // 2)
        ) * self.extrapolation_factor
        return (
            inv_freq_interpolation * (1 - inv_freq_mask)
            + inv_freq_extrapolation * inv_freq_mask
        )

    def _build_cache(self, cache_len=None):
        """按相对位置生成 cos/sin 缓存，供历史 K 的位置修正使用。"""
        inv_freq = self._compute_inv_freq()
        if cache_len is None:
            cache_len = (
                int(self.max_position * self.scaling_factor) + 256
                if self.use_yarn
                else self.max_position + 1
            )
        t = torch.arange(cache_len, dtype=torch.float32, device=self.device)
        freqs = torch.outer(t, inv_freq)
        # 相对位置修正只使用相位，不对已旋转的 K 再次应用 mscale。
        self.cos_sin_cached = torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(
            self.dtype
        )

    def _get_cos_sin(self, delta_positions):
        """查询相对位置的 cos/sin，并通过 sin 符号支持负向位移。"""
        if self.cos_sin_cached.device != delta_positions.device:
            self.device = delta_positions.device
            self.cos_sin_cached = self.cos_sin_cached.to(self.device)
        abs_positions = delta_positions.abs()
        if abs_positions.numel():
            required = int(abs_positions.max()) + 1
            if required > len(self.cos_sin_cached):
                # 仅扩展相位缓存，保留 YaRN 原始上下文长度和频率参数。
                self._build_cache(required)
        cos_sin = self.cos_sin_cached[abs_positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        sign = (delta_positions >= 0).to(cos.dtype) * 2 - 1
        # cos 对正负位移相同，sin 根据位移方向调整符号。
        sin = sin * sign.unsqueeze(-1)
        return cos.unsqueeze(-2), sin.unsqueeze(-2)

    def shift(self, key, delta_positions):
        """按 token 位置差旋转 K，key 形状为 [..., heads, dim]。"""
        if delta_positions.dtype not in (torch.int32, torch.int64):
            raise TypeError("RoPE relative positions must be integer tensors")
        delta_positions = delta_positions.to(device=key.device, dtype=torch.long)
        return self.apply_phase(key, *self._get_cos_sin(delta_positions))

    def constant_phase(self, shift, device):
        """Use the signed host offset for all tokens and layers in a KVB span."""
        if self.cos_sin_cached.device != device:
            self.device = device
            self.cos_sin_cached = self.cos_sin_cached.to(device)
        index = abs(shift)
        if index >= len(self.cos_sin_cached):
            self._build_cache(index + 1)
        cos, sin = self.cos_sin_cached[index].float().chunk(2, dim=-1)
        return cos, -sin if shift < 0 else sin

    def apply_phase(self, key, cos, sin):
        if self.head_dim > key.shape[-1]:
            raise ValueError("rotary dimension exceeds key head dimension")
        orig_dtype = key.dtype
        key_f32 = key[..., : self.head_dim].float()
        cos, sin = cos.float(), sin.float()
        x1, x2 = key_f32.chunk(2, dim=-1)
        o1 = x1 * cos - x2 * sin
        o2 = x1 * sin + x2 * cos
        output = torch.cat((o1, o2), dim=-1).to(orig_dtype)
        if self.head_dim == key.shape[-1]:
            return output
        # 仅修正 head 的旋转部分，其余维度保持原值。
        return torch.cat((output, key[..., self.head_dim :]), dim=-1)

    def shift_layers(self, tensors, shift):
        """Rotate one span across compatible layers. A zero shift only copies."""
        # Both K and V must outlive reuse of the staging slots, even for zero shift.
        result = []
        phase = None
        for batch in _kvb_layer_batches([(t,) for t in tensors], self._BATCH_ELEMENTS):
            first = batch[0][0]
            if shift and (phase is None or phase[0].device != first.device):
                phase = self.constant_phase(shift, first.device)
            if len(batch) == 1:
                result.append(self.apply_phase(first, *phase) if shift else first.clone())
                continue
            packed = torch.stack([t for (t,) in batch])
            if shift:
                packed = self.apply_phase(packed, *phase)
            result.extend(packed.unbind(0))
        return result


class SingleVllmConfig:
    """按 VllmConfig 实例缓存 chunk 的结束标记和补齐配置。"""

    _instances: ClassVar[dict[int, "SingleVllmConfig"]] = {}

    def __new__(cls, vllm_config):
        """同一个配置对象复用同一个补齐配置实例。"""
        key = id(vllm_config)
        if key not in cls._instances:
            cls._instances[key] = super().__new__(cls)
        return cls._instances[key]

    def __init__(self, vllm_config):
        """首次使用时读取补齐配置，后续初始化调用直接返回。"""
        if getattr(self, "_initialized", False):
            return
        from ucm.utils import Config

        self.vllm_config = vllm_config
        launch_config = Config(vllm_config.kv_transfer_config).get_config()
        self.padding_config = launch_config.get("padding_config")
        padding = self.padding_config or {}
        self.chunk_end_token_id = padding.get("chunk_end_token_id", -1)
        self.chunk_pad_token_id = padding.get("chunk_pad_token_id")
        self._initialized = True


def is_token_in_chunk_end(token_id: int, chunk_end_token_id) -> bool:
    """判断 token 是否为 chunk 结束标记，支持单个或多个结束 ID。"""
    if isinstance(chunk_end_token_id, (list, tuple, set)):
        return token_id in chunk_end_token_id
    return chunk_end_token_id is not None and token_id == chunk_end_token_id


def pad_rag_chunks(token_ids: list[int], block_size: int, pad_id: int | None):
    """在 END token 前插入 pad，使已结束 chunk 的长度对齐 block。"""
    if not token_ids or pad_id is None:
        return token_ids
    if block_size <= 0:
        raise ValueError("KVB padding block_size must be positive")
    remainder = len(token_ids) % block_size
    if remainder == 0:
        return token_ids
    pad_len = block_size - remainder
    # 保留 END 为列表切片，pad 插在 END 前面。
    return token_ids[:-1] + [pad_id] * pad_len + token_ids[-1:]


def kvb_replace_padding(prompt_token_ids: list[int], vllm_config: "VllmConfig"):
    """在构造请求和 hash 前补齐已结束 chunk，重复调用不会重复补齐。"""
    padding_config = SingleVllmConfig(vllm_config)
    if not padding_config.padding_config or padding_config.chunk_pad_token_id is None:
        return prompt_token_ids
    block_size = vllm_config.cache_config.block_size
    start = 0
    chunks = []
    for end, token in enumerate(prompt_token_ids):
        if is_token_in_chunk_end(token, padding_config.chunk_end_token_id):
            chunks.append(
                pad_rag_chunks(
                    prompt_token_ids[start : end + 1],
                    block_size,
                    padding_config.chunk_pad_token_id,
                )
            )
            start = end + 1
    # 未遇到 END 的尾部保留原样，不参与 chunk 补齐。
    if start < len(prompt_token_ids):
        chunks.append(prompt_token_ids[start:])
    return [token for chunk in chunks for token in chunk]


class LegacyKVBLayout:
    """Expose Ascend's component-major cache as group-aware direct store columns."""

    def __init__(self, cache_config, kvcaches):
        self.layer_name_to_group = {
            name: gid
            for gid, group in enumerate(cache_config.kv_cache_groups)
            for name in group.layer_names
        }
        group_columns = defaultdict(set)
        described_layers = set()
        columns: dict[tuple[int, int], int] = {}
        for descriptor in cache_config.kv_cache_tensors:
            for name in descriptor.shared_by:
                if name not in kvcaches:
                    continue
                group = self.layer_name_to_group[name]
                for tensor in kvcaches[name]:
                    item_size = tensor.element_size()
                    stride = tensor.stride(0) * item_size
                    address = tensor.data_ptr()
                    storage = tensor.untyped_storage()
                    if (
                        tensor.shape[0] < cache_config.num_blocks
                        or stride < math.prod(tensor.shape[1:]) * item_size
                        or address + stride * cache_config.num_blocks
                        > storage.data_ptr() + storage.nbytes()
                    ):
                        raise ValueError(
                            f"Invalid KVB component-major cache for {name}"
                        )
                    column = columns.setdefault((address, stride), len(columns))
                    group_columns[group].add(column)
                described_layers.add(name)
        if described_layers != kvcaches.keys() or not columns:
            raise ValueError("KVB cache tensors are missing from the layer descriptors")
        previous_end = 0
        for address, stride in sorted(columns):
            if address < previous_end:
                raise ValueError(
                    "KVB component-major cache has overlapping store columns"
                )
            previous_end = address + stride * cache_config.num_blocks

        self.column_indices = columns
        self.group_columns = {gid: sorted(cols) for gid, cols in group_columns.items()}
        self.base_ptrs = np.asarray([addr for addr, _ in columns], dtype=np.uint64)
        self.block_stride_lists = np.asarray(
            [stride for _, stride in columns], dtype=np.uint64
        )
        self.buffer_sizes = self.block_stride_lists * cache_config.num_blocks
        self.direct_group_bytes = {
            gid: sum(int(self.block_stride_lists[col]) for col in group_columns)
            for gid, group_columns in self.group_columns.items()
        }

    def direct_store_config(self):
        sizes = self.block_stride_lists.tolist()
        return sizes, sum(sizes), sum(sizes)

    def extract_block_addrs(self, block_ids, group_ids):
        if len(block_ids) != len(group_ids):
            raise ValueError("KVB direct transfer requires one group ID per block")
        ids = np.asarray(block_ids, dtype=np.uint64)
        groups = np.asarray(group_ids, dtype=np.int64)
        addrs = np.zeros((len(ids), len(self.base_ptrs)), dtype=np.uint64)
        for gid in np.unique(groups):
            rows = np.flatnonzero(groups == gid)
            cols = self.group_columns[gid]
            addrs[np.ix_(rows, cols)] = (
                self.base_ptrs[cols] + ids[rows, None] * self.block_stride_lists[cols]
            )
        return addrs


class KVCacheLayoutKVB:
    """沿用存储注册的字节布局，为 chunk 加载提供临时缓冲区。"""

    def __init__(self, layout, kvcaches):
        """按注册布局分配 200 个临时 block，并使用缓存所在设备。"""
        self.layout = layout
        self.load_num_blocks = 200
        self.num_blocks = self.load_num_blocks
        self.device = None
        for cache in kvcaches.values():
            tensor = cache if isinstance(cache, torch.Tensor) else cache[0]
            self.device = tensor.device
            break
        if self.device is None:
            raise ValueError("KVCacheLayoutKVB requires registered KV caches")
        sizes, _, _ = layout.direct_store_config()
        self.buffers = [
            torch.empty(
                (self.load_num_blocks, size), dtype=torch.uint8, device=self.device
            )
            for size in sizes
        ]
        self.base_ptrs = np.asarray(
            [b.data_ptr() for b in self.buffers], dtype=np.uint64
        )
        self.sizes = np.asarray(sizes, dtype=np.uint64)

    def extract_block_addrs(self, block_ids, group_id=None):
        """返回临时 block 各字节分段的地址，供存储加载使用。"""
        ids = np.asarray(block_ids, dtype=np.uint64)[:, None]
        if group_id is None:
            return ids * self.sizes + self.base_ptrs
        cols = self.layout.group_columns[group_id]
        addrs = np.zeros((len(ids), len(self.sizes)), dtype=np.uint64)
        addrs[:, cols] = ids * self.sizes[cols] + self.base_ptrs[cols]
        return addrs

    def tensor_view(self, tensor):
        """按活跃缓存分量的步长构造临时视图。"""
        stride = tensor.stride(0) * tensor.element_size()
        column = self.layout.column_indices.get((tensor.data_ptr(), stride))
        if column is None:
            raise ValueError("KVB tensor is missing from the store layout")
        return self.buffers[column].view(tensor.dtype).as_strided(
            (self.num_blocks, *tensor.shape[1:]), tensor.stride()
        )


class KVCluster:
    """记录一个请求的 chunk 索引及其有序内容标识。"""

    def __init__(
        self,
        request_hasher: RequestHasher,
        kvcluster_info: "KVClusterInfo",
        req_id="-1",
    ):
        """由请求的 chunk 信息创建 cluster，并记录来源请求 ID。"""
        self.kvcluster_info = kvcluster_info
        self.request_hasher = request_hasher
        self._seed = self.request_hasher("KV_BRIDGE_HASH_SEED")
        self.cluster_id = self._get_cluster_hash(kvcluster_info.chunk_hash_ids)
        self.request_id = req_id

    def _get_cluster_hash(self, chunk_hash_ids: list[bytes]):
        """按 chunk 顺序串联 hash，使 cluster 标识包含内容及顺序。"""
        parent_block_hash_value = self._seed
        for chunk_hash_id in chunk_hash_ids:
            hash_value = self.request_hasher((parent_block_hash_value, chunk_hash_id))
            parent_block_hash_value = hash_value
        return parent_block_hash_value


class KVClusterMap:
    """维护历史 cluster 和从 chunk hash 到 cluster 的倒排索引。"""
    def __init__(self, capacity: int = MAX_CLUSTER_NUM):
        """初始化有容量上限的历史索引，按插入顺序淘汰旧记录。"""
        if capacity < 1:
            raise ValueError("cluster capacity must be positive")
        self.capacity = capacity
        self.candidates: OrderedDict[bytes, KVCluster] = OrderedDict()
        self.inverted: dict[bytes, dict[bytes, None]] = defaultdict(dict)

    def insert_cluster(self, cluster: KVCluster | None) -> None:
        """注册新 cluster，容量不足时同步删除最旧记录和倒排引用。"""
        if cluster is None or cluster.cluster_id in self.candidates:
            return
        # 容量已满时淘汰最早插入的 cluster，同时清理倒排索引。
        if len(self.candidates) >= self.capacity:
            key, old = self.candidates.popitem(last=False)
            for chunk in set(old.kvcluster_info.chunk_hash_ids):
                self.inverted[chunk].pop(key, None)
                if not self.inverted[chunk]:
                    del self.inverted[chunk]
        self.candidates[cluster.cluster_id] = cluster
        for chunk in set(cluster.kvcluster_info.chunk_hash_ids):
            self.inverted[chunk][cluster.cluster_id] = None

    def search_top_one(self, chunks, lengths, exclude_request_id=""):
        """按去重后的匹配 token 总数选一个历史 cluster，排除当前请求。"""
        scores: dict[bytes, int] = defaultdict(int)
        for chunk in dict.fromkeys(chunks):
            for key in self.inverted.get(chunk, ()):
                if self.candidates[key].request_id != exclude_request_id:
                    scores[key] += lengths[chunk]
        # 只选一个最高分 cluster，后续缓存缺失不会改选其他候选。
        return max(scores, key=scores.get) if scores else None


@dataclass
class KVClusterInfo:
    """保存 chunk 的位置、长度和各组起始及前置 block hash。"""
    chunk_hash_ids: list[bytes] = field(default_factory=list)
    chunk_start_positions: dict[bytes, int] = field(default_factory=dict)
    chunk_lens: dict[bytes, int] = field(default_factory=dict)
    chunk_num: int = 0
    chunk_start_block_ids: dict[bytes, list[bytes]] = field(default_factory=dict)
    # A chunk may end inside a page whose remaining tokens are unknown to the reader.
    chunk_last_block_ids: dict[bytes, list[bytes]] = field(default_factory=dict)
    tail_keys: tuple[bytes, ...] = ()
    chunk_previous_block_ids: dict[bytes, list[bytes | None]] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class GroupChunk:
    """描述一组源缓存的存储 hashes、块内偏移和前置状态需求。"""
    group_id: int
    block_size: int
    block_ids: tuple[bytes, ...]
    source_offset: int
    # 前置状态作为第一个加载 block，后面才是复用范围的实际 blocks。
    has_previous_state: bool = False
    # Original GDN entry for a zero-token head, even across physical pages.
    entry_key: bytes | None = None


@dataclass(frozen=True)
class LoadChunkMeta:
    """描述 chunk 的源目标映射，以及本次 dispatch 使用的输出子范围。"""
    chunk_hash: bytes
    source_start: int
    destination_start: int
    length: int
    groups: tuple[GroupChunk, ...]
    # 本 step 使用后半段时，仍可能需要前面 g 来扣除历史入口贡献。
    output_offset: int = 0
    output_length: int = 0
    # Absolute cut. A zero-token adaptive head starts reuse at destination_start.
    recompute_until: int = 0
    reuse_block_size: int = 0

    @property
    def shift(self):
        """返回目标位置减源位置的 token 位移，用于 FA 的 RoPE 修正。"""
        return self.destination_start - self.source_start


@dataclass
class KVBReusePlan:
    """Request totals before full-head blocks are removed from the load list."""
    end_tokens: int = 0
    matched_tokens: int = 0
    planned_tokens: int = 0
    cache_fallback_tokens: int = 0
    # Adaptive allocation, counted once before checkpoint admission and step clipping.
    scored_blocks: int = 0
    planned_heads: dict[int, int] = field(default_factory=dict)
    prompt_tokens: int = 0
    prefix_tokens: int = 0

    @staticmethod
    def common_reuse(stats, rid, fa, gdn):
        """Intersect actual skipped positions across layers on this prefill step."""
        if not fa or not gdn:
            return 0
        fa_spans = stats.get("fa_skipped", {}).get(rid)
        gdn_spans = stats.get("gdn_skipped", {}).get(rid)
        if not fa_spans or not gdn_spans:
            # A worker with the old counters cannot distinguish FA-only merges.
            return float("nan")
        # Identical layers have already been deduplicated. Host bitsets also
        # handle different subdivisions of the same span across FA and GDN.
        common = -1
        for intervals in fa_spans | gdn_spans:
            mask = 0
            for first, last in intervals:
                mask |= ((1 << int(last - first)) - 1) << int(first)
            common &= mask
        return common.bit_count()


@dataclass
class KVBRequestMeta(HLARequestMeta):
    """在 HLA 请求状态上增加当前 cluster 和 FA、Mamba 命中信息。"""
    new_kv_cluster: KVCluster | None = None
    # 两者按完整源 checkpoint block 选取，目标位置允许块内偏移。
    load_chunk_meta: list[LoadChunkMeta] = field(default_factory=list)
    mamba_load_chunk_meta: list[LoadChunkMeta] = field(default_factory=list)
    cache_write_limit: int | None = None
    end_prefix_save: EndPrefix | None = None
    end_prefix_load: EndPrefix | None = None
    end_prefix_resumed: bool = False
    end_prefix_hbm_tokens: int = 0
    reuse_plan: KVBReusePlan = field(default_factory=KVBReusePlan)


@dataclass
class KVBRequestDispatchMeta(HLARequestDispatchMeta):
    """下发本 step 的复用范围、完整物理 block 表和下一步 FA 加载计划。"""
    load_group_ids: list[int] = field(default_factory=list)
    dump_group_ids: list[int] = field(default_factory=list)
    load_chunk_meta: list[LoadChunkMeta] = field(default_factory=list)
    mamba_load_chunk_meta: list[LoadChunkMeta] = field(default_factory=list)
    group_vllm_block_ids: list[list[int]] = field(default_factory=list)
    fa_lookahead_chunk_meta: list[LoadChunkMeta] = field(default_factory=list)
    reset_kvb_state: bool = False
    cache_write_limit: int | None = None
    private_prefill: bool = False
    timing_prefill: bool = False
    end_prefix_save: EndPrefix | None = None
    end_prefix_load: EndPrefix | None = None
    end_prefix_resumed: bool = False
    end_prefix_attempt: bytes = b""
    recompute_checkpoints: dict[int, tuple[tuple[int, bytes], ...]] = field(default_factory=dict)
    prefix_d_targets: dict[int, bytes] = field(default_factory=dict)
    # Only the final prompt step carries the request summary.
    reuse_plan: KVBReusePlan | None = None
    # KVB-only FA tail. Never register a partial physical page as a prefix.
    tail_pages: tuple[tuple[int, bytes, int], ...] = ()


@dataclass
class KVBWorkerMetadata(UCMWorkerMetadata):
    end_prefix_loads: dict[str, bool] = field(default_factory=dict)
    end_writes_done: dict[bytes, bytes] = field(default_factory=dict)
    # Rank -> (rank-zero cut keys, local head count, upper tail of prefix log-D).
    prefix_d_shards: dict[int, tuple[tuple[bytes, ...], int, np.ndarray]] = field(default_factory=dict)

    def aggregate(self, other):
        super().aggregate(other)
        for rid, loaded in getattr(other, "end_prefix_loads", {}).items():
            self.end_prefix_loads[rid] = self.end_prefix_loads.get(rid, True) and loaded
        self.prefix_d_shards.update(getattr(other, "prefix_d_shards", {}))
        self.end_writes_done.update(getattr(other, "end_writes_done", {}))
        return self


def build_step_chunk_metadata(
    chunks, start, end, alignment, *, source_aligned=False, honor_recompute=False,
):
    """将请求级命中裁到本 step，按目标或源 block 边界生成加载描述。"""
    result = []
    for chunk in chunks:
        first = max(start, chunk.destination_start)
        if honor_recompute:
            first = max(first, chunk.recompute_until)
        last = min(end, chunk.destination_start + chunk.length)
        # FA 相对目标零点对齐，Mamba 相对源 block 映射起点对齐。
        origin = chunk.destination_start if source_aligned else 0
        first = origin + (first - origin + alignment - 1) // alignment * alignment
        last = origin + (last - origin) // alignment * alignment
        if first >= last:
            continue
        # 保留原映射起点及本步终点之前的 g，供后处理累计衰减。
        length = last - chunk.destination_start
        groups = tuple(
            replace(
                g,
                block_ids=g.block_ids[
                    : (g.source_offset + length + g.block_size - 1) // g.block_size
                    + int(g.has_previous_state)
                ],
            )
            for g in chunk.groups
        )
        result.append(
            replace(
                chunk,
                length=length,
                groups=groups,
                output_offset=first - chunk.destination_start,
                output_length=last - first,
            )
        )
    return result


def build_step_mamba_chunk_metadata(
    chunks, start, end, block_size, logits_limit, *, allow_unaligned_step=False,
):
    """逐个生成与本 step 相交的完整源 block 描述，并保留跨步前缀。"""
    result = []
    for chunk in chunks:
        origin = chunk.destination_start
        first = max(0, (start - origin) // block_size)
        # 短 step 恰好到达已推进终点时仍保留前一块描述，以恢复尚未落池的状态。
        if (
            start > origin
            and (start - origin) % block_size == 0
            and (origin % block_size or allow_unaligned_step)
        ):
            first -= 1
        stop = min(
            chunk.length // block_size, (end - origin + block_size - 1) // block_size
        )
        for index in range(first, max(first, stop)):
            target = origin + index * block_size
            last = target + block_size
            # 保留 logits token；偏移 checkpoint 后须留下正常计算以保存续接状态。
            if last > logits_limit or (
                target >= start
                and not allow_unaligned_step
                and end % block_size
                and last >= end
            ):
                continue
            result.extend(
                build_step_chunk_metadata([chunk], target, last, block_size, source_aligned=True)
            )
    return result


def kvb_fa_reuse_ranges(first, last, recompute_block_end, position, gdn_mask):
    """Keep fresh FA K/V wherever GDN recomputes the block containing the cut."""
    if recompute_block_end is None or first >= recompute_block_end:
        return [(first, last)]
    head_end = min(last, recompute_block_end)
    ready = gdn_mask[first - position : head_end - position]
    if ready.all():
        return [(first, last)]
    edges = np.flatnonzero(np.diff(ready, prepend=0, append=0))
    ranges = [(first + int(a), first + int(b)) for a, b in zip(edges[::2], edges[1::2])]
    if head_end < last:
        if ranges and ranges[-1][1] == head_end:
            ranges[-1] = (ranges[-1][0], last)
        else:
            ranges.append((head_end, last))
    return ranges


def _denoise_kvb_layers(rows, *, op=None):
    """Denoise one logical GDN block across layers, preserving each FP32 token scan."""
    # Limit each packed FP32 state to 8 MiB. Only new, owned stacks are
    # mutated: the original endpoint and cut can also feed another block.
    for batch in _kvb_layer_batches(rows, 2 * 1024 * 1024):
        if op is not None:
            op("kvb_scan")
        if len(batch) == 1:
            source, gates, cut = batch[0]
            log_decay = gates.float().cumsum(dim=0)[-1:]
            if op is not None:
                op("kvb_correct" if cut is not None else None)
            clean = source.float()
            if cut is not None:
                decay = log_decay.exp().reshape(*log_decay.shape, *([1] * (source.ndim - 2)))
                clean = clean - decay * cut
            if op is not None:
                op()
            yield clean, log_decay
            continue

        sources, gates, cuts = zip(*batch)
        # [tokens, layers * heads]. The cumulative dimension stays dim=0,
        # and no scan crosses a block boundary or includes the recomputed head.
        logs = torch.cat(gates, dim=1).float().cumsum(dim=0)[-1].reshape(len(batch), -1)
        if op is not None:
            op("kvb_correct" if cuts[0] is not None else None)
        if cuts[0] is None:
            # Zero head at the start of the source has no previous state.
            clean_layers = (source.float() for source in sources)
        else:
            decay = logs.exp().reshape(*logs.shape, *([1] * (sources[0].ndim - 2)))
            correction = torch.stack(cuts)
            correction.mul_(decay)
            clean = torch.cat(sources, dim=0)
            clean.sub_(correction)
            del correction
            clean_layers = clean.split(1)
        if op is not None:
            op()
        yield from zip(clean_layers, logs.split(1))


def denoise_gdn(states, g, initial_state=None):
    """按每 head 标量衰减约定扣除源入口状态贡献，不是通用 GDN 逆运算。"""
    if states.ndim < 3 or g.ndim != 3:
        raise ValueError(
            "expected states [blocks, heads, ...], g [blocks, tokens, heads]"
        )
    if states.shape[:2] != (g.shape[0], g.shape[2]):
        raise ValueError("GDN state and g block/head dimensions disagree")
    if initial_state is None:
        initial_state = torch.zeros_like(states[0], dtype=torch.float32)
    if initial_state.shape != states.shape[1:]:
        raise ValueError("initial GDN state shape disagrees with checkpoint shape")
    # g 为 [blocks, tokens, heads] 的原始 log decay，累计后得到各检查点衰减。
    decay = g.float().sum(dim=1).cumsum(dim=0).exp()
    decay = decay.reshape(*decay.shape, *([1] * (states.ndim - 2)))
    # clean[j] = source_state[j] - decay[j] * source_entry，全部用 FP32。
    return states.float() - decay * initial_state.float().unsqueeze(0)


def get_attention_kv_views(cache, spec, num_blocks):
    """返回逻辑 block 的 K/V 视图，合并 Ascend 的 128-token 虚拟 blocks。"""
    if isinstance(cache, (tuple, list)):
        if len(cache) != 2:
            raise ValueError("Full Attention requires separate K and V components")
        parts = cache
    elif isinstance(cache, torch.Tensor) and cache.ndim == 5 and cache.shape[0] == 2:
        parts = (cache[0], cache[1])
    elif isinstance(cache, torch.Tensor) and cache.ndim == 5 and cache.shape[1] == 2:
        parts = (cache[:, 0], cache[:, 1])
    else:
        raise ValueError("unsupported Full Attention cache axes")
    result = []
    for index, tensor in enumerate(parts):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("K/V cache components must be tensors")
        head_dim = (
            spec.head_size
            if index == 0
            else getattr(spec, "head_size_v", spec.head_size)
        )
        # Some Ascend entry points flatten the head and feature dimensions.
        if tensor.ndim == 3 and tensor.shape[-1] == spec.num_kv_heads * head_dim:
            tensor = tensor.view(*tensor.shape[:2], spec.num_kv_heads, head_dim)
        if tensor.ndim != 4 or tensor.shape[-1] != head_dim:
            raise ValueError(
                f"Unsupported K/V cache shape {tuple(tensor.shape)} for head_dim={head_dim}"
            )
        if tensor.shape[1:3] == (spec.block_size, spec.num_kv_heads):
            logical = tensor
        elif tensor.shape[1:3] == (spec.num_kv_heads, spec.block_size):
            logical = tensor.transpose(1, 2)
        elif (
            tensor.shape[1] > 0
            and tensor.shape[2] == spec.num_kv_heads
            and spec.block_size % tensor.shape[1] == 0
        ):
            # The runner exposes [N * chunks, kernel_block_size, H, D], while
            # KVB block tables and storage addresses use logical block IDs.
            chunks = spec.block_size // tensor.shape[1]
            if tensor.shape[0] % chunks:
                raise ValueError(
                    f"K/V virtual blocks do not form complete {spec.block_size}-token blocks"
                )
            try:
                logical = tensor.view(
                    tensor.shape[0] // chunks,
                    spec.block_size,
                    spec.num_kv_heads,
                    head_dim,
                )
            except RuntimeError as exc:
                raise ValueError(
                    "K/V virtual blocks cannot be grouped into a writable logical view"
                ) from exc
        else:
            raise ValueError(
                f"K/V shape {tuple(tensor.shape)} disagrees with block_size={spec.block_size}"
            )
        if logical.shape[0] < num_blocks:
            raise ValueError(
                f"K/V cache has {logical.shape[0]} logical blocks, requiring at least {num_blocks}"
            )
        result.append(logical)
    if result[0].shape[0] != result[1].shape[0]:
        raise ValueError("K and V cache logical block counts disagree")
    return tuple(result)


def get_mamba_state_views(cache, block_size, num_blocks):
    """校验实际注册的 g sidecar，禁止把缺失 g 的两状态缓存用于拼接。"""
    if not isinstance(cache, (tuple, list)) or len(cache) != 3:
        count = len(cache) if isinstance(cache, (tuple, list)) else type(cache).__name__
        raise ValueError(
            f"KVB GDN reuse requires three cache components [conv, SSM, g]; got {count}. "
            "Refresh the g enable flag after restoring mamba_cache_mode='all', before cache registration."
        )
    conv, state, g = cache
    if not all(isinstance(t, torch.Tensor) for t in cache):
        raise TypeError("Mamba cache components must be tensors")
    if state.ndim < 3 or conv.ndim < 2 or g.ndim != 3:
        raise ValueError(
            "KVB requires Conv/SSM state pools and g [blocks, tokens, heads]"
        )
    if g.shape[1:] != (block_size, state.shape[1]):
        raise ValueError("registered g must have shape [blocks, block_size, heads]")
    if (
        min(t.shape[0] for t in cache) < num_blocks
        or len({t.shape[0] for t in cache}) != 1
    ):
        raise ValueError(
            "Conv, SSM and g physical block counts disagree with the cache configuration"
        )
    return conv, state, g


def _concrete_specs(spec: KVCacheSpec) -> list[KVCacheSpec]:
    """展开统一类型的组配置，返回每层具体缓存规格。"""
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return list(spec.kv_cache_specs.values())
    return [spec]


def _is_full_attention_group(spec: KVCacheSpec) -> bool:
    """检查组内所有缓存规格是否均为 Full Attention。"""
    specs = _concrete_specs(spec)
    return bool(specs) and all(
        isinstance(s, FullAttentionSpec) and not isinstance(s, MLAAttentionSpec)
        for s in specs
    )


def _is_mamba_all_group(spec: KVCacheSpec) -> bool:
    """检查组内所有缓存规格是否均为 all-mode Mamba。"""
    specs = _concrete_specs(spec)
    return bool(specs) and all(
        isinstance(s, MambaSpec) and s.mamba_cache_mode == "all" for s in specs
    )


@dataclass
class KVBHybridGroupInfo:
    """保存各缓存组的类型、block 大小、层名和独立 hash 种子。"""

    group_id: int
    block_size: int
    layer_names: tuple[str, ...]
    seed: bytes
    is_mamba_all: bool
    block_hasher: Callable[["Request"], list[bytes]]

    @property
    def is_full_attention(self) -> bool:
        """将非 Mamba 组标记为 FA，组类型已在初始化时校验。"""
        return not self.is_mamba_all


class KVBHybridGroupManager:
    """管理 FA 与 all-mode Mamba 各组的 hash 和共同前缀命中。"""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        connector: "UCMKvBridgeHybridConnector",
    ) -> None:
        """划分 FA 与 Mamba 组，并要求所有组使用相同 block 大小。"""
        request_hasher = connector.request_hasher
        base_seed = connector._seed
        self.groups_by_id: list[KVBHybridGroupInfo] = []
        self.full_attn_groups: list[KVBHybridGroupInfo] = []
        self.state_groups: list[KVBHybridGroupInfo] = []

        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            spec = group.kv_cache_spec
            is_mamba_all = _is_mamba_all_group(spec)
            is_full_attention = _is_full_attention_group(spec)

            if not is_mamba_all and not is_full_attention:
                raise ValueError(
                    "UCMKvBridgeHybridConnector only supports FullAttentionSpec and "
                    f"MambaSpec(mamba_cache_mode='all'); group={group_id}, spec={spec}"
                )

            block_size = block_size_from_kv_cache_spec(spec)
            # The group seed also namespaces derived endpoints and cut keys.
            cache_format = connector.kvb_state_format if is_mamba_all else KVB_CACHE_FORMAT
            seed = request_hasher((cache_format, base_seed, group_id))
            info = KVBHybridGroupInfo(
                group_id=group_id,
                block_size=block_size,
                layer_names=tuple(group.layer_names),
                seed=seed,
                is_mamba_all=is_mamba_all,
                block_hasher=request_hasher.make_request_block_hasher(block_size, seed),
            )
            self.groups_by_id.append(info)
            if is_mamba_all:
                self.state_groups.append(info)
            else:
                self.full_attn_groups.append(info)

        if not self.full_attn_groups:
            raise ValueError(
                "UCMKvBridgeHybridConnector requires at least one full-attention group"
            )
        if not self.state_groups:
            raise ValueError(
                "UCMKvBridgeHybridConnector requires at least one Mamba all-mode group"
            )

        attention_block_size = self.full_attn_groups[0].block_size
        mamba_block_size = self.state_groups[0].block_size
        if any(g.block_size != attention_block_size for g in self.full_attn_groups):
            raise ValueError("KVB requires all Full Attention block sizes to match")
        if any(g.block_size != mamba_block_size for g in self.state_groups):
            raise ValueError("KVB requires all Mamba block sizes to match")
        if mamba_block_size != attention_block_size:
            raise ValueError("KVB requires mamba_block_size == block_size")
        self.block_size = mamba_block_size
        self.lcm_block_size = self.block_size

    @property
    def num_groups(self) -> int:
        """返回缓存组数量，供 block 表和 dispatch 检查使用。"""
        return len(self.groups_by_id)

    def compute_all_group_block_ids(self, request: "Request") -> list[list[bytes]]:
        """为各组生成包含请求语义的存储 block hashes。"""
        return [group.block_hasher(request) for group in self.groups_by_id]

    def lookup_external_hit_tokens(
        self,
        num_computed_tokens: int,
        group_block_ids: list[list[bytes]],
        lookup_on_prefix: Callable[[list[bytes]], int],
        lookup_on_reverse: Callable[[list[bytes]], int],
    ) -> tuple[int, int, list[bytes]]:
        # all-mode 逐块检查状态，无需 align-mode 的反向单检查点查询。
        """查询各组外部前缀，取共同命中长度并收集 Mamba 预取 hashes。"""
        del lookup_on_reverse

        if num_computed_tokens % self.block_size != 0:
            raise ValueError(
                f"num_computed_tokens={num_computed_tokens} is not aligned to "
                f"block_size={self.block_size}"
            )
        if len(group_block_ids) != self.num_groups:
            raise ValueError(
                f"group_block_ids={len(group_block_ids)} does not match "
                f"num_groups={self.num_groups}"
            )

        candidates: list[int] = []
        for group in self.groups_by_id:
            hashes = group_block_ids[group.group_id]
            hbm_blocks = num_computed_tokens // group.block_size
            external_hashes = hashes[hbm_blocks:]
            if not external_hashes:
                candidates.append(0)
                continue

            try:
                hit_blocks = lookup_on_prefix(external_hashes) + 1
            except Exception as exc:  # noqa: BLE001 - 各存储后端的异常类型不同，统一按未命中处理
                logger.error(
                    "all-mode prefix lookup failed for group=%s: %s: %s",
                    group.group_id,
                    type(exc).__name__,
                    exc,
                )
                _record_counter("connector_lookup_errors_total")
                candidates.append(0)
                continue

            candidates.append(
                max(0, min(hit_blocks, len(external_hashes))) * group.block_size
            )

        if not candidates:
            return 0, 0, []

        # 所有 FA 和 Mamba 组都必须命中，取最短的连续前缀。
        external_hit_tokens = min(candidates)
        external_hit_tokens = (external_hit_tokens // self.block_size) * self.block_size
        if external_hit_tokens <= 0:
            return 0, 0, []

        total_hit_tokens = num_computed_tokens + external_hit_tokens
        mamba_prefetch_hashes: list[bytes] = []
        for group in self.state_groups:
            end_block = total_hit_tokens // group.block_size
            mamba_prefetch_hashes.extend(group_block_ids[group.group_id][:end_block])

        return (
            external_hit_tokens,
            external_hit_tokens // self.block_size,
            mamba_prefetch_hashes,
        )


class UCMKvBridgeHybridConnector(UCMHybridLinearAttentionConnector):
    """在 HLA 前缀传输上增加 chunk 匹配、FA 位置修正和 GDN 状态复用。"""

    @classmethod
    def supports_kv_cache_layout(cls, kv_cache_config) -> bool:
        """检查 Ascend 0.19.1 的 FA/Mamba all 共享缓存布局。"""
        if kv_cache_config is None or current_platform.device_type != "npu":
            return False
        layer_to_specs = layer_name_to_kv_cache_spec(kv_cache_config)
        for descriptor in kv_cache_config.kv_cache_tensors:
            shared_specs = [
                spec
                for name in getattr(descriptor, "shared_by", ())
                for spec in layer_to_specs.get(name, ())
            ]
            if any(_is_full_attention_group(s) for s in shared_specs) and any(
                _is_mamba_all_group(s) for s in shared_specs
            ):
                return True
        return False

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        """初始化 all-mode 传输、chunk 索引和 worker 跨步状态容器。"""
        if not self.supports_kv_cache_layout(kv_cache_config):
            raise ValueError(
                "KVB requires the Ascend shared Full Attention and Mamba all-mode layout"
            )
        if role == KVConnectorRole.SCHEDULER:
            # HLA's scheduler constructor uses an align-mode group manager.
            UCMDirectConnector.__init__(self, vllm_config, role, kv_cache_config)
        else:
            super().__init__(vllm_config, role, kv_cache_config)
        self.kvb_beta_correction = self.launch_config.get("kvb_beta_correction", True)
        self.kvb_async_checkpoint_save = self.launch_config.get("kvb_async_checkpoint_save", True)
        self.kvb_async_end_save = self.launch_config.get("kvb_async_end_save", True)
        if not isinstance(self.kvb_async_checkpoint_save, bool) or not isinstance(self.kvb_async_end_save, bool):
            raise ValueError("kvb_async_checkpoint_save and kvb_async_end_save must be booleans")
        self.kvb_stage_timing = self.launch_config.get("kvb_stage_timing", True)
        if not isinstance(self.kvb_stage_timing, bool):
            raise ValueError("kvb_stage_timing must be a boolean")
        self.kvb_operator_timing = self.launch_config.get("kvb_operator_timing", False)
        if not isinstance(self.kvb_operator_timing, bool):
            raise ValueError("kvb_operator_timing must be a boolean")
        self.kvb_stage_timing = self.kvb_stage_timing or self.kvb_operator_timing
        self._step_timing = None
        self._stage_totals = {}
        self._timing_pool = []
        self._kvb_writes: list[_KVBWrite] = []
        self._pending_end_saves: OrderedDict[bytes, bytes] = OrderedDict()
        self._end_writes_done: dict[bytes, bytes] = {}
        self._write_stats = {}
        if not isinstance(self.kvb_beta_correction, bool):
            raise ValueError("kvb_beta_correction must be a boolean")
        self.kvb_state_format = KVB_BETA_CACHE_FORMAT if self.kvb_beta_correction else KVB_CACHE_FORMAT
        if role == KVConnectorRole.SCHEDULER:
            self.group_manager = KVBHybridGroupManager(kv_cache_config, self)
            self.block_size = self.group_manager.lcm_block_size
            self.hash_block_size = self.block_size
        else:
            self.block_size = block_size_from_kv_cache_spec(
                kv_cache_config.kv_cache_groups[0].kv_cache_spec
            )
        self.max_model_len = vllm_config.model_config.max_model_len
        self.vllm_config = vllm_config
        self.hf_text_config = vllm_config.model_config.hf_text_config
        requested = self.launch_config.get("kvb_reuse_block_size")
        default_head = (
            DEFAULT_KVB_RECOMPUTE_TOKENS
            if self.block_size == KVB_PHYSICAL_BLOCK_SIZE or requested is not None
            else LEGACY_KVB_RECOMPUTE_TOKENS
        )
        self.kvb_recompute_tokens = validate_kvb_recompute_tokens(
            self.launch_config.get("kvb_recompute_tokens", default_head)
        )
        self.kvb_reuse_block_size = kvb_reuse_size(
            self.block_size, requested, self.kvb_recompute_tokens,
            adaptive=bool(self.launch_config.get("kvb_adaptive_recompute_ratio", 0)),
        )
        self._head_ratio, self._head_cuts = adaptive_head_policy(
            self.launch_config, self.kvb_reuse_block_size, self.kvb_recompute_tokens
        )
        self._head_scores = OrderedDict()
        self._pending_prefix_d = None
        self._ready_prefix_d = {}
        if self._head_ratio:
            if vllm_config.parallel_config.pipeline_parallel_size != 1:
                raise ValueError("Adaptive KVB scoring requires all GDN layers on the same pipeline stage")
        # Subdivide the old reuse window without turning its computed edges
        # into new hits. The physical prefix and storage layouts never change.
        full_pages = self.launch_config.get("kvb_reuse_full_pages_only", True)
        if not isinstance(full_pages, bool):
            raise ValueError("kvb_reuse_full_pages_only must be a boolean")
        self.kvb_reuse_alignment = self.block_size if full_pages else self.kvb_reuse_block_size
        self._rank0_checkpoint_hasher = (
            self.request_hasher
            if role == KVConnectorRole.SCHEDULER or self.tp_rank % self.tp_size == 0
            else RequestHasher(vllm_config, 0)
        )

        padding = self.launch_config.get("padding_config") or {}
        end = padding.get("chunk_end_token_id", -1)
        self.chunk_end_token_ids = set(end if isinstance(end, (list, tuple)) else [end])
        self.chunk_end_token_ids.discard(None)
        self.chunk_end_token_ids.discard(-1)
        self.chunk_pad_token_id = padding.get("chunk_pad_token_id")
        self._end_prefix_dispatch = {}
        self._end_prefix_waiting = {}
        self._end_prefix_results = {}
        self.kv_cluster_map = KVClusterMap(MAX_CLUSTER_NUM)
        self.kv_cache_layout_kvb = None
        self.kvb_denoised_states = {}
        # 跨步状态独立于临时加载视图，不能在每步清理时无条件释放。
        self.kvb_cross_step_states = {}
        self.kvb_next_step_fa_cache = {}
        self.kvb_fa_cache = {}
        self._kvb_fa_context = None
        self._kvb_restored_cross_step_states = {}
        self.rotary_emb_3d = None
        self._kvb_processed_metadata = None
        self._reuse_totals: dict[str, tuple[int, int, int | float]] = {}
        self._step_reuse_stats = None

        if role == KVConnectorRole.SCHEDULER and self.chunk_end_token_ids:
            install_kvb_cache_write_policy()
            install_end_prefix_recovery()
            install_end_prefix_private_allocation()
            model = vllm_config.model_config
            self._end_prefix_namespace = self.request_hasher(
                (
                    END_PREFIX_FORMAT,
                    self.kvb_state_format,
                    model.model,
                    model.revision,
                    self.hf_text_config.to_dict(),
                    tuple(
                        (tuple(group.layer_names), repr(group.kv_cache_spec))
                        for group in kv_cache_config.kv_cache_groups
                    ),
                    tuple(
                        tuple(tensor.shared_by)
                        for tensor in kv_cache_config.kv_cache_tensors
                    ),
                    *((KVB_RECOMPUTE_POLICY, self.kvb_recompute_tokens)
                      if self.kvb_recompute_tokens else ()),
                    *((b"prefix_d_p90_v1", self._head_ratio, self._head_cuts) if self._head_ratio else ()),
                    *((KVB_LOGICAL_FORMAT, self.kvb_reuse_block_size)
                      if self.kvb_reuse_block_size != self.block_size else ()),
                    # END snapshots can contain mixed states from earlier hits.
                    *((b"full_source_pages", self.kvb_reuse_alignment)
                      if self.kvb_reuse_alignment != self.kvb_reuse_block_size else ()),
                )
            )

            policy = f"adaptive {self._head_ratio:.1%}" if self._head_ratio else f"fixed {self.kvb_recompute_tokens}"
            logger.info(
                "KVB physical=%d reuse=%d recompute=%s source_alignment=%d beta_correction=%s end_token_ids=%s",
                self.block_size, self.kvb_reuse_block_size, policy, self.kvb_reuse_alignment,
                self.kvb_beta_correction, sorted(self.chunk_end_token_ids),
            )

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """注册正常缓存，并建立 chunk 临时布局和 FP32 RoPE 修正缓存。"""
        if (
            (self.kvb_beta_correction or self._head_ratio)
            and self.chunk_end_token_ids and current_platform.device_type == "npu"
        ):
            # An old Ascend worker would silently write raw g under corrected keys.
            from vllm_ascend.ops import gdn

            if self._head_ratio and not hasattr(gdn, "kvb_recompute_tile_layout"):
                raise RuntimeError("Adaptive KVB requires the vllm-ascend GDN writer with multi-cut tile support")
            if self.kvb_beta_correction and not hasattr(gdn, "kvb_sidecar_log_decay"):
                raise RuntimeError(
                    "kvb_beta_correction requires the updated vllm-ascend GDN writer. "
                    "Update vllm-ascend or set kvb_beta_correction: false."
                )
        # Normalize only connector-owned views; the Attention backend keeps
        # its original kernel-block views of the same storage.
        normalized = dict(kv_caches)
        spec_map = layer_name_to_kv_cache_spec(self._kv_cache_config)
        for name, cache in kv_caches.items():
            spec = spec_map[name][0]
            if isinstance(spec, FullAttentionSpec) and not isinstance(
                spec, MLAAttentionSpec
            ):
                normalized[name] = get_attention_kv_views(
                    cache, spec, self._kv_cache_config.num_blocks
                )
            elif isinstance(spec, MambaSpec) and self.chunk_end_token_ids:
                try:
                    normalized[name] = get_mamba_state_views(
                        cache, spec.block_size, self._kv_cache_config.num_blocks
                    )
                except (ValueError, TypeError) as exc:
                    raise ValueError(
                        f"Cannot register KVB Mamba layer {name}: {exc}"
                    ) from exc
        self.kv_caches = normalized
        self._kvb_layer_specs = spec_map
        layout = self.kv_cache_layout = LegacyKVBLayout(
            self._kv_cache_config, normalized
        )
        self.device = create_device()
        worker_cores, store_cores = (
            self.device.split_cores(self.device_id)
            if _use_ucm_connector_cpu_affinity()
            else (None, None)
        )
        staging = self.kv_cache_layout_kvb = KVCacheLayoutKVB(layout, self.kv_caches)
        if self.chunk_end_token_ids and staging.sizes[0] < END_PREFIX_COMMIT.size:
            raise ValueError(
                "KVB END commit record does not fit the registered store page"
            )
        tensor_sizes, shard_size, block_size = layout.direct_store_config()
        self.block_data_size = shard_size
        # Only store registration sees the additional staging buffers.
        registration_layout = copy(layout)
        registration_layout.base_ptrs = np.concatenate(
            (layout.base_ptrs.reshape(-1), staging.base_ptrs)
        )
        registration_layout.buffer_sizes = np.concatenate(
            (layout.buffer_sizes.reshape(-1), staging.sizes * staging.load_num_blocks)
        )
        self.store = self._create_store(
            kv_cache_layout=registration_layout,
            cpu_affinity_cores=store_cores,
            tensor_size_list_override=tensor_sizes,
            shard_size_override=shard_size,
            block_size_override=block_size,
        )
        if worker_cores:
            try:
                os.sched_setaffinity(0, worker_cores)
            except OSError as exc:
                logger.warning(
                    "Failed to bind KVB worker to cores %s: %s", worker_cores, exc
                )
        self.rotary_emb_3d = RotaryEmbedding3D.from_config(
            config=self.hf_text_config,
            head_dim=self.vllm_config.model_config.get_head_size(),
            max_position=self.max_model_len,
            device=self.kv_cache_layout_kvb.device,
        )

    def _hash_kvb_blocks(self, block_size, token_ids, parent):
        """从历史页继续 UCM 的纯文本 block hash 链。"""
        request = SimpleNamespace(
            all_token_ids=token_ids,
            mm_features=[],
            lora_request=None,
            cache_salt=None,
            prompt_embeds=None,
        )
        return self.request_hasher.make_request_block_hasher(block_size, parent)(
            request
        )

    def _match_end_prefix(self, request, meta, hit_tokens):
        if not self.chunk_end_token_ids:
            logger.debug(
                "KVB END skip request=%s reason=no_end_token_ids", request.request_id
            )
            return None
        params = getattr(request, "sampling_params", None)
        if (
            params is None or params.prompt_logprobs is not None
            or _request_has_extra_hash_semantics(request)
            or getattr(request, "skip_reading_prefix_cache", False)
        ):
            logger.debug("KVB END skip request=%s reason=unsupported_request", request.request_id)
            return None
        points = list(end_prefixes(
            request.all_token_ids[:request.num_prompt_tokens], self.block_size,
            self.chunk_end_token_ids, self.request_hasher, self._end_prefix_namespace,
        ))
        if not points:
            logger.debug("KVB END skip request=%s reason=no_end_token", request.request_id)
            return None
        rejected_key = getattr(request, "_ucm_end_prefix_rejected_key", None)
        if points[-1].tokens > hit_tokens and points[-1].key != rejected_key:
            meta.end_prefix_save = points[-1]
            block, offset = divmod(points[-1].tokens, self.block_size)
            logger.debug(
                "KVB END save plan request=%s tokens=%d block=%d offset=%d key=%s",
                request.request_id, points[-1].tokens, block, offset, points[-1].key.hex(),
            )
        if rejected_key is not None:
            logger.debug("KVB END skip request=%s reason=previous_load_failure", request.request_id)
            return None
        candidates = [point for point in reversed(points)
                      if hit_tokens < point.tokens < request.num_tokens]
        if not candidates:
            logger.debug(
                "KVB END skip request=%s reason=covered_prefix_or_logits prefix_tokens=%d end_points=%d",
                request.request_id, hit_tokens, len(points),
            )
            return None
        try:
            # END candidates are independent snapshots, not consecutive blocks.
            # Posix Lookup delegates to LookupOnPrefix and masks every key
            # after the first miss. Query singletons so a new, unsaved END
            # cannot hide an older committed snapshot in the same prompt.
            point = next(
                (candidate for candidate in candidates
                 if candidate.key in getattr(self, "_pending_end_saves", {})
                 or self.store.lookup([candidate.key])[0]),
                None,
            )
        except Exception as exc:  # noqa: BLE001 - store backends raise different errors
            logger.warning("KVB END lookup failed request=%s error=%s", request.request_id, exc)
            return None
        if point is None and logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "KVB END miss request=%s candidates=%d prefix_tokens=%d "
                "namespace=%s queried_end_points=%s",
                request.request_id, len(candidates), hit_tokens,
                self._end_prefix_namespace.hex(),
                [(candidate.tokens, candidate.key.hex()) for candidate in candidates],
            )
        elif point is not None:
            logger.debug(
                "KVB END candidate request=%s tokens=%d awaiting_load=True key=%s",
                request.request_id, point.tokens, point.key.hex(),
            )
        return point

    def generate_chunk_hash(self, token_ids):
        """仅按种子和 chunk 内容生成 hash，支持不同位置的内容匹配。"""
        return self.request_hasher((self._seed, tuple(token_ids)))

    def _process_req(self, all_token_ids, group_block_ids, prefix_len, request_id="", *, index_prefix=True):
        """普通前缀也可作为后续请求的历史源，当前请求只匹配前缀之后的完整 chunk。"""
        info = KVClusterInfo()
        reuse_size = getattr(self, "kvb_reuse_block_size", self.block_size)
        partial_pages = getattr(self, "kvb_reuse_alignment", reuse_size) < self.block_size
        complete, tail = divmod(len(all_token_ids), self.block_size)
        if partial_pages and tail >= reuse_size:
            # Extend the private index only. The HLA prefix hash chain stays unchanged.
            suffix = tuple(all_token_ids[complete * self.block_size :])
            info.tail_keys = tuple(
                self.request_hasher((
                    KVB_LOGICAL_FORMAT, self.block_size, self.kvb_reuse_block_size,
                    ids[-1] if ids else group.seed, suffix,
                ))
                for group, ids in zip(self.group_manager.groups_by_id, group_block_ids)
            )
            group_block_ids = [ids + [key] for ids, key in zip(group_block_ids, info.tail_keys)]
        # A physical prefix can bisect a document. Hash it from the true END
        # boundary for publication. A private END resume publishes no history.
        start = 0 if index_prefix else prefix_len
        for end in range(start, len(all_token_ids)):
            if not is_token_in_chunk_end(all_token_ids[end], self.chunk_end_token_ids):
                continue
            # 仅登记 END 结束且不少于 512 token 的 chunk。
            if end + 1 - start >= MIN_CHUNK_LEN:
                # A short tail without any reusable subpage has no stored key.
                missing_groups = [
                    g.group_id
                    for g in self.group_manager.groups_by_id
                    if g.group_id >= len(group_block_ids)
                    or start // g.block_size >= len(group_block_ids[g.group_id])
                ]
                if missing_groups:
                    start = end + 1
                    continue
                key = self.generate_chunk_hash(all_token_ids[start : end + 1])
                info.chunk_hash_ids.append(key)
                # 同一 chunk hash 多次出现时，沿用原 KVB 的最后位置记录规则。
                info.chunk_start_positions[key] = start
                info.chunk_lens[key] = end + 1 - start
                info.chunk_num += 1
                info.chunk_start_block_ids[key] = [
                    group_block_ids[g.group_id][start // g.block_size]
                    for g in self.group_manager.groups_by_id
                ]
                if partial_pages:
                    last = (end + 1) // reuse_size * reuse_size
                    if last > start:
                        info.chunk_last_block_ids[key] = [
                            group_block_ids[g.group_id][(last - 1) // g.block_size]
                            for g in self.group_manager.groups_by_id
                        ]
                info.chunk_previous_block_ids[key] = [
                    group_block_ids[g.group_id][start // g.block_size - 1]
                    if g.is_mamba_all and start // g.block_size > 0
                    else None
                    for g in self.group_manager.groups_by_id
                ]
            start = end + 1
        if not info.chunk_hash_ids:
            return None, None
        candidates = info.chunk_hash_ids
        if index_prefix and prefix_len:
            candidates = [key for key in candidates if info.chunk_start_positions[key] >= prefix_len]
        best_id = None
        if candidates:
            best_id = self.kv_cluster_map.search_top_one(candidates, info.chunk_lens, request_id)
        return info, best_id

    def get_kvbridge_matched_tokens(self, request, group_block_ids, prefix_hit_len, reuse_plan=None):
        """构建当前 cluster，并与最佳历史 cluster 检查 FA、Mamba 命中。"""
        if _request_has_extra_hash_semantics(request):
            return None, [], []
        info, best_id = self._process_req(
            request.all_token_ids, group_block_ids, prefix_hit_len, request.request_id,
            index_prefix=getattr(request, "_ucm_end_prefix_pending", None) is None,
        )
        if info is None:
            return None, [], []
        cluster = KVCluster(self.request_hasher, info, request.request_id)
        fa_hits, mamba_hits = [], []
        if best_id is not None:
            fa_hits, mamba_hits = self.get_hit_meta(
                request, cluster, self.kv_cluster_map.candidates[best_id], reuse_plan,
                prefix_len=prefix_hit_len,
            )
        return cluster, fa_hits, mamba_hits

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        """先查 prefix 再查 chunk，chunk 命中不增加返回给 scheduler 的命中数。"""
        request._ucm_end_prefix_pending = None
        request._ucm_end_prefix_resumed = False
        self.requests_meta.pop(request.request_id, None)
        matched, async_load = super().get_num_new_matched_tokens(
            request, num_computed_tokens
        )
        meta = self.requests_meta.get(request.request_id)
        if meta is None:
            logger.debug("KVB END skip request=%s reason=no_prefix_metadata", request.request_id)
            return matched, async_load
        meta = KVBRequestMeta(
            **{
                name: getattr(meta, name)
                for name in HLARequestMeta.__dataclass_fields__
            }
        )
        # 用扩展对象替换 HLA metadata，保留前缀命中和各组 block 信息。
        self.requests_meta[request.request_id] = meta
        meta.reuse_plan.prompt_tokens = request.num_prompt_tokens
        meta.cache_write_limit = getattr(request, "_ucm_kvb_cache_write_limit", None)
        if not async_load:
            point = self._match_end_prefix(request, meta, num_computed_tokens + matched)
            if point is not None:
                meta.end_prefix_load = point
                meta.end_prefix_hbm_tokens = num_computed_tokens
                request._ucm_end_prefix_pending = point
        else:
            logger.debug(
                "KVB END skip request=%s reason=existing_prefix_load hbm_tokens=%d async_load=%s",
                request.request_id, num_computed_tokens, async_load,
            )
        if not self.chunk_end_token_ids:
            return matched, async_load
        (meta.new_kv_cluster, meta.load_chunk_meta, meta.mamba_load_chunk_meta) = (
            self.get_kvbridge_matched_tokens(
                request,
                meta.group_ucm_block_ids,
                meta.end_prefix_load.tokens if meta.end_prefix_load else num_computed_tokens + matched,
                meta.reuse_plan,
            )
        )
        if meta.end_prefix_load is not None:
            return meta.end_prefix_load.tokens - num_computed_tokens, True
        candidates = meta.load_chunk_meta + meta.mamba_load_chunk_meta
        if candidates:
            first_reuse = min(chunk.destination_start for chunk in candidates)
            limit = first_reuse // self.block_size * self.block_size
            # One logical chunk can now have several block descriptors.
            mamba = meta.mamba_load_chunk_meta
            if current_platform.device_type == "npu" and mamba and mamba[0].chunk_hash == mamba[-1].chunk_hash:
                prefix_end = num_computed_tokens + matched
                hit_end = mamba[-1].destination_start + mamba[-1].length
                if prefix_end < mamba[0].destination_start and hit_end < request.num_prompt_tokens:
                    # Leave the two miss spans free of publishable checkpoints.
                    limit = min(limit, prefix_end // self.block_size * self.block_size)
            meta.cache_write_limit = limit_kvb_cache_writes(request, limit)
        elif meta.cache_write_limit is not None:
            meta.cache_write_limit = limit_kvb_cache_writes(request, num_computed_tokens + matched)
        # chunk 命中仅生成候选，不增加 scheduler 认为已计算的 token 数。
        return matched, async_load

    def get_hit_meta(self, request, new_cluster, best_cluster, reuse_plan=None, *, prefix_len=0):
        """检查历史缓存，分别返回 FA 和 GDN 的请求级复用范围。"""
        block_size = getattr(self, "kvb_reuse_block_size", self.block_size)
        alignment = getattr(self, "kvb_reuse_alignment", block_size)
        logical = block_size < self.block_size
        adaptive = bool(getattr(self, "_head_ratio", 0))
        recompute = 0 if adaptive else self.kvb_recompute_tokens
        if recompute >= block_size:
            return [], []

        def lookup(ids):
            """查询连续前缀命中，异常按未命中处理以允许正常计算。"""
            try:
                return self._rank_consistency.lookup_on_prefix(self.store, ids)
            except Exception as exc:  # noqa: BLE001 - 查询失败按未命中处理，允许请求继续正常计算
                logger.warning("KVB cache lookup failed request=%s: %s", new_cluster.request_id, exc)
                _record_counter("connector_lookup_errors_total")
                return -1

        # current 是当前请求索引，old 是选中的历史请求索引。
        current, old = new_cluster.kvcluster_info, best_cluster.kvcluster_info

        def verify_range(key, src, length, groups):
            # src 和 length 以 token 为单位，返回各 group 共同可用的范围。
            """检查所有指定组的源缓存，返回共同可用长度和各组加载描述。"""
            verified = []
            for group in groups:
                bs = group.block_size
                # first 是源 block 下标，offset 是源 block 内的 token 偏移。
                first, offset = divmod(src, bs)
                original_src = old.chunk_start_positions[key]
                anchor_index = original_src // bs
                anchor = old.chunk_start_block_ids[key][group.group_id]
                # 起始 block 的 hash 已保存，从它之后的完整 block 开始续算。
                next_block_offset = (anchor_index + 1) * bs - original_src
                new_start = current.chunk_start_positions[key]
                tokens = request.all_token_ids[
                    new_start + next_block_offset : new_start + old.chunk_lens[key]
                ]
                # 用相同 chunk 的当前 tokens 和历史起始 hash 还原历史 hash 链。
                hashes = [anchor] + self._hash_kvb_blocks(bs, tokens, anchor)
                skip = first - anchor_index
                count = (offset + length + bs - 1) // bs
                # Only the final physical page can extend beyond the matched
                # text. Its key cannot be reconstructed from the target suffix.
                if alignment < self.block_size and len(hashes) < skip + count:
                    hashes.append(old.chunk_last_block_ids[key][group.group_id])
                # ids 是覆盖源 token 范围的存储 hashes，不是物理 block IDs。
                ids = hashes[skip : skip + count]
                # A block cut supplies the entry state when recomputing a head.
                need_entry = group.is_mamba_all and first > 0 and not recompute
                previous = need_entry and not adaptive
                preceding = None
                if not ids:
                    return 0, ()
                if need_entry:
                    # 非零起点的 GDN 需要前一个 checkpoint 来扣除旧入口状态贡献。
                    preceding = (
                        hashes[skip - 1]
                        if skip > 0
                        else old.chunk_previous_block_ids[key][group.group_id]
                    )
                if previous:
                    if preceding is None:
                        return 0, ()
                    ids = [preceding] + ids
                # lookup 返回连续命中的最后下标，-1 表示未命中，+1 转为块数。
                # Physical hashes do not identify intermediate GDN endpoints.
                # Validate the exact logical keys together after head allocation.
                lookup_result = len(ids) - 1 if logical and group.is_mamba_all else lookup(list(ids))
                hits = max(0, min(len(ids), lookup_result + 1))
                # 前置 checkpoint 和源 block 内偏移不计入可复用 token 数。
                available = max(0, (hits - int(previous)) * bs - offset)
                # 每组检查后收缩长度，最终所有组都覆盖同一完整 block 范围。
                length = min(length, available) // block_size * block_size
                if length <= 0:
                    return 0, ()
                verified.append(
                    GroupChunk(group.group_id, bs, tuple(ids[:hits]), offset, previous, preceding)
                )
            # 之前检查的组也裁到最终长度，保留必要的前置 checkpoint。
            trimmed = tuple(
                replace(
                    g,
                    block_ids=g.block_ids[
                        : (g.source_offset + length + g.block_size - 1) // g.block_size
                        + int(g.has_previous_state)
                    ],
                )
                for g in verified
            )
            return length, trimmed

        fa_groups = [g for g in self.group_manager.groups_by_id if not g.is_mamba_all]
        state_groups = [g for g in self.group_manager.groups_by_id if g.is_mamba_all]

        def append_hits(hits, key, src, dst, length, groups):
            # Keep the original contiguous descriptors with recomputation disabled.
            if not recompute and not adaptive:
                hits.append(LoadChunkMeta(key, src, dst, length, groups))
                return
            for index in range(length // block_size):
                offset = index * block_size
                block_groups = []
                for group in groups:
                    page, within = divmod(group.source_offset + offset, group.block_size)
                    page_key = group.block_ids[page]
                    entry = None
                    if self.group_manager.groups_by_id[group.group_id].is_mamba_all:
                        if adaptive:
                            if within:
                                entry = self._logical_endpoint_key(page_key, within)
                            else:
                                entry = group.block_ids[page - 1] if page else group.entry_key
                        if logical:
                            page_key = self._logical_endpoint_key(page_key, within + block_size)
                    block_groups.append(replace(group, block_ids=(page_key,), source_offset=within, entry_key=entry))
                hits.append(LoadChunkMeta(
                    key, src + offset, dst + offset, block_size, tuple(block_groups),
                    recompute_until=dst + offset + recompute,
                    reuse_block_size=block_size if logical else 0,
                ))

        fa_hits, mamba_hits = [], []
        # 相同 chunk hash 只检查一次，位置沿用索引中记录的最后一次出现。
        for key in dict.fromkeys(current.chunk_hash_ids):
            # The winning cluster may also contain a chunk covered by HBM or UCM.
            if key not in old.chunk_lens or current.chunk_start_positions[key] < prefix_len:
                continue
            source_origin = old.chunk_start_positions[key]
            src, source_end = full_source_block_range(
                source_origin, min(current.chunk_lens[key], old.chunk_lens[key]), alignment,
            )
            # Keep the same content offset on the target, which can be unaligned.
            dst = current.chunk_start_positions[key] + (src - source_origin)
            length = source_end - src
            if length and (alignment > block_size or adaptive):
                # The old GDN plan never jumped over the page containing
                # the logits token. Exclude it before budgeting as well.
                prompt_length = getattr(request, "num_prompt_tokens", len(request.all_token_ids))
                if dst + length >= prompt_length:
                    length = max(0, (prompt_length - 1 - dst) // alignment * alignment)
            if not length:
                continue
            # K/V 加载范围和 GDN 跳过范围分别检查，缺失状态不能发布跳过。
            length, groups = verify_range(key, src, length, fa_groups)
            if not length:
                continue
            fa_start = len(fa_hits)
            append_hits(fa_hits, key, src, dst, length, groups)
            # GDN 只取 FA 成功范围内的完整源 blocks，目标位置可以带块内偏移。
            # A missing GDN block leaves FA metadata available for step validation.
            mamba_length, groups = verify_range(key, src, length, state_groups)
            if mamba_length:
                state_start = len(mamba_hits)
                append_hits(mamba_hits, key, src, dst, mamba_length, groups)
                if reuse_plan is not None:
                    reuse_plan.matched_tokens += mamba_length
                    if not adaptive:
                        reuse_plan.planned_tokens += recompute * (mamba_length // block_size)
                if adaptive:
                    # Plan once before prefill clipping. Both paths must use the
                    # same absolute cuts, including when the target is shifted.
                    blocks = mamba_hits[state_start:]
                    scores = []
                    for block in blocks:
                        endpoint = min(block.groups, key=lambda group: group.group_id).block_ids[0]
                        scores.append(self._head_scores.get(endpoint))
                    budget = math.floor(self._head_ratio * mamba_length)
                    heads = allocate_chunk_heads(scores, self._head_cuts, budget)
                    planned_fa, planned_gdn = [], []
                    for i, (block, head) in enumerate(zip(blocks, heads)):
                        if head == block_size:
                            continue  # Full computation needs neither FA nor GDN loads.
                        cut = block.destination_start + head
                        planned_gdn.append(replace(block, recompute_until=cut))
                        planned_fa.append(replace(fa_hits[fa_start + i], recompute_until=cut))
                    mamba_hits[state_start:] = planned_gdn
                    fa_hits[fa_start:fa_start + len(blocks)] = planned_fa
                    if reuse_plan is not None:
                        reuse_plan.planned_tokens += sum(heads)
                        reuse_plan.scored_blocks += len(scores) - scores.count(None)
                        counts = reuse_plan.planned_heads
                        for head in heads:
                            counts[head] = counts.get(head, 0) + 1
        if logical and fa_hits:
            return self._validate_logical_hits(fa_hits, mamba_hits, reuse_plan)
        return fa_hits, mamba_hits

    def _validate_logical_hits(self, fa_hits, mamba_hits, reuse_plan):
        """Check independent logical pages before a hit restricts cache writes.

        A prefix lookup cannot detect holes among the separately stored GDN
        endpoints. Keep later valid pairs and their original absolute cuts.
        """
        fa_by_start = {(b.chunk_hash, b.destination_start): b for b in fa_hits}
        pairs = []
        for block in mamba_hits:
            fa = fa_by_start.get((block.chunk_hash, block.destination_start))
            head = block.recompute_until - block.destination_start
            if fa is None or (not head and block.source_start and any(g.entry_key is None for g in block.groups)):
                if reuse_plan is not None:
                    reuse_plan.cache_fallback_tokens += block.length - head
                continue
            keys = [key for group in fa.groups for key in group.block_ids]
            for group in block.groups:
                endpoint = group.block_ids[0]
                keys.append(endpoint)
                if head:
                    keys.append(self._recompute_checkpoint_key(endpoint, head))
                elif block.source_start:
                    # A zero head needs the previous source state except at BOS.
                    keys.append(group.entry_key)
            pairs.append((fa, block, keys))
        if not pairs:
            return [], []

        # One exact lookup for the whole request, including the TP shards that
        # workers will read. lookup_all also masks previously reported misses.
        rank0 = dict.fromkeys(key for _, _, keys in pairs for key in keys)
        shards = {key: [key, *(hasher(key) for hasher in self._other_rank_hashers)] for key in rank0}
        scoped = [key for group in shards.values() for key in group]
        width = 1 + len(self._other_rank_hashers)
        try:
            ready = self._rank_consistency.lookup_all(self.store, scoped)
            if len(ready) != len(scoped):
                raise ValueError("incomplete KVB logical lookup")
            present = {key for i, key in enumerate(rank0) if all(ready[i * width : (i + 1) * width])}
        except Exception as exc:
            logger.warning("KVB logical lookup failed, computing affected blocks: %s", exc)
            _record_counter("connector_lookup_errors_total")
            present = set()

        valid_fa, valid_gdn, hot = [], [], set()
        for fa, block, keys in pairs:
            if present.issuperset(keys):
                valid_fa.append(fa)
                valid_gdn.append(block)
                hot.update(keys)
            elif reuse_plan is not None:
                # Count only the additional computation beyond the planned head.
                reuse_plan.cache_fallback_tokens += block.destination_start + block.length - block.recompute_until
        if hot:
            # Cache-buffer hits bypass POSIX lookup. Refresh their backing
            # files too. This is a heat hint, never a guarantee against eviction.
            try:
                self.store.prefetch([shard for key in hot for shard in shards[key]])
            except Exception as exc:
                logger.debug("KVB logical hotness update failed: %s", exc)
        # A GC pass can still race the lookup. Workers retain the per-block
        # load checks and TP agreement before publishing any reuse masks.
        return valid_fa, valid_gdn

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        meta = self.requests_meta.get(request.request_id)
        point = getattr(meta, "end_prefix_load", None)
        if point is not None and num_external_tokens == point.tokens - meta.end_prefix_hbm_tokens:
            rid = request.request_id
            request.num_external_computed_tokens = point.tokens
            self._end_prefix_waiting[rid] = request
            self._end_prefix_dispatch[rid] = KVBRequestDispatchMeta(
                load_block_ids=([], []), dump_block_ids=([], []),
                group_vllm_block_ids=meta.group_vllm_block_ids,
                end_prefix_load=point,
                load_async=True,
            )

    def update_connector_output(self, connector_output):
        super().update_connector_output(connector_output)
        worker = getattr(connector_output, "kv_connector_worker_meta", None)
        for key, attempt in getattr(worker, "end_writes_done", {}).items():
            if self._pending_end_saves.get(key) == attempt:
                self._pending_end_saves.pop(key)
        shards = getattr(worker, "prefix_d_shards", None)
        if shards and self._head_ratio:
            self._record_prefix_d(shards)
        for rid, loaded in getattr(worker, "end_prefix_loads", {}).items():
            request = self._end_prefix_waiting.pop(rid, None)
            if request is None:
                continue
            request._ucm_end_prefix_pending = None
            if request.is_finished():
                continue
            meta = self.requests_meta[rid]
            if loaded:
                request._ucm_end_prefix_resumed = True
                point = meta.end_prefix_load
                meta.token_processed = point.tokens
                meta.reuse_plan.end_tokens = point.tokens
                meta.end_prefix_load = None
                meta.end_prefix_resumed = True
                meta.total_hit_block_num = meta.hbm_hit_block_num = 0
                meta.cache_write_limit = limit_kvb_cache_writes(request, 0)
                logger.debug(
                    "KVB END hit request=%s tokens=%d hbm_candidate_tokens=%d private_pages=True "
                    "block=%d offset=%d key=%s",
                    rid, meta.token_processed, meta.end_prefix_hbm_tokens,
                    *divmod(point.tokens, self.block_size), point.key.hex(),
                )
            else:
                request._ucm_end_prefix_rejected_key = meta.end_prefix_load.key
                request._ucm_end_prefix_load_failed = True
                self.requests_meta.pop(rid, None)
                logger.debug("KVB END fallback request=%s reason=load_failure", rid)

    def build_connector_meta(self, scheduler_output):
        """注册已产生输出的 cluster，再由父类汇总本轮请求的 dispatch。"""
        cached = scheduler_output.scheduled_cached_reqs
        if isinstance(cached, list):
            entries = ((r.req_id, getattr(r, "num_output_tokens", 0)) for r in cached)
        else:
            entries = zip(
                cached.req_ids,
                getattr(cached, "num_output_tokens", [0] * len(cached.req_ids)),
            )
        for request_id, outputs in entries:
            meta = self.requests_meta.get(request_id)
            # 请求首次产生输出后才登记 cluster，重复登记由索引去重。
            if outputs > 0 and isinstance(meta, KVBRequestMeta) and meta.cache_write_limit is None:
                self.kv_cluster_map.insert_cluster(meta.new_kv_cluster)
        metadata = super().build_connector_meta(scheduler_output)
        if self._end_prefix_dispatch:
            metadata.request_meta.update(self._end_prefix_dispatch)
            self._end_prefix_dispatch.clear()
        if self.kvb_async_end_save:
            # A pending key is only a candidate for the existing two-phase
            # END load. Only a validated commit can actually advance prefill.
            for dispatch in metadata.request_meta.values():
                if dispatch.end_prefix_save is not None:
                    key = dispatch.end_prefix_save.key
                    self._pending_end_saves[key] = dispatch.end_prefix_attempt
                    self._pending_end_saves.move_to_end(key)
                    if len(self._pending_end_saves) > MAX_CLUSTER_NUM:
                        self._pending_end_saves.popitem(last=False)
        return metadata

    @staticmethod
    def _append_block_range(
        dst_ucm_ids: list[bytes],
        dst_vllm_ids: list[int],
        dst_group_ids: list[int],
        src_ucm_ids: list[bytes],
        src_vllm_ids: list[int],
        start_block: int,
        end_block: int,
        *,
        request_id: str,
        group_id: int,
        reason: str,
        skip_null_blocks: bool = False,
    ) -> None:
        """校验存储 hash 与物理 block 映射等长，再追加指定区间。"""
        if start_block >= end_block:
            return

        ucm_slice = src_ucm_ids[start_block:end_block]
        vllm_slice = src_vllm_ids[start_block:end_block]
        if (
            start_block < 0
            or len(ucm_slice) != end_block - start_block
            or len(vllm_slice) != end_block - start_block
        ):
            raise RuntimeError(
                "Mamba all-mode dispatch range mismatch: "
                f"request_id={request_id}, group_id={group_id}, reason={reason}, "
                f"range=[{start_block}, {end_block}), "
                f"ucm_blocks={len(ucm_slice)}, vllm_blocks={len(vllm_slice)}"
            )

        previous_count = len(dst_ucm_ids)
        if skip_null_blocks:
            extend_non_null(dst_ucm_ids, dst_vllm_ids, ucm_slice, vllm_slice)
        else:
            dst_ucm_ids.extend(ucm_slice)
            dst_vllm_ids.extend(vllm_slice)
        dst_group_ids.extend([group_id] * (len(dst_ucm_ids) - previous_count))

    def _generate_hla_dispatch_meta(
        self,
        req_meta: HLARequestMeta,
        new_tokens: int,
        new_vllm_block_ids_per_group: tuple[list[int], ...],
        need_load: bool = True,
        request_id: str = "",
        incoming_block_ids_are_full: bool = False,
    ) -> KVBRequestDispatchMeta:
        """生成单请求本 step 的前缀加载、保存及 chunk 复用候选计划。"""
        manager: KVBHybridGroupManager | None = self.group_manager  # type: ignore[assignment]
        assert manager is not None

        if len(new_vllm_block_ids_per_group) != manager.num_groups:
            raise ValueError(
                f"new block group count={len(new_vllm_block_ids_per_group)} "
                f"does not match connector groups={manager.num_groups}"
            )

        # 请求保留完整物理表；传入完整表时替换，传入新增尾部时追加。
        for gid in range(manager.num_groups):
            incoming = list(new_vllm_block_ids_per_group[gid])
            existing = req_meta.group_vllm_block_ids[gid]
            if incoming_block_ids_are_full or not existing:
                req_meta.group_vllm_block_ids[gid] = incoming
            elif incoming:
                suffix_len = len(incoming)
                if existing[-suffix_len:] != incoming:
                    existing.extend(incoming)

        load_ucm_ids: list[bytes] = []
        load_vllm_ids: list[int] = []
        load_group_ids: list[int] = []
        dump_ucm_ids: list[bytes] = []
        dump_vllm_ids: list[int] = []
        dump_group_ids: list[int] = []

        block_size = manager.block_size
        external_hit_lcm_blocks = (
            req_meta.total_hit_block_num - req_meta.hbm_hit_block_num
        )
        hbm_hit_tokens = req_meta.hbm_hit_block_num * block_size
        total_hit_tokens = req_meta.total_hit_block_num * block_size

        # 只加载本地 HBM 命中终点之后、外部总命中终点之前的 prefix。
        if need_load and external_hit_lcm_blocks > 0:
            # 加载列表先放 FA，再放 Mamba all-mode 状态。
            for group in manager.full_attn_groups:
                self._append_block_range(
                    load_ucm_ids,
                    load_vllm_ids,
                    load_group_ids,
                    req_meta.group_ucm_block_ids[group.group_id],
                    req_meta.group_vllm_block_ids[group.group_id],
                    hbm_hit_tokens // group.block_size,
                    total_hit_tokens // group.block_size,
                    request_id=request_id,
                    group_id=group.group_id,
                    reason="load-attention",
                )

            # 加载所有命中的 Mamba blocks，保留后续 HBM 前缀复用所需的逐块状态。
            for group in manager.state_groups:
                self._append_block_range(
                    load_ucm_ids,
                    load_vllm_ids,
                    load_group_ids,
                    req_meta.group_ucm_block_ids[group.group_id],
                    req_meta.group_vllm_block_ids[group.group_id],
                    hbm_hit_tokens // group.block_size,
                    total_hit_tokens // group.block_size,
                    request_id=request_id,
                    group_id=group.group_id,
                    reason="load-mamba-all",
                    skip_null_blocks=True,
                )

        # 保存本步补齐的 blocks，末尾未完成的 block 留待后续 step。
        if req_meta.token_processed < req_meta.num_token_ids:
            dump_start = req_meta.token_processed
            dump_end = min(
                req_meta.token_processed + new_tokens,
                req_meta.num_token_ids,
            )
            if req_meta.cache_write_limit is not None:
                dump_end = min(dump_end, req_meta.cache_write_limit)

            for group in manager.full_attn_groups:
                self._append_block_range(
                    dump_ucm_ids,
                    dump_vllm_ids,
                    dump_group_ids,
                    req_meta.group_ucm_block_ids[group.group_id],
                    req_meta.group_vllm_block_ids[group.group_id],
                    dump_start // group.block_size,
                    dump_end // group.block_size,
                    request_id=request_id,
                    group_id=group.group_id,
                    reason="dump-attention",
                )

            # all-mode 算子把每个已完成 block 的末尾状态写入对应物理槽位。
            for group in manager.state_groups:
                self._append_block_range(
                    dump_ucm_ids,
                    dump_vllm_ids,
                    dump_group_ids,
                    req_meta.group_ucm_block_ids[group.group_id],
                    req_meta.group_vllm_block_ids[group.group_id],
                    dump_start // group.block_size,
                    dump_end // group.block_size,
                    request_id=request_id,
                    group_id=group.group_id,
                    reason="dump-mamba-all",
                    skip_null_blocks=True,
                )

        step_start = req_meta.token_processed
        step_end = min(step_start + new_tokens, req_meta.num_token_ids)
        logits_limit = req_meta.num_token_ids - 1
        end_prefix_resumed = req_meta.end_prefix_resumed and step_start < step_end
        allow_unaligned_step = (
            end_prefix_resumed
            and req_meta.cache_write_limit is not None
            and req_meta.cache_write_limit <= step_start
        )
        chunks = build_step_chunk_metadata(
            getattr(req_meta, "load_chunk_meta", []), step_start, min(step_end, logits_limit), 1,
            honor_recompute=True,
        )
        mamba_chunks = build_step_mamba_chunk_metadata(
            getattr(req_meta, "mamba_load_chunk_meta", []),
            step_start,
            step_end,
            self.kvb_reuse_block_size,
            logits_limit,
            allow_unaligned_step=allow_unaligned_step,
        )
        # GDN 提前组合时只预留超出本步的 K/V，不要求下一整个目标块。
        future_fa = []
        for chunk in mamba_chunks:
            first = chunk.destination_start + chunk.output_offset
            if step_start <= max(first, chunk.recompute_until) < step_end < first + chunk.output_length:
                future_fa.extend(
                    build_step_chunk_metadata(
                        [
                            fa
                            for fa in getattr(req_meta, "load_chunk_meta", [])
                            if fa.chunk_hash == chunk.chunk_hash
                        ],
                        step_end,
                        first + chunk.output_length,
                        1, honor_recompute=True,
                    )
                )
        # 推进 scheduler 已下发计划的位置，尚不代表 worker 已完成计算。
        req_meta.token_processed += new_tokens

        save_point = req_meta.end_prefix_save
        if save_point is not None and not step_start < save_point.tokens <= step_end:
            save_point = None
        tail_pages = ()
        cluster = req_meta.new_kv_cluster
        if cluster and cluster.kvcluster_info.tail_keys and req_meta.cache_write_limit is None:
            tail = req_meta.num_token_ids % block_size
            tail_end = req_meta.num_token_ids - tail % self.kvb_reuse_block_size
            if step_start < tail_end <= step_end:
                tail_pages = tuple(
                    (group.group_id, cluster.kvcluster_info.tail_keys[group.group_id], tail_end)
                    for group in manager.full_attn_groups
                )
        score_targets = {}
        checkpoints = self._recompute_checkpoint_plan(req_meta, step_start, step_end, score_targets)
        plan = None
        if step_start < step_end == req_meta.num_token_ids and self.chunk_end_token_ids:
            plan = getattr(req_meta, "reuse_plan", None)
            if plan is not None:
                plan.prompt_tokens = plan.prompt_tokens or req_meta.num_token_ids
                # A resumed END already covers the ordinary HBM/external prefix.
                plan.prefix_tokens = max(plan.end_tokens, total_hit_tokens)
        return KVBRequestDispatchMeta(
            load_block_ids=(load_ucm_ids, load_vllm_ids),
            dump_block_ids=(dump_ucm_ids, dump_vllm_ids),
            load_group_ids=load_group_ids,
            dump_group_ids=dump_group_ids,
            load_chunk_meta=chunks,
            mamba_load_chunk_meta=mamba_chunks,
            group_vllm_block_ids=[list(ids) for ids in req_meta.group_vllm_block_ids],
            fa_lookahead_chunk_meta=future_fa,
            reset_kvb_state=incoming_block_ids_are_full,
            timing_prefill=step_start < step_end and bool(self.chunk_end_token_ids),
            cache_write_limit=req_meta.cache_write_limit,
            private_prefill=(
                req_meta.cache_write_limit is not None
                and step_end > max(step_start, req_meta.cache_write_limit)
            ),
            end_prefix_save=save_point,
            end_prefix_resumed=end_prefix_resumed,
            end_prefix_attempt=uuid4().bytes if save_point is not None else b"",
            recompute_checkpoints=checkpoints,
            prefix_d_targets=score_targets,
            reuse_plan=plan,
            tail_pages=tail_pages,
        )

    def _logical_endpoint_key(self, physical_key, end_offset):
        if end_offset == self.block_size:
            return physical_key
        return self.request_hasher((
            KVB_LOGICAL_FORMAT, self.block_size, self.kvb_reuse_block_size, physical_key, end_offset,
        ))

    def _recompute_checkpoint_key(self, block_key, offset):
        # The scheduler publishes rank-0 keys. Workers rebuilding them from
        # source blocks must use the same hash before applying TP scoping.
        if getattr(self, "kvb_reuse_block_size", None) and self.kvb_reuse_block_size < self.block_size:
            return self._rank0_checkpoint_hasher((
                KVB_LOGICAL_FORMAT, b"cut", self.block_size, self.kvb_reuse_block_size, block_key, offset,
            ))
        return self._rank0_checkpoint_hasher((KVB_RECOMPUTE_CHECKPOINT, block_key, offset))

    def _recompute_checkpoint_store_key(self, key):
        return self.request_hasher(key) if self.tp_rank % self.tp_size else key

    def _recompute_checkpoint_plan(self, request, start, end, score_targets=None):
        cluster = getattr(request, "new_kv_cluster", None)
        recompute = self.kvb_recompute_tokens
        block_size = getattr(self, "kvb_reuse_block_size", self.block_size)
        adaptive = bool(getattr(self, "_head_ratio", 0))
        if cluster is None or (not adaptive and not 0 < recompute < block_size):
            return {}
        if request.cache_write_limit is not None:
            end = min(end, request.cache_write_limit)
        info = cluster.kvcluster_info
        alignment = getattr(self, "kvb_reuse_alignment", block_size)
        # Plan cuts and endpoints independently: a step can end between them.
        points, score_points = set(), set()
        internal = [c for c in getattr(self, "_head_cuts", (recompute,)) if 0 < c < block_size]
        for key, origin in info.chunk_start_positions.items():
            first, last = full_source_block_range(origin, info.chunk_lens[key], alignment)
            if adaptive and first < last and start < first <= end and first % self.block_size:
                points.add(first)  # Entry for a zero head inside a partial source page.
            for base in range(max(first, start // block_size * block_size), min(last, end), block_size):
                for offset in internal:
                    if start < base + offset <= end:
                        points.add(base + offset)
                endpoint = base + block_size
                if start < endpoint <= end:
                    if adaptive:
                        score_points.add(endpoint)
                    if endpoint % self.block_size:
                        points.add(endpoint)
        result = {}
        for cut in sorted(points | score_points):
            keys = []
            for group in self.group_manager.state_groups:
                block, offset = divmod(cut - 1, group.block_size)
                hashes = request.group_ucm_block_ids[group.group_id]
                if block < len(hashes):
                    key = hashes[block]
                elif block == len(hashes) and getattr(info, "tail_keys", ()):
                    key = info.tail_keys[group.group_id]
                else:
                    continue
                if block_size < self.block_size:
                    key = self._logical_endpoint_key(key, (offset // block_size + 1) * block_size)
                if cut % block_size:
                    key = self._recompute_checkpoint_key(key, cut % block_size)
                keys.append((group.group_id, key))
            if keys and cut in score_points and score_targets is not None:
                score_targets[cut] = min(keys)[1]
            if keys and cut in points:
                result[cut] = tuple(keys)
        return result

    def _finish_kvb_write(self, write, *, publish=True):
        """Consume the task before releasing its event or reusing any of its slots."""
        success = False
        try:
            if write.task is not None:
                if write.end is None:
                    self._rank_consistency.wait_dump(write.task)
                else:
                    self.store.wait(write.task)
                success = True
        except Exception as exc:
            logger.warning("KVB async dump failed for %s: %s", write.requests, exc)
        finally:
            if write.event:
                self.device.destroy_event_handle(write.event)
        if write.end is None:
            self._rank_consistency.finish_dump(write.requests)
            return
        if not publish:
            return  # shutdown cannot assume other TP ranks are still alive
        agreed = self._get_tp_agreed_reuse_flags([success])[0]
        if self.tp_rank % self.tp_size:
            return
        self._end_writes_done[write.end.key] = write.attempt
        if agreed:
            # The commit record was staged before the data event. It must
            # remain invisible to readers until all ranks completed the data.
            try:
                ptrs = self.kv_cache_layout_kvb.extract_block_addrs([write.stop - 1])
                task = self.store.dump_data([write.end.key], [0], ptrs, 0)
                self.store.wait(task)
            except Exception as exc:
                logger.warning("KVB END commit failed for %s: %s", write.requests, exc)

    def _progress_kvb_writes(
        self, *, poll=False, requests=(), keys=(), slots=None, readers=(), checkpoints_only=False
    ):
        """Poll at step boundaries or fence only conflicting reads/writes."""
        pending = getattr(self, "_kvb_writes", None)
        if not pending:
            return
        ready = []
        for write in pending:
            required = (
                ((not checkpoints_only or write.end is None) and not write.requests.isdisjoint(requests))
                or not write.keys.isdisjoint(keys)
                or (slots is not None and write.first < slots[1] and slots[0] < write.stop)
            )
            if poll and not required:
                try:
                    required = write.task is None or self.store.check(write.task)
                except Exception as exc:
                    logger.warning("KVB dump check failed, waiting for completion: %s", exc)
                    required = True
            ready.append(required)
        if poll and self.tp_size > 1:
            # Every rank must retire the same slots and enter END collectives
            # in identical order, even if one rank's submission failed.
            ready = self._get_tp_agreed_reuse_flags(ready)
        for write, done in zip(tuple(pending), ready):
            if not done:
                continue
            started = time.perf_counter()
            self._finish_kvb_write(write)
            pending.remove(write)
            elapsed = (time.perf_counter() - started) * 1000
            if not poll and self.tp_rank % self.tp_size == 0:
                for rid in readers:
                    self._write_stats.setdefault(rid, [0, 0.0])[1] += elapsed

    def _reserve_kvb_write(self, count, requests, keys):
        """Prefer high slots, leaving the low end available for concurrent reads."""
        limit = self.kv_cache_layout_kvb.load_num_blocks
        if not 0 < count <= limit:
            raise ValueError("KVB write exceeds staging capacity")
        self._progress_kvb_writes(keys=keys, readers=requests)
        stop = limit
        for write in sorted(self._kvb_writes, key=lambda w: -w.first):
            if stop - write.stop >= count:
                break
            stop = write.first
        if stop < count:
            stop = limit
            self._progress_kvb_writes(slots=(stop - count, stop), readers=requests)
        return _KVBWrite(stop - count, stop, requests, keys)

    def _end_prefix_io(self, keys, *, write):
        staging = self.kv_cache_layout_kvb
        pointers = staging.extract_block_addrs(range(len(keys)))
        self.device.synchronize()
        if write:
            task = self.store.dump_data(keys, [0] * len(keys), pointers, 0)
        else:
            task = self.store.load_data(keys, [0] * len(keys), pointers)
        self.store.wait(task)

    def _end_page_count(self, point):
        count = 0
        for group in self._kv_cache_config.kv_cache_groups:
            size = block_size_from_kv_cache_spec(group.kv_cache_spec)
            count += (point.tokens - 1) // size + 1 if _is_full_attention_group(group.kv_cache_spec) else 1
        return count

    def _transfer_end_prefix_pages(self, request, point, attempt, states=None, *, pending=None):
        """Use the registered page layout and copy only live components."""
        write = states is not None
        staging = self.kv_cache_layout_kvb
        pages = []
        for gid, group in enumerate(self._kv_cache_config.kv_cache_groups):
            size = block_size_from_kv_cache_spec(group.kv_cache_spec)
            tail = (point.tokens - 1) // size
            table = request.group_vllm_block_ids[gid]
            is_fa = _is_full_attention_group(group.kv_cache_spec)
            for block in range(0 if is_fa else tail, tail + 1):
                slot = table[block]
                if not 0 < slot < self._kv_cache_config.num_blocks:
                    raise ValueError("invalid KVB END physical slot")
                key = self.request_hasher((point.key, attempt, gid, block))
                length = min(size, point.tokens - block * size)
                pages.append((key, group.layer_names, is_fa, slot, length))

        for start in range(0, len(pages), staging.load_num_blocks):
            batch = pages[start : start + staging.load_num_blocks]
            keys = [page[0] for page in batch]
            base = pending.first if pending is not None else 0
            if pending is not None and len(pages) + 1 != pending.stop - pending.first:
                raise ValueError("Invalid END staging reservation")
            if write:
                # Clear rank zero's commit slot in the same launch as data.
                stop = pending.stop if pending is not None and self.tp_rank % self.tp_size == 0 else base + len(batch)
                for buffer in staging.buffers:
                    buffer[base:stop].zero_()
            else:
                self._end_prefix_io(keys, write=False)
            for index, (_, names, is_fa, slot, length) in enumerate(batch, base):
                for name in names:
                    for component, tensor in enumerate(self.kv_caches[name][:2]):
                        view = staging.tensor_view(tensor)[index]
                        if is_fa:
                            live = tensor[slot, :length]
                            view = view[:length]
                        else:
                            live = states[name][component] if write else tensor[slot]
                        if write:
                            view.copy_(live)
                        else:
                            live.copy_(view)
            if pending is not None:
                if self.tp_rank % self.tp_size == 0:
                    self._stage_end_commit(point, attempt, pending.stop - 1, cleared=True)
                ptrs = staging.extract_block_addrs(range(base, base + len(batch)))
                pending.event = self._get_dump_event_handle()
                pending.task = self.store.dump_data(keys, [0] * len(keys), ptrs, pending.event)
                return len(pages) * self.block_data_size
            if write:
                self._end_prefix_io(keys, write=True)
        self.device.synchronize()
        return len(pages) * self.block_data_size

    def _stage_end_commit(self, point, attempt, slot, *, cleared=False):
        data = END_PREFIX_COMMIT.pack(END_PREFIX_FORMAT, point.tokens, attempt)
        buffers = self.kv_cache_layout_kvb.buffers
        if not cleared:
            for buffer in buffers:
                buffer[slot].zero_()
        buffers[0][slot, :len(data)].copy_(torch.tensor(list(data), dtype=torch.uint8), non_blocking=True)

    def _load_end_prefix(self, rid, request):
        point = request.end_prefix_load
        self._progress_kvb_writes(keys={point.key}, slots=(0, self._end_page_count(point)), readers={rid})
        record = torch.zeros(END_PREFIX_COMMIT.size, dtype=torch.uint8)
        try:
            if self.tp_rank % self.tp_size == 0:
                self._end_prefix_io([point.key], write=False)
                record.copy_(self.kv_cache_layout_kvb.buffers[0][0, :record.numel()])
        except Exception as exc:  # noqa: BLE001 - report a failed remote load on every rank
            logger.warning("KVB END commit load failed request=%s error=%s", rid, exc)
        if self.tp_size > 1:
            from vllm.distributed import get_tp_group

            group = get_tp_group()
            torch.distributed.broadcast(record, src=group.ranks[0], group=group.cpu_group)
        ready = False
        try:
            magic, tokens, attempt = END_PREFIX_COMMIT.unpack(bytes(record.tolist()))
            if magic == END_PREFIX_FORMAT and tokens == point.tokens:
                read_bytes = self._transfer_end_prefix_pages(request, point, attempt)
                logger.debug("KVB END read request=%s tokens=%d bytes=%d", rid, tokens, read_bytes)
                ready = True
        except Exception as exc:  # noqa: BLE001 - the scheduler will retry without the snapshot
            logger.warning("KVB END data load failed request=%s error=%s", rid, exc)
        return self._get_tp_agreed_reuse_flags([ready])[0]

    def _mark_prefix_load_failed(self, rid, request, metric):
        self._record_load_error(metric, request.load_block_ids[1])
        self._connector_worker_meta.mark_failed(rid)

    def _load_prefix(self, metadata):
        """Load prefix blocks using the group IDs in KVB dispatch metadata."""
        requests = [
            (rid, request)
            for rid, request in metadata.request_meta.items()
            if request.load_block_ids[0]
        ]
        if not requests:
            return

        self.device.synchronize()
        start = time.perf_counter()
        layout = self.kv_cache_layout
        pending = []
        for rid, request in requests:
            keys, slots = request.load_block_ids
            rank0_keys, scoped, slots = self._scope_blocks(
                keys, slots, 0, is_dump=False
            )
            groups = request.load_group_ids
            try:
                ptrs = layout.extract_block_addrs(slots, groups)
                task = self._rank_consistency.submit_load(
                    self.store, {rid: rank0_keys}, scoped, [0] * len(scoped), ptrs
                )
                pending.append((rid, task, groups))
            except Exception as exc:  # noqa: BLE001 - mark store load failure for vLLM
                self._mark_prefix_load_failed(
                    rid, request, "connector_load_submit_errors_total"
                )
                logger.warning("KVB prefix load submission failed for %s: %s", rid, exc)

        requests_loaded = blocks_loaded = bytes_loaded = 0
        for rid, task, groups in pending:
            try:
                self._rank_consistency.wait_load(task)
            except Exception as exc:  # noqa: BLE001 - wait for the remaining requests
                self._mark_prefix_load_failed(
                    rid, metadata.request_meta[rid], "connector_load_wait_errors_total"
                )
                logger.warning("KVB prefix load failed for %s: %s", rid, exc)
                continue
            requests_loaded += 1
            blocks_loaded += len(groups)
            bytes_loaded += sum(layout.direct_group_bytes[gid] for gid in groups)
        duration_ms = (time.perf_counter() - start) * 1000
        timing = getattr(self, "_step_timing", None)
        if timing is not None:
            owners = [rid for rid, _ in requests]
            timing.add("load", owners, duration_ms)
            timing.add("prefix_io", owners, duration_ms)
        ucmmetrics.update_stats(
            {
                "load_requests_num": requests_loaded,
                "load_blocks_num": blocks_loaded,
                "load_duration": duration_ms,
                "load_speed": bytes_loaded / max(duration_ms, 1) / 1024 / 1024,
                "load_bytes_total": bytes_loaded,
            }
        )

    def _save_prefix(self, metadata):
        """Batch prefix dumps using the group IDs in KVB dispatch metadata."""
        keys, slots, groups = [], [], []
        keys_by_request = {}
        for rid, request in metadata.request_meta.items():
            request_keys, request_slots = request.dump_block_ids
            if not request_keys:
                continue
            rank0_keys, scoped, request_slots = self._scope_blocks(
                request_keys, request_slots, 0, is_dump=True
            )
            keys_by_request[rid] = set(rank0_keys)
            keys.extend(scoped)
            slots.extend(request_slots)
            groups.extend(request.dump_group_ids)
        if not keys:
            return

        # finish_dump is request-scoped, including earlier checkpoint batches.
        self._progress_kvb_writes(requests=keys_by_request, readers=keys_by_request, checkpoints_only=True)
        event = 0
        layout = self.kv_cache_layout
        start = time.perf_counter()
        try:
            ptrs = layout.extract_block_addrs(slots, groups)
            event = self._get_dump_event_handle()
            task = self._rank_consistency.submit_dump(
                self.store, keys_by_request, keys, [0] * len(keys), ptrs, event
            )
            self._rank_consistency.wait_dump(task)
        except Exception as exc:  # noqa: BLE001 - a failed dump is a future miss
            logger.warning("KVB prefix dump failed: %s", exc)
            return
        finally:
            if event:
                self.device.destroy_event_handle(event)
            self._rank_consistency.finish_dump(set(keys_by_request))
        ucmmetrics.update_stats(
            {
                "save_duration": (time.perf_counter() - start) * 1000,
                "save_bytes_total": sum(
                    layout.direct_group_bytes[gid] for gid in groups
                ),
            }
        )

    def _stage_prefix_d(self, metadata):
        """Score complete logical blocks, including those ending on physical page boundaries."""
        failed = getattr(self._connector_worker_meta, "load_failed_reqs", ())
        targets = [
            (request.group_vllm_block_ids, position, key)
            for rid, request in sorted(metadata.request_meta.items()) if rid not in failed
            for position, key in getattr(request, "prefix_d_targets", {}).items()
        ]
        if not targets:
            return
        size = self.kvb_reuse_block_size
        groups = [
            (gid, group.layer_names) for gid, group in enumerate(self._kv_cache_config.kv_cache_groups)
            if _is_mamba_all_group(group.kv_cache_spec)
        ]
        keys, rows = [], []
        for tables, position, key in targets:
            page, start = divmod(position - size, self.block_size)
            parts = []
            for gid, names in groups:
                if page >= len(tables[gid]) or not 0 < tables[gid][page] < self._kv_cache_config.num_blocks:
                    break
                slot = tables[gid][page]
                parts.extend(self.kv_caches[name][2][slot, start : start + size] for name in names)
            else:
                if parts:
                    keys.append(key)
                    rows.append(torch.cat(parts, dim=1))
        if not rows:
            return
        # Reset the scan at EACH logical block. No K/V gather or scoring on a hit.
        logs = torch.stack(rows).float().cumsum(dim=1)
        heads = logs.size(-1)
        # The two P90 interpolation neighbours are in the largest
        # ceil((global_heads - 1) / 10) + 1 values, even if all on one rank.
        keep = min(heads, 1 + math.ceil((heads * self.tp_size - 1) / 10))
        tail = torch.topk(logs, keep, dim=-1, sorted=False).values
        host = torch.empty(tail.shape, dtype=tail.dtype, device="cpu", pin_memory=tail.device.type != "cpu")
        host.copy_(tail, non_blocking=True)
        self._pending_prefix_d = (tuple(keys), heads, host)

    def _record_prefix_d(self, shards):
        """Merge TP summaries on the scheduler, retaining only gains keyed by source checkpoint."""
        if set(shards) != set(range(self.tp_size)):
            return
        keys = shards[0][0]
        if any(rank_keys != keys for rank_keys, _, _ in shards.values()):
            return
        gains = prefix_d_gains([(heads, data) for _, heads, data in shards.values()], self._head_cuts)
        for key, row in zip(keys, gains):
            if np.isfinite(row).all():
                self._head_scores[key] = tuple(row.tolist())
                self._head_scores.move_to_end(key)
                if len(self._head_scores) > MAX_CLUSTER_NUM:
                    self._head_scores.popitem(last=False)

    def _save_recompute_checkpoints(self, metadata, context):
        captured = getattr(context, "kvb_recompute_states", {})
        staging = self.kv_cache_layout_kvb
        pages = []
        for rid, request in sorted(metadata.request_meta.items()):
            for cut, keys in getattr(request, "recompute_checkpoints", {}).items():
                states = captured.get(rid, {}).get(cut, {})
                for gid, key in keys:
                    names = self._kv_cache_config.kv_cache_groups[gid].layer_names
                    pages.append((rid, gid, key, names, states, cut))
            for gid, key, position in getattr(request, "tail_pages", ()):
                names = self._kv_cache_config.kv_cache_groups[gid].layer_names
                pages.append((rid, gid, key, names, None, position))
        if getattr(self, "_head_ratio", 0):
            self._stage_prefix_d(metadata)
        if not pages:
            return
        failed = self._connector_worker_meta.load_failed_reqs

        def page_ready(rid, gid, key, names, states, position):
            if rid in failed:
                return False
            if position % self.kvb_reuse_block_size == 0:
                table = metadata.request_meta[rid].group_vllm_block_ids[gid]
                block = (position - 1) // self.block_size
                if block >= len(table) or not 0 < table[block] < self._kv_cache_config.num_blocks:
                    return False
            return states is None or all(
                name in states and self.kv_caches[name][1].dtype == torch.float32
                and (position % self.kvb_reuse_block_size != 0 or isinstance(states[name], tuple))
                for name in names
            )

        ready = self._get_tp_agreed_reuse_flags([page_ready(*page) for page in pages])
        pages = [page for page, accepted in zip(pages, ready) if accepted]
        # Scheduler-visible FA tails must be complete before publication.
        # Save them first so they don't force a wait on unrelated GDN cuts.
        if getattr(self, "kvb_async_checkpoint_save", False):
            batches = [
                ([p for p in pages if p[4] is None], False),
                ([p for p in pages if p[4] is not None], True),
            ]
        else:
            batches = [(pages, False)]
        for group, use_async in batches:
            for start in range(0, len(group), staging.load_num_blocks):
                self._dump_checkpoint_batch(metadata, group[start : start + staging.load_num_blocks], use_async)

    def _dump_checkpoint_batch(self, metadata, batch, use_async):
        staging = self.kv_cache_layout_kvb
        started = time.perf_counter()
        ptrs, keys, request_keys = [], [], defaultdict(set)
        owners = {row[0] for row in batch}
        self._progress_kvb_writes(requests=owners, readers=owners, checkpoints_only=True)
        pending = None
        if use_async:
            pending = self._reserve_kvb_write(len(batch), owners, {row[2] for row in batch})
        else:
            self._progress_kvb_writes(slots=(0, len(batch)), readers=owners)
        # Cuts arrive in position order with potentially interleaved GDN
        # groups. Place each group's slots together within the same dump.
        by_group = defaultdict(list)
        for rid, gid, key, names, states, position in batch:
            by_group[gid].append((rid, key, states, position))
        first = pending.first if pending is not None else 0
        for gid, rows in by_group.items():
            names = self._kv_cache_config.kv_cache_groups[gid].layer_names
            stop = first + len(rows)
            for col in staging.layout.group_columns[gid]:
                staging.buffers[col][first:stop].zero_()
            ptrs.extend(staging.extract_block_addrs(range(first, stop), gid))
            endpoints = []
            for slot, (rid, key, states, position) in enumerate(rows, first):
                request_keys[rid].add(key)
                keys.append(self._recompute_checkpoint_store_key(key))
                if position % self.kvb_reuse_block_size:
                    continue
                block, offset = divmod(position, self.block_size)
                source = metadata.request_meta[rid].group_vllm_block_ids[gid][block]
                if states is None:  # FA tail
                    for name in names:
                        for tensor in self.kv_caches[name][:2]:
                            staging.tensor_view(tensor)[slot, :offset].copy_(tensor[source, :offset])
                else:
                    endpoints.append((slot, source, offset, states))
            if rows[0][2] is not None:  # GDN cuts and logical endpoints
                for name in names:
                    conv, state, g = self.kv_caches[name]
                    dest = staging.tensor_view(state)[first:stop]
                    snapshots = [
                        s[0] if isinstance(s, tuple) else s
                        for s in (states[name] for _, _, states, _ in rows)
                    ]
                    if len(snapshots) == 1:
                        dest[0].copy_(snapshots[0])
                    else:
                        torch.stack(snapshots, out=dest)
                    if not endpoints:
                        continue
                    conv_view, g_view = staging.tensor_view(conv), staging.tensor_view(g)
                    for slot, source, offset, states in endpoints:
                        conv_view[slot].copy_(states[name][1])
                        region = slice(offset - self.kvb_reuse_block_size, offset)
                        g_view[slot, region].copy_(g[source, region])
            first = stop
        event = 0
        try:
            event = self._get_dump_event_handle()
            task = self._rank_consistency.submit_dump(
                self.store, request_keys, keys, [0] * len(keys), np.asarray(ptrs), event,
            )
            if pending is not None:
                pending.task = task
            else:
                self._rank_consistency.wait_dump(task)
        except Exception as exc:  # noqa: BLE001 - a missing sidecar uses a block checkpoint
            logger.warning("KVB recompute checkpoint dump failed: %s", exc)
        finally:
            if pending is not None:
                pending.event = event
                self._kvb_writes.append(pending)
                if self.tp_rank % self.tp_size == 0 and pending.task is not None:
                    for rid, saved in request_keys.items():
                        self._write_stats.setdefault(rid, [0, 0.0])[0] += len(saved)
            else:
                if event:
                    self.device.destroy_event_handle(event)
                self._rank_consistency.finish_dump(set(request_keys))
        logger.debug(
            "KVB RECOMPUTE checkpoint save pages=%d elapsed_ms=%.2f",
            len(batch), (time.perf_counter() - started) * 1000,
        )

    def wait_for_save(self):
        if not self._connector_metadata:
            return
        metadata = self._get_connector_metadata()
        timing = getattr(self, "_step_timing", None)
        if timing is not None:
            save_started = time.perf_counter()
        self._save_prefix(metadata)
        if timing is not None:
            prefix_ms = (time.perf_counter() - save_started) * 1000
        context = self._kvb_fa_context
        self._save_recompute_checkpoints(metadata, context)
        if timing is not None:
            elapsed = (time.perf_counter() - save_started) * 1000
            owners = [
                rid for rid, req in metadata.request_meta.items()
                if req.dump_block_ids[0] or getattr(req, "recompute_checkpoints", None)
                or getattr(req, "tail_pages", None) or getattr(req, "prefix_d_targets", None)
            ]
            timing.add("save", owners, elapsed)
            # This is a subset of save_ms. Charge the same shared interval to
            # every owner so the report can separate ordinary prefix I/O.
            if any(req.dump_block_ids[0] for req in metadata.request_meta.values()):
                timing.add("prefix_io", owners, prefix_ms)
        captured = getattr(context, "kvb_end_prefix_states", {})
        state_layers = {
            name for group in self._kv_cache_config.kv_cache_groups
            if _is_mamba_all_group(group.kv_cache_spec) for name in group.layer_names
        }
        for rid, request in metadata.request_meta.items():
            point = getattr(request, "end_prefix_save", None)
            if point is None:
                continue
            if timing is not None:
                end_started = time.perf_counter()
            attempt = request.end_prefix_attempt
            use_async = getattr(self, "kvb_async_end_save", False)
            states = captured.get(rid, {})
            failed = self._connector_worker_meta.load_failed_reqs
            ready = states.keys() == state_layers and rid not in failed
            if not self._get_tp_agreed_reuse_flags([ready])[0]:
                if use_async and self.tp_rank % self.tp_size == 0:
                    self._end_writes_done[point.key] = attempt
                logger.debug(
                    "KVB END save skipped request=%s tokens=%d reason=tp_state_not_ready "
                    "tp_rank=%d local_ready=%s missing_layers=%s prefix_load_failed=%s",
                    rid, point.tokens, self.tp_rank, ready,
                    sorted(state_layers - states.keys()), rid in failed,
                )
                if timing is not None:
                    timing.add("save", (rid,), (time.perf_counter() - end_started) * 1000)
                continue
            count = self._end_page_count(point)
            if use_async and count + 1 <= self.kv_cache_layout_kvb.load_num_blocks:
                pending = self._reserve_kvb_write(count + 1, {rid}, {point.key})
                pending.end, pending.attempt = point, attempt
                try:
                    self._transfer_end_prefix_pages(request, point, attempt, states, pending=pending)
                except Exception as exc:
                    logger.warning("KVB END submission failed request=%s error=%s", rid, exc)
                # Even a failed submission participates in the same later TP
                # decision with a null task. No rank publishes unilaterally.
                self._kvb_writes.append(pending)
                if self.tp_rank % self.tp_size == 0 and pending.task is not None:
                    self._write_stats.setdefault(rid, [0, 0.0])[0] += count
                if timing is not None:
                    timing.add("save", (rid,), (time.perf_counter() - end_started) * 1000)
                continue
            # Oversized snapshots stream through the original synchronous path.
            self._progress_kvb_writes(keys={point.key}, slots=(0, count), readers={rid})
            if use_async and self.tp_rank % self.tp_size == 0:
                self._end_writes_done[point.key] = attempt
            try:
                size = self._transfer_end_prefix_pages(request, point, attempt, states)
                ready = True
            except Exception as exc:  # noqa: BLE001 - withhold the commit on any rank failure
                logger.warning("KVB END data save failed request=%s error=%s", rid, exc)
                ready = False
            if not self._get_tp_agreed_reuse_flags([ready])[0]:
                logger.debug(
                    "KVB END save skipped request=%s tokens=%d reason=tp_data_write_failed tp_rank=%d",
                    rid, point.tokens, self.tp_rank,
                )
                if timing is not None:
                    timing.add("save", (rid,), (time.perf_counter() - end_started) * 1000)
                continue
            if self.tp_rank % self.tp_size:
                continue
            try:
                self._stage_end_commit(point, attempt, 0)
                self._end_prefix_io([point.key], write=True)
                logger.debug("KVB END saved request=%s tokens=%d bytes_per_rank=%d key=%s",
                            rid, point.tokens, size, point.key.hex())
            except Exception as exc:  # noqa: BLE001 - failed commits must not interrupt inference
                logger.warning("KVB END commit save failed request=%s error=%s", rid, exc)
            if timing is not None:
                timing.add("save", (rid,), (time.perf_counter() - end_started) * 1000)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        """加载前缀及 chunk，等待所有已提交任务，再校验并发布复用信息。"""
        metadata = self._get_connector_metadata()
        # 同一个 dispatch 只处理一次，避免重复加载及重置临时状态。
        if metadata is self._kvb_processed_metadata:
            return
        timing = None
        if self.tp_rank % self.tp_size == 0 and getattr(self, "kvb_stage_timing", False):
            for rid in getattr(metadata, "preempted_req_ids", ()):
                self._stage_totals.pop(rid, None)
            owners = tuple(
                rid for rid, req in metadata.request_meta.items()
                if getattr(req, "timing_prefill", False) or getattr(req, "end_prefix_load", None) is not None
            )
            if owners:
                timing = _KVBStageTiming(
                    self.device, owners, self._stage_totals, self._timing_pool,
                    operators=getattr(self, "kvb_operator_timing", False),
                )
                # A dense GDN or packed FA launch may also include decode rows.
                # Mark it shared without accumulating timing for decode requests.
                inputs = getattr(forward_context, "kvb_gdn_inputs", None)
                if inputs:
                    timing.batch = tuple(inputs["request_ids"])
        self._step_timing = timing
        if forward_context is not None:
            forward_context.kvb_stage_timing = timing
        self._progress_kvb_writes(poll=True)
        self._load_prefix(metadata)
        for rid, request in metadata.request_meta.items():
            if getattr(request, "end_prefix_load", None) is not None:
                if timing is not None:
                    end_started = time.perf_counter()
                self._end_prefix_results[rid] = self._load_end_prefix(rid, request)
                if timing is not None:
                    timing.add("load", (rid,), (time.perf_counter() - end_started) * 1000)
        self._kvb_processed_metadata = metadata
        # Keep the host counters even when the forward context exits before
        # deferred connector cleanup. No device tensors are retained here.
        if self.tp_rank % self.tp_size == 0:
            self._step_reuse_stats = getattr(forward_context, "kvb_reuse_stats", None)
        self.kvb_denoised_states.clear()
        if not hasattr(self, "kvb_cross_step_states"):
            self.kvb_cross_step_states = {}
        self.kvb_next_step_fa_cache = {}
        self.kvb_fa_cache = {}
        self._kvb_fa_context = forward_context
        if forward_context is not None:
            forward_context.kvb_fa_reuse = {}
            forward_context.kvb_beta_correction = self.kvb_beta_correction
        self._kvb_restored_cross_step_states = {}
        for request_id in getattr(metadata, "preempted_req_ids", ()):
            self.kvb_cross_step_states.pop(request_id, None)
            self._reuse_totals.pop(request_id, None)
        for request_id, request in metadata.request_meta.items():
            if getattr(request, "reset_kvb_state", False):
                self.kvb_cross_step_states.pop(request_id, None)
                self._reuse_totals.pop(request_id, None)
        jobs = []
        cut_jobs = []
        self._recompute_loads = {}
        inputs = getattr(forward_context, "kvb_gdn_inputs", None)
        cut_windows = {}
        if inputs is not None and getattr(forward_context, "kvb_gdn_allow_reuse", True):
            starts = inputs["query_start_loc"]
            cut_windows = {
                rid: (position, position + starts[i + 1] - starts[i])
                for i, (rid, position) in enumerate(zip(inputs["request_ids"], inputs["positions"]))
            }
        count = 0
        # All logical FA slices of one physical page share a single transfer.
        page_slots = {}
        shared_entries = {}
        consumers = defaultdict(list)
        for request_id, request in metadata.request_meta.items():
            cut_window = cut_windows.get(request_id)
            for chunk_index, chunk in enumerate(
                [
                    *getattr(request, "load_chunk_meta", []),
                    *getattr(request, "mamba_load_chunk_meta", []),
                    *getattr(request, "fa_lookahead_chunk_meta", []),
                ]
            ):
                for group in chunk.groups:
                    page = (request_id, group.group_id, group.block_ids)
                    ids = page_slots.get(page) if chunk.reuse_block_size else None
                    if ids is None:
                        ids = list(range(count, count + len(group.block_ids)))
                        count += len(ids)
                        page_slots[page] = ids
                        jobs.append((request_id, chunk_index, request, chunk, group, ids))
                    consumers[ids[0]].append((request_id, chunk_index, request, chunk, group, ids))
                    first = chunk.destination_start + chunk.output_offset
                    offset = chunk.recompute_until - first
                    if (
                        cut_window is not None and cut_window[0] <= chunk.recompute_until < cut_window[1]
                        and len(request.load_chunk_meta) <= chunk_index
                        < len(request.load_chunk_meta) + len(request.mamba_load_chunk_meta)
                    ):
                        if 0 < offset < group.block_size:
                            block_key = group.block_ids[int(group.has_previous_state) + chunk.output_offset // group.block_size]
                            key = self._recompute_checkpoint_key(block_key, offset)
                        elif offset == 0 and getattr(self, "_head_ratio", 0) and group.entry_key is not None:
                            key = group.entry_key
                            prior = page_slots.get((request_id, group.group_id, (key,)))
                            if prior:
                                shared_entries[request_id, chunk_index, group.group_id] = prior[0]
                                continue
                        else:
                            continue
                        cut_jobs.append((request_id, chunk_index, group.group_id, key))
        if not jobs:
            self._prepare_reuse_masks_and_metadata(forward_context, metadata, set())
            return
        # 临时容量不足时关闭本轮新增命中，已提交跨步状态仍会恢复。
        if count > self.kv_cache_layout_kvb.load_num_blocks:
            logger.warning(
                "KVB requires %s temporary blocks, exceeding registered capacity %s",
                count,
                self.kv_cache_layout_kvb.load_num_blocks,
            )
            self._prepare_reuse_masks_and_metadata(
                forward_context, metadata, {(j[0], j[1]) for rows in consumers.values() for j in rows}
            )
            return
        if timing is not None:
            load_started = time.perf_counter()
        if getattr(self, "_kvb_writes", None):
            needed = {key for job in jobs for key in job[4].block_ids}
            needed.update(row[3] for row in cut_jobs)
            self._progress_kvb_writes(
                keys=needed, slots=(0, count + len(cut_jobs)), readers={job[0] for job in jobs},
            )
        self.device.synchronize()
        pending, failed = [], set()
        for job in jobs:
            request_id, chunk_index, request, chunk, group, ids = job
            keys = list(group.block_ids)
            scoped = (
                keys
                if self.tp_rank % self.tp_size == 0
                else [self.request_hasher(key) for key in keys]
            )
            try:
                ptrs = self.kv_cache_layout_kvb.extract_block_addrs(ids, group.group_id)
                task = self._rank_consistency.submit_load(
                    self.store, {request_id: keys}, scoped, [0] * len(scoped), ptrs
                )
                pending.append((job, task))
            except Exception as exc:  # noqa: BLE001 - 提交失败仍需等待其他已提交任务
                failed.update((row[0], row[1]) for row in consumers[ids[0]])
                logger.warning(
                    "KVB submit failed for %s chunk %s: %s",
                    request_id,
                    chunk_index,
                    exc,
                )
        cut_pending, cut_ptrs, cut_keys = [], [], []
        cut_started = time.perf_counter() if cut_jobs else None
        for index, (rid, job_index, gid, key) in enumerate(cut_jobs):
            slot = count + index
            if slot >= self.kv_cache_layout_kvb.load_num_blocks:
                break
            cut_keys.append(self._recompute_checkpoint_store_key(key))
            cut_ptrs.append(self.kv_cache_layout_kvb.extract_block_addrs([slot], gid)[0])
            cut_pending.append((rid, job_index, gid, slot))
        cut_task = None
        if cut_pending:
            cut_ptrs = np.asarray(cut_ptrs)
            cut_task = self._submit_optional_recompute_load(cut_keys, cut_ptrs)
        completed = []
        # 即使其他组失败，也必须等待每个已提交任务结束。
        for job, task in pending:
            try:
                self._rank_consistency.wait_load(task)
                completed.extend(consumers[job[-1][0]])
            except Exception as exc:  # noqa: BLE001 - 每个已提交任务都必须完成等待
                failed.update((row[0], row[1]) for row in consumers[job[-1][0]])
                logger.warning(
                    "KVB wait failed for %s chunk %s: %s", job[0], job[1], exc
                )
        if cut_pending:
            self._recompute_loads = self._finish_recompute_loads(cut_task, cut_pending, cut_keys, cut_ptrs)
        if timing is not None:
            timing.add("load", {job[0] for job in jobs}, (time.perf_counter() - load_started) * 1000)
        if cut_started is not None:
            logger.debug(
                "KVB RECOMPUTE checkpoint load requested_pages=%d loaded_pages=%d elapsed_ms=%.2f",
                len(cut_jobs), len(self._recompute_loads), (time.perf_counter() - cut_started) * 1000,
            )
        if shared_entries:
            loaded = {job[-1][0] for job in completed}
            self._recompute_loads.update({k: slot for k, slot in shared_entries.items() if slot in loaded})
        # 同一 chunk 任一组失败，就跳过该 chunk 的所有加载后处理。
        for job in completed:
            if (job[0], job[1]) in failed:
                continue
            if timing is not None:
                spec = self._kv_cache_config.kv_cache_groups[job[4].group_id].kv_cache_spec
                timing.begin("rope" if _is_full_attention_group(spec) else "denoise", job[0])
            try:
                self._copy_temp_to_kvcaches(job, forward_context)
            except (ValueError, TypeError, RuntimeError, MemoryError) as exc:
                failed.add((job[0], job[1]))
                logger.warning(
                    "KVB postprocess failed for %s chunk %s: %s", job[0], job[1], exc
                )
            finally:
                if timing is not None:
                    timing.switch()
        self._prepare_reuse_masks_and_metadata(forward_context, metadata, failed)

    def _submit_optional_recompute_load(self, scoped_keys, pointers):
        # Optional pages use separate keys and a local fallback. Keep their
        # misses out of normal prefix load recovery and tracking.
        try:
            return self.store.load_data(scoped_keys, [0] * len(scoped_keys), pointers)
        except Exception:  # noqa: BLE001 - optional sidecars use the source block fallback
            return None

    def _wait_optional_recompute_load(self, task):
        if task is None:
            return False
        try:
            self.store.wait(task)
        except Exception:  # noqa: BLE001 - optional sidecars use the source block fallback
            return False
        return True

    def _finish_recompute_loads(self, batch_task, pending, scoped_keys, pointers):
        ready = [self._wait_optional_recompute_load(batch_task)] * len(pending)
        if len(pending) > 1 and not ready[0]:
            # Only ranks with a failed batch retry. Keep the original order
            # for the single TP agreement on per-page readiness.
            tasks = [
                self._submit_optional_recompute_load([key], pointers[i : i + 1])
                for i, key in enumerate(scoped_keys)
            ]
            ready = [self._wait_optional_recompute_load(task) for task in tasks]
        return {
            (rid, job_index, gid): slot
            for accepted, (rid, job_index, gid, slot) in zip(self._get_tp_agreed_reuse_flags(ready), pending)
            if accepted
        }

    def _copy_temp_to_kvcaches(
        self, job, forward_context: "ForwardContext" = None
    ) -> None:
        """将临时缓存按类型后处理：FA 修正位置，Mamba 准备组合数据。"""
        request_id, chunk_index, request, chunk, group, ids = job
        is_next_step_fa_chunk = bool(
            getattr(request, "fa_lookahead_chunk_meta", ())
        ) and chunk_index >= (
            len(getattr(request, "load_chunk_meta", ()))
            + len(getattr(request, "mamba_load_chunk_meta", ()))
        )
        cache_group = self._kv_cache_config.kv_cache_groups[group.group_id]
        spec_map = getattr(self, "_kvb_layer_specs", None)
        if spec_map is None:
            spec_map = layer_name_to_kv_cache_spec(self._kv_cache_config)
        fa_layers = []
        gdn_layers = []
        for name in cache_group.layer_names:
            if name not in self.kv_caches:
                continue  # 该层可能由流水线中的其他 worker 持有
            spec = spec_map[name][0]
            if isinstance(spec, MambaSpec):
                self._denoise_mamba_chunk(name, job, gdn_layers)
                continue
            if not isinstance(spec, FullAttentionSpec) or isinstance(
                spec, MLAAttentionSpec
            ):
                raise TypeError(
                    "KVB postprocess currently requires non-MLA FullAttentionSpec"
                )
            key, value = get_attention_kv_views(
                self.kv_caches[name], spec, self._kv_cache_config.num_blocks
            )
            start = chunk.destination_start + chunk.output_offset
            length = chunk.output_length
            if start < 0 or length <= 0:
                raise ValueError("KVB destination must cover a positive token range")
            first_block = start // group.block_size
            blocks = request.group_vllm_block_ids[group.group_id]
            stop_block = (start + length + group.block_size - 1) // group.block_size
            n = stop_block - first_block
            if not is_next_step_fa_chunk and (first_block < 0 or first_block + n > len(blocks)):
                raise ValueError("KVB destination outside allocated block table")
            if not is_next_step_fa_chunk and any(
                slot < 0 or slot >= key.shape[0]
                for slot in blocks[first_block:stop_block]
            ):
                raise ValueError("KVB destination outside allocated block table")
            offset = group.source_offset + chunk.output_offset
            staging = self.kv_cache_layout_kvb
            temp_k = staging.tensor_view(key)[ids[0] : ids[-1] + 1]
            temp_v = staging.tensor_view(value)[ids[0] : ids[-1] + 1]
            src_k = temp_k.reshape(-1, *key.shape[2:])[offset : offset + length]
            src_v = temp_v.reshape(-1, *value.shape[2:])[offset : offset + length]
            if src_k.shape[0] != length or src_v.shape[0] != length:
                raise ValueError("KVB source range outside loaded K/V")
            fa_layers.append((name, src_k, src_v))

        op = getattr(getattr(self, "_step_timing", None), "op", None)
        if gdn_layers:
            rows = [(span["source_states"], span["g"], cut) for _, span, cut in gdn_layers]
            for (key, span, _), (clean, logs) in zip(gdn_layers, _denoise_kvb_layers(rows, op=op), strict=True):
                span["states"], span["log_decay"] = clean, logs
                self.kvb_denoised_states[key] = span
        if not fa_layers:
            return
        # The shift belongs to this job, including lookahead and clipped steps.
        names, keys, values = zip(*fa_layers)
        if op is not None:
            op("kvb_rope" if chunk.shift else "kvb_k_copy")
        rotated = self.rotary_emb_3d.shift_layers(keys, chunk.shift)
        if op is not None:
            op("kvb_v_copy")
        copied = self.rotary_emb_3d.shift_layers(values, 0)
        if op is not None:
            op()
        for name, src_k, src_v in zip(names, rotated, copied, strict=True):
            if is_next_step_fa_chunk:
                future = self.kvb_next_step_fa_cache.setdefault(
                    (request_id, chunk.chunk_hash, start), {}
                )
                future[name] = (src_k, src_v)
            else:
                if not hasattr(self, "kvb_fa_cache"):
                    self.kvb_fa_cache = {}
                self.kvb_fa_cache[request_id, chunk_index, name] = {
                    "start": start, "key": src_k, "value": src_v,
                }

    def _denoise_mamba_chunk(self, name, job, pending=None):
        """去除历史入口贡献并重定本段入口，保留 conv、缓存的对数衰减和源状态。"""
        request_id, chunk_index, request, chunk, group, ids = job
        # 第三个分量在写入时已按策略处理。复用和跨步续接不能重复修正。
        conv, state, g = get_mamba_state_views(
            self.kv_caches[name], group.block_size, self._kv_cache_config.num_blocks
        )
        staged_states = self.kv_cache_layout_kvb.tensor_view(state)
        state_view = staged_states[ids[0] : ids[-1] + 1]
        g_view = self.kv_cache_layout_kvb.tensor_view(g)[ids[0] : ids[-1] + 1]
        preceding = int(group.has_previous_state)
        size = chunk.reuse_block_size or group.block_size
        first = chunk.output_offset // size
        last = first + chunk.output_length // size
        if group.source_offset % size or chunk.output_offset % size:
            raise ValueError("GDN reuse must start at a checkpoint boundary")
        if chunk.output_length <= 0 or chunk.output_length % size:
            raise ValueError("GDN reuse must cover complete blocks")
        if size != group.block_size:
            if (size != self.kvb_reuse_block_size or group.source_offset + size > group.block_size
                    or first or last != 1 or preceding or len(ids) != 1):
                raise ValueError("Invalid logical GDN page range")
            g_view = g_view[:, group.source_offset : group.source_offset + size]
        # 排除前置 checkpoint，并截出当前输出段的逐 token 对数衰减。
        selected_g = g_view[preceding + first : preceding + last]
        source_states = state_view[preceding + first : preceding + last]
        if selected_g.shape[0] != last - first or source_states.shape[0] != last - first:
            raise ValueError("GDN staging does not cover the requested checkpoints")
        start = chunk.destination_start + chunk.output_offset
        block_start = start // group.block_size
        slots = request.group_vllm_block_ids[group.group_id][
            block_start : block_start + last - first
        ]
        if len(slots) != last - first or any(
            s < 0 or s >= state.shape[0] for s in slots
        ):
            raise ValueError("GDN destination outside allocated block table")
        conv_view = self.kv_cache_layout_kvb.tensor_view(conv)[
            ids[0] : ids[-1] + 1
        ]
        cut_slot = self._recompute_loads.get((request_id, chunk_index, group.group_id))
        offset = chunk.recompute_until - start
        effective_start = start
        if size != group.block_size and offset not in getattr(self, "_head_cuts", (self.kvb_recompute_tokens,)):
            return
        zero_head = offset == 0 and getattr(self, "_head_ratio", 0)
        # Only logical spans are guaranteed to cover exactly one endpoint.
        batch_layer = pending is not None and size != group.block_size
        if zero_head and chunk.source_start + chunk.output_offset == 0:
            # The source starts in the zero state. No predecessor to subtract.
            cut_state = None
            selected_g = selected_g[0]
            if not batch_layer:
                selected_clean = source_states.float()
                log_decay = selected_g.float().cumsum(dim=0)[-1:]
        elif 0 < offset < size or zero_head:
            if cut_slot is None or state.dtype != torch.float32:
                # Without the entry state, run this block and keep its fresh FA K/V.
                return
            selected_g = selected_g.reshape(-1, selected_g.shape[-1])[offset:]
            cut_state = staged_states[cut_slot]
            if not batch_layer:
                log_decay = selected_g.float().cumsum(dim=0)[size - offset - 1 :: size]
                decay = log_decay.exp().reshape(*log_decay.shape, *([1] * (source_states.ndim - 2)))
                selected_clean = source_states.float() - decay * cut_state
            effective_start += offset
        else:
            batch_layer = False
            initial = state_view[0] if preceding else None
            clean = denoise_gdn(state_view[preceding:], g_view[preceding:], initial)
            log_decay = selected_g.float().sum(dim=1).cumsum(dim=0)
            # 从区间中部开始时扣除前段贡献，新入口只乘本段累计衰减。
            selected_clean = clean[first:last]
            if first:
                decay = log_decay.exp().reshape(*log_decay.shape, *([1] * (clean.ndim - 2)))
                selected_clean = selected_clean - decay * clean[first - 1]
        # states 用于组合，source_states 用于非对齐槽位保存，g 按目标 token 写回。
        cache_key = (request_id, chunk_index, name)
        span = {
            "chunk_hash": chunk.chunk_hash,
            "source_states": source_states,
            "conv": conv_view[preceding + first : preceding + last],
            "g": selected_g,
            "destination_block_ids": list(slots),
            "destination_start_offset": start % group.block_size,
            "block_size": group.block_size,
            "reuse_block_size": size,
            "source_start": chunk.source_start + chunk.output_offset + effective_start - start,
            "destination_start": effective_start,
            "checkpoint_start": start,
            "recompute_until": chunk.recompute_until,
            "length": chunk.output_length - (effective_start - start),
        }
        if batch_layer:
            pending.append((cache_key, span, cut_state))
        else:
            span["states"], span["log_decay"] = selected_clean, log_decay
            self.kvb_denoised_states[cache_key] = span

    def _get_tp_agreed_reuse_flags(self, ready):
        """对各 rank 的就绪标志取交集，任一 rank 失败就禁用该段新增复用。"""
        if (
            not torch.distributed.is_available()
            or not torch.distributed.is_initialized()
        ):
            parallel = getattr(
                getattr(self, "_vllm_config", None), "parallel_config", None
            )
            return (
                ready
                if getattr(parallel, "tensor_parallel_size", 1) == 1
                else [False] * len(ready)
            )
        from vllm.distributed import get_tp_group

        group = get_tp_group()
        flags = torch.tensor(ready, dtype=torch.int32, device="cpu")
        if group.world_size > 1:
            torch.distributed.all_reduce(
                flags, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
            )
        return flags.bool().tolist()

    def _validate_tp_cross_step_states(self, status):
        """校验各 rank 已提交跨步状态完整且一致，否则报错。"""
        if not status:
            return
        # 状态值 0 为无记录、1 为完整、-1 为无效；MIN/MAX 检查 rank 一致性。
        low = torch.tensor(status, dtype=torch.int32, device="cpu")
        high = low.clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            from vllm.distributed import get_tp_group

            group = get_tp_group()
            if group.world_size > 1:
                torch.distributed.all_reduce(
                    low, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
                )
                torch.distributed.all_reduce(
                    high, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group
                )
        if not torch.equal(low, high) or bool((low < 0).any()):
            raise RuntimeError(
                "KVB continuation is incomplete or inconsistent across TP ranks"
            )

    def _fa_reuse_supported(self, context, fa_names):
        """Reject unsupported FA paths before any GDN skip plan is published."""
        try:
            from vllm_ascend.attention.attention_v1 import supports_kvb_fa_reuse
        except ImportError:
            return False

        config = getattr(self, "_vllm_config", None)
        layers = getattr(getattr(config, "compilation_config", None), "static_forward_context", {})
        return bool(fa_names) and all(
            name in layers
            and name in context.attn_metadata
            and name in self.kv_caches
            and len(self.kv_caches[name]) == 2
            and all(part.dtype == torch.bfloat16 for part in self.kv_caches[name])
            and self.kv_caches[name][0].shape == self.kv_caches[name][1].shape
            and supports_kvb_fa_reuse(getattr(layers[name], "impl", None), context.attn_metadata[name])
            for name in fa_names
        )

    def _restore_cross_step_states(self, context, metadata, names, fa_ids, block_size):
        """恢复已提交跨步状态及预留 FA 缓存，发布本 step 的前缀复用信息。"""
        inputs = context.kvb_gdn_inputs
        status, pending = [], []
        for index, rid in enumerate(inputs["request_ids"]):
            cross_step_state = self.kvb_cross_step_states.get(rid)
            if cross_step_state is None:
                status.append(0)
                continue
            request = metadata.request_meta.get(rid)
            start = inputs["positions"][index]
            end = start + len(context.compute_masks[index])
            # 终点由原映射推导；只有所有 GDN 层完成组合的记录才允许恢复。
            terminal = cross_step_state["destination_start"] + cross_step_state["length"]
            valid = (
                request is not None
                and cross_step_state["completed_layer_names"] == set(names)
                and set(cross_step_state["layers"]) == set(names)
                and cross_step_state["fa_start"] <= start <= terminal
                and any(
                    c.chunk_hash == cross_step_state["chunk_hash"]
                    and c.destination_start + c.output_offset
                    == cross_step_state.get("checkpoint_start", cross_step_state["destination_start"])
                    and c.destination_start + c.output_offset + c.output_length == terminal
                    for c in getattr(request, "mamba_load_chunk_meta", ())
                )
            )
            fa_payload = []
            if valid:
                for name in names:
                    meta = context.attn_metadata.get(name)
                    if (
                        not getattr(meta, "is_all_mode", False)
                        or getattr(meta, "spec_state_indices_tensor", None) is not None
                        or name not in self.kv_caches
                        or len(self.kv_caches[name]) != 3
                    ):
                        valid = False
                        break
                for gid in fa_ids:
                    group = self._kv_cache_config.kv_cache_groups[gid]
                    # 只验证本步最新物理表，真正写入由 FA 的 slot_mapping 完成。
                    block = start // block_size
                    table = request.group_vllm_block_ids[gid]
                    if block >= len(table) or table[block] < 0:
                        valid = False
                        break
                    for name in group.layer_names:
                        if name not in cross_step_state["fa"] or name not in self.kv_caches:
                            valid = False
                            break
                        key, _value = get_attention_kv_views(
                            self.kv_caches[name],
                            group.kv_cache_spec,
                            self._kv_cache_config.num_blocks,
                        )
                        cached_k, cached_v = cross_step_state["fa"][name]
                        limit = min(end, cross_step_state["fa_start"] + cached_k.shape[0])
                        stop_block = (limit + block_size - 1) // block_size
                        if (
                            cached_k.ndim != 3
                            or cached_k.shape[1:] != key.shape[2:]
                            or cached_v.shape != cached_k.shape
                            or cross_step_state["fa_start"] + cached_k.shape[0] < terminal
                            or stop_block > len(table)
                            or any(slot < 0 or slot >= key.shape[0] for slot in table[block:stop_block])
                        ):
                            valid = False
                            break
                        fa_payload.append((name, {
                            "start": cross_step_state["fa_start"],
                            "key": cached_k, "value": cached_v,
                        }))
                if valid:
                    valid = self._fa_reuse_supported(context, [name for name, _ in fa_payload])
            status.append(1 if valid else -1)
            pending.append((index, rid, start, end, terminal, cross_step_state, fa_payload))
        # 已推进状态丢失或 rank 不一致时必须报错，不能回退到历史源状态。
        self._validate_tp_cross_step_states(status)
        for index, rid, start, end, terminal, cross_step_state, fa_payload in pending:
            for name, span in fa_payload:
                context.kvb_fa_reuse.setdefault(name, {}).setdefault(rid, []).append(span)
            # 当前步只消费预留区间的交集，未消费部分仍由续接记录持有。
            fa_end = min(span["start"] + span["key"].shape[0] for _, span in fa_payload)
            context.compute_masks[index][
                : min(end, fa_end) - start
            ] = 1
            context.kvb_gdn_masks[index][: min(end, terminal) - start] = 1
            self._kvb_restored_cross_step_states[rid] = cross_step_state
            for name in names:
                context.kvb_gdn_cross_step_inputs.setdefault(name, {})[rid] = cross_step_state

    def _prepare_reuse_masks_and_metadata(self, context, metadata, failed):
        """分别校验 FA 和 GDN 候选，发布复用 mask、分段数据及跨步记录。"""
        if context is None:
            return
        context.kvb_fa_reuse = {}
        self._kvb_fa_context = context
        context.kvb_gdn_cache_write_limits = {}
        context.kvb_recompute_states = {}
        context.kvb_recompute_targets = {}
        context.kvb_end_prefix_targets = {}
        context.kvb_end_prefix_states = {}
        context.kvb_end_prefix_resumed = set()
        inputs = getattr(context, "kvb_gdn_inputs", None)
        if inputs is None:
            return
        allow_reuse = getattr(context, "kvb_gdn_allow_reuse", True)
        if not hasattr(self, "kvb_cross_step_states"):
            self.kvb_cross_step_states = {}
        self._kvb_restored_cross_step_states = {}
        context.kvb_gdn_cross_step_inputs = {}
        context.kvb_gdn_meta = {}
        # 两种 mask 都以当前 batch 请求下标索引，1 表示复用、0 表示计算。
        context.compute_masks = {
            i: np.zeros(end - start, dtype=np.int64)
            for i, (start, end) in enumerate(
                zip(inputs["query_start_loc"], inputs["query_start_loc"][1:])
            )
        }
        context.kvb_gdn_masks = {
            i: np.zeros_like(mask) for i, mask in context.compute_masks.items()
        }
        indices = {rid: i for i, rid in enumerate(inputs["request_ids"])}
        for rid, request in metadata.request_meta.items():
            if rid not in indices:
                continue
            if cuts := getattr(request, "recompute_checkpoints", {}):
                context.kvb_recompute_targets[rid] = tuple(cuts)
            point = getattr(request, "end_prefix_save", None)
            if point is not None and rid not in getattr(
                self._connector_worker_meta, "load_failed_reqs", ()
            ):
                context.kvb_end_prefix_targets[rid] = point.tokens
            if getattr(request, "end_prefix_resumed", False):
                context.kvb_end_prefix_resumed.add(rid)
        # A step that reaches the private suffix needs its exact boundary, even
        # when its first tokens are still part of the publishable prefix.
        context.kvb_gdn_cache_write_limits = {
            rid: limit for rid, request in metadata.request_meta.items()
            if (index := indices.get(rid)) is not None
            and (limit := getattr(request, "cache_write_limit", None)) is not None
            and inputs["positions"][index] + len(context.kvb_gdn_masks[index]) > limit
        }
        specs = getattr(self, "_kvb_layer_specs", None)
        if specs is None:
            specs = layer_name_to_kv_cache_spec(self._kv_cache_config)
        fa_ids = {
            i
            for i, g in enumerate(self._kv_cache_config.kv_cache_groups)
            if _is_full_attention_group(g.kv_cache_spec)
        }
        fa_names = [
            name for gid in fa_ids
            for name in self._kv_cache_config.kv_cache_groups[gid].layer_names
        ]
        fa_supported = all(name in self.kv_caches for name in fa_names)
        fa_supported = fa_supported and self._fa_reuse_supported(context, fa_names)
        allow_reuse = allow_reuse and fa_supported
        state_ids = set(range(len(self._kv_cache_config.kv_cache_groups))) - fa_ids
        names = [
            name for name, values in specs.items() if isinstance(values[0], MambaSpec)
        ]
        block_size = next(
            block_size_from_kv_cache_spec(g.kv_cache_spec)
            for g in self._kv_cache_config.kv_cache_groups
            if _is_mamba_all_group(g.kv_cache_spec)
        )
        reuse_size = getattr(self, "kvb_reuse_block_size", block_size)
        context.kvb_reuse_block_size = reuse_size
        context.kvb_reuse_log_rank = getattr(self, "tp_rank", 0) % getattr(self, "tp_size", 1)
        # Disable the Ascend per-forward log. The connector reports all
        # prefill steps together after the final forward.
        context.kvb_reuse_request_ids = set()
        fa_candidates, ready = [], []
        for rid, request in sorted(metadata.request_meta.items()):
            for job_index, chunk in enumerate(getattr(request, "load_chunk_meta", ())):
                index = indices.get(rid)
                first = chunk.destination_start + chunk.output_offset
                last = first + chunk.output_length
                valid = (
                    allow_reuse and index is not None and (rid, job_index) not in failed
                )
                valid = valid and {g.group_id for g in chunk.groups} == fa_ids
                valid = valid and all(
                    name in self.kv_caches
                    for gid in fa_ids
                    for name in self._kv_cache_config.kv_cache_groups[gid].layer_names
                )
                if valid:
                    position = inputs["positions"][index]
                    count = len(context.compute_masks[index])
                    last = min(last, inputs["prompt_lengths"][index] - 1)
                    valid = position <= first < last <= position + count
                payload = {
                    name: getattr(self, "kvb_fa_cache", {}).get((rid, job_index, name))
                    for name in fa_names
                }
                valid = valid and all(
                    span is not None and span["start"] == first
                    and span["key"].shape[0] >= last - first
                    and span["value"].shape == span["key"].shape
                    for span in payload.values()
                )
                cut = chunk.recompute_until
                block_offset = (cut - chunk.destination_start) % reuse_size if cut > chunk.destination_start else 0
                recompute_block_end = cut + reuse_size - block_offset if block_offset else None
                if getattr(self, "_head_ratio", 0) and cut == chunk.destination_start:
                    recompute_block_end = cut + reuse_size
                fa_candidates.append((rid, index, first, last, payload, recompute_block_end))
                ready.append(bool(valid))
        admitted_fa = []
        if ready:
            for accepted, candidate in zip(self._get_tp_agreed_reuse_flags(ready), fa_candidates):
                if accepted:
                    _, index, first, last, _, _ = candidate
                    # Provisional FA coverage is used to admit GDN spans.
                    # Publish the actual K/V ranges once those masks are final.
                    offset = first - inputs["positions"][index]
                    context.compute_masks[index][offset : offset + last - first] = 1
                    admitted_fa.append(candidate)

        # 禁止新增复用时也必须消费已提交状态，保证状态与 token 位置一致。
        self._restore_cross_step_states(context, metadata, names, fa_ids, block_size)

        tables = {}
        host_metadata = getattr(context, "kvb_gdn_host_metadata", None) or {}
        for name in names:
            layer_metadata = context.attn_metadata.get(name)
            host = host_metadata.get(id(layer_metadata))
            if host is not None:
                tables[name] = host[0]
                continue
            table = getattr(layer_metadata, "block_table_2d", None)
            if table is not None:
                tables[name] = table.detach().cpu().tolist()
        candidates, ready = [], []
        for rid, request in sorted(metadata.request_meta.items()):
            fa_count = len(getattr(request, "load_chunk_meta", ()))
            for chunk_index, chunk in enumerate(
                getattr(request, "mamba_load_chunk_meta", ())
            ):
                job_index = fa_count + chunk_index
                index = indices.get(rid)
                checkpoint_start = chunk.destination_start + chunk.output_offset
                last = checkpoint_start + chunk.output_length
                first = max(checkpoint_start, chunk.recompute_until)
                valid = (
                    allow_reuse
                    and index is not None
                    and (rid, job_index) not in failed
                    and bool(names)
                    and {g.group_id for g in chunk.groups} == state_ids
                    and all(name in self.kv_caches for name in names)
                )
                if valid:
                    offset = first - inputs["positions"][index]
                    # 本 step 的 GDN 复用 token 必须全部落在成功的 FA mask 内。
                    mask = context.compute_masks[index]
                    step_end = inputs["positions"][index] + len(mask)
                    valid = (
                        first < last and 0 <= offset < len(mask)
                        and chunk.output_length % reuse_size == 0
                        and (reuse_size == block_size or (
                            chunk.reuse_block_size == reuse_size and chunk.output_length == reuse_size
                            and rid in context.kvb_gdn_cache_write_limits
                        ))
                        and bool(
                            mask[
                                offset : min(len(mask), offset + last - first)
                            ].all()
                        )
                    )
                future = None
                # 保留现有 GDN 跨步协议，备齐超出本步的全部历史 K/V。
                if valid and last > step_end:
                    start = inputs["positions"][index]
                    write_limit = getattr(request, "cache_write_limit", None)
                    allow_unaligned_step = (
                        getattr(request, "end_prefix_resumed", False)
                        and write_limit is not None and write_limit <= start
                    )
                    future_chunks = getattr(request, "fa_lookahead_chunk_meta", ())
                    future_start_index = fa_count + len(
                        getattr(request, "mamba_load_chunk_meta", ())
                    )
                    future = getattr(self, "kvb_next_step_fa_cache", {}).get(
                        (rid, chunk.chunk_hash, step_end)
                    )
                    fa_names = {
                        name
                        for gid in fa_ids
                        for name in self._kv_cache_config.kv_cache_groups[
                            gid
                        ].layer_names
                    }
                    valid = (
                        (step_end % block_size == 0 or allow_unaligned_step)
                        and last - step_end < block_size
                        and last <= inputs["prompt_lengths"][index] - 1
                        and future is not None
                        and set(future) == fa_names
                        and all(
                            k.ndim == 3 and k.shape[0] >= last - step_end
                            and v.shape == k.shape for k, v in future.values()
                        )
                        and any(
                            c.chunk_hash == chunk.chunk_hash
                            and c.destination_start + c.output_offset == step_end
                            and c.output_length >= last - step_end
                            and {g.group_id for g in c.groups} == fa_ids
                            and (rid, future_start_index + i) not in failed
                            for i, c in enumerate(future_chunks)
                        )
                    )
                # 校验每个 GDN 层的 all-mode 布局及物理表与加载描述一致。
                payload = {}
                if valid:
                    for name in names:
                        layer_meta = context.attn_metadata.get(name)
                        span = self.kvb_denoised_states.get((rid, job_index, name))
                        if (
                            layer_meta is None
                            or span is None
                            or not getattr(layer_meta, "is_all_mode", False)
                            or getattr(layer_meta, "spec_state_indices_tensor", None)
                            is not None
                            or len(self.kv_caches[name]) != 3
                            or getattr(layer_meta, "mamba_block_size", None)
                            != block_size
                            or index >= len(tables.get(name, ()))
                        ):
                            valid = False
                            break
                        count = chunk.output_length // reuse_size
                        first_block = checkpoint_start // block_size
                        table = tables[name][index]
                        if (
                            span["destination_start"] != first
                            or span["length"] != last - first
                            or table[first_block : first_block + count]
                            != span["destination_block_ids"]
                            or len(span["destination_block_ids"]) != count
                            or (min(last, step_end) - 1) // block_size >= len(table)
                            or any(
                                slot < 0 or slot >= self.kv_caches[name][1].shape[0]
                                for slot in table[
                                    first_block : (min(last, step_end) - 1)
                                    // block_size
                                    + 1
                                ]
                            )
                        ):
                            valid = False
                            break
                        payload[name] = {
                            **span,
                            "request_index": index,
                            "token_start": inputs["query_start_loc"][index] + offset,
                        }
                # 先分配跨步缓冲，forward 完成组合后才登记各层完成状态。
                if valid and future is not None:
                    try:
                        cross_step_state = {
                            "chunk_hash": chunk.chunk_hash,
                            "destination_start": first,
                            "checkpoint_start": checkpoint_start,
                            "length": last - first,
                            "fa_start": step_end,
                            "fa": future,
                            "layers": {
                                name: {
                                    "state": torch.empty_like(
                                        self.kv_caches[name][1][0]
                                    ),
                                    "conv": torch.empty_like(
                                        self.kv_caches[name][0][0]
                                    ),
                                    "g": span["g"]
                                    .reshape(-1, span["g"].shape[-1])
                                    .clone(),
                                }
                                for name, span in payload.items()
                            },
                            "completed_layer_names": set(),
                            "consumed_layer_names": set(),
                        }
                        for span in payload.values():
                            span["next_step_state"] = cross_step_state
                    except (RuntimeError, MemoryError) as exc:
                        logger.warning(
                            "KVB boundary buffering failed for %s: %s", rid, exc
                        )
                        valid = False
                candidates.append((rid, index, first, last, payload))
                ready.append(bool(valid))
        # 同一请求的重叠 GDN 区间全部拒绝，避免重复推进 recurrent state。
        windows = defaultdict(list)
        for i, ((rid, _index, first, last, _payload), valid) in enumerate(
            zip(candidates, ready)
        ):
            if valid:
                for other_first, other_last, other in windows[rid]:
                    if first < other_last and other_first < last:
                        ready[i] = ready[other] = False
                windows[rid].append((first, last, i))
        agreed = self._get_tp_agreed_reuse_flags(ready) if ready else ()
        for accepted, (rid, index, first, last, payload) in zip(agreed, candidates):
            if not accepted:
                continue
            offset = first - inputs["positions"][index]
            # mask 仅覆盖本步已调度 token，未来 token 不重复计入跳过数量。
            context.kvb_gdn_masks[index][offset : offset + last - first] = 1
            for name, span in payload.items():
                if "next_step_state" in span:
                    self.kvb_cross_step_states[rid] = span["next_step_state"]
                context.kvb_gdn_meta.setdefault(name, {}).setdefault(rid, []).append(
                    span
                )

        if admitted_fa:
            carried_fa = context.kvb_fa_reuse
            context.kvb_fa_reuse = {}
            for rid, index, first, last, payload, recompute_block_end in admitted_fa:
                position = inputs["positions"][index]
                gdn_mask = context.kvb_gdn_masks[index]
                ranges = kvb_fa_reuse_ranges(first, last, recompute_block_end, position, gdn_mask)
                if ranges != [(first, last)]:
                    head = slice(first - position, min(last, recompute_block_end) - position)
                    context.compute_masks[index][head] = gdn_mask[head]
                    if context.kvb_reuse_log_rank == 0:
                        logger.debug(
                            "KVB RECOMPUTE FA fallback request=%s fresh_tokens=%d",
                            rid, last - first - sum(b - a for a, b in ranges),
                        )
                for name, span in payload.items():
                    if ranges:
                        context.kvb_fa_reuse.setdefault(name, {}).setdefault(rid, []).extend(
                            {"start": a, "key": span["key"][a - first : b - first],
                             "value": span["value"][a - first : b - first]}
                            for a, b in ranges
                        )
            # Carried FA was already accepted with its GDN continuation and
            # keeps precedence if its payload overlaps a fresh candidate.
            for name, requests in carried_fa.items():
                for rid, spans in requests.items():
                    context.kvb_fa_reuse.setdefault(name, {}).setdefault(rid, []).extend(spans)

    def _report_kvb_reuse(self, metadata, stats):
        """Count each token once across layers and sum over prefill steps."""
        for rid, request in metadata.request_meta.items():
            plan = getattr(request, "reuse_plan", None)
            if plan is None and not getattr(request, "timing_prefill", False) and not (
                getattr(request, "load_chunk_meta", ()) or getattr(request, "mamba_load_chunk_meta", ())
            ):
                continue
            fa, gdn, reused = self._reuse_totals.get(rid, (0, 0, 0))
            if stats:
                step_fa = min((layer.get(rid, 0) for layer in stats.get("fa", {}).values()), default=0)
                step_gdn = min((layer.get(rid, 0) for layer in stats.get("mamba", {}).values()), default=0)
                fa += step_fa
                gdn += step_gdn
                reused += KVBReusePlan.common_reuse(stats, rid, step_fa, step_gdn)
            if plan is None:
                if fa or gdn:
                    self._reuse_totals[rid] = (fa, gdn, reused)
                continue
            self._reuse_totals.pop(rid, None)
            pages, wait_ms = getattr(self, "_write_stats", {}).pop(rid, (0, 0.0))
            new_tokens = max(0, plan.prompt_tokens - plan.prefix_tokens)
            ratio = reused / new_tokens if new_tokens else float("nan")
            extra = (
                f" prompt_tokens={plan.prompt_tokens} prefix_tokens={plan.prefix_tokens} new_tokens={new_tokens}"
                f" kvb_reused_tokens={reused} kvb_reuse_ratio={ratio:.6f}"
            )
            if plan.planned_heads:
                total = sum(plan.planned_heads.values())
                histogram = ",".join(f"{head}:{count}" for head, count in sorted(plan.planned_heads.items()))
                extra += (
                    f" scored_blocks={plan.scored_blocks}/{total} ({plan.scored_blocks / total:.1%})"
                    f" planned_heads={histogram}"
                )
            elif getattr(self, "_head_ratio", 0):
                extra += " scored_blocks=0/0 planned_heads=-"
            if plan.cache_fallback_tokens:
                extra += f" cache_fallback_tokens={plan.cache_fallback_tokens}"
            if getattr(self, "kvb_stage_timing", False):
                if getattr(self, "kvb_operator_timing", False):
                    extra += " operator_timing=1"
                extra += _KVBStageTiming.summary(self._stage_totals.pop(rid, {}))
            logger.info(
                "KVB REUSE request=%s end_tokens=%d matched_tokens=%d planned_recompute=%d (%.1f%%) "
                "fa_reused_tokens=%d gdn_reused_tokens=%d async_pages=%d write_wait_ms=%.2f%s",
                rid, plan.end_tokens, plan.matched_tokens, plan.planned_tokens,
                100 * plan.planned_tokens / plan.matched_tokens if plan.matched_tokens else 0,
                fa, gdn, pages, wait_ms, extra,
            )

    def clear_connector_metadata(self):
        # 后处理算子可能仍引用临时视图，等待设备执行完成后再清理。
        """等待后处理结束，清理本轮临时数据并释放已消费的跨步记录。"""
        if self.kv_cache_layout_kvb is not None:
            self.device.synchronize()
            # Reuse normal cleanup sync. If worker metadata has already been
            # collected, the next decode step carries these completed scores.
            if getattr(self, "_pending_prefix_d", None) is not None:
                keys, heads, host = self._pending_prefix_d
                self._ready_prefix_d[self.tp_rank % self.tp_size] = (keys, heads, host.numpy())
                self._pending_prefix_d = None
        # 所有层保存后续状态后才释放旧记录，已被新记录替换时不误删。
        for rid, cross_step_state in getattr(self, "_kvb_restored_cross_step_states", {}).items():
            if (
                cross_step_state["consumed_layer_names"] == set(cross_step_state["layers"])
                and self.kvb_cross_step_states.get(rid) is cross_step_state
            ):
                self.kvb_cross_step_states.pop(rid)
        self._kvb_restored_cross_step_states = {}
        getattr(self, "kvb_next_step_fa_cache", {}).clear()
        getattr(self, "kvb_fa_cache", {}).clear()
        context = getattr(self, "_kvb_fa_context", None)
        if context is not None:
            context.kvb_fa_reuse = {}
            context.kvb_stage_timing = None
        if getattr(self, "_step_timing", None) is not None:
            self._step_timing.collect()
            self._step_timing = None
        self._kvb_fa_context = None
        self.kvb_denoised_states.clear()
        if getattr(self, "_kvb_processed_metadata", None) is not None and self.tp_rank % self.tp_size == 0:
            self._report_kvb_reuse(self._kvb_processed_metadata, self._step_reuse_stats)
        self._step_reuse_stats = None
        self._kvb_processed_metadata = None
        super().clear_connector_metadata()

    def get_finished(self, finished_req_ids):
        """删除已结束请求的跨步状态，再收集父类传输完成信息。"""
        self._progress_kvb_writes(requests=finished_req_ids)
        for rid in finished_req_ids:
            self._write_stats.pop(rid, None)
            getattr(self, "_stage_totals", {}).pop(rid, None)
            getattr(self, "kvb_cross_step_states", {}).pop(rid, None)
            self._reuse_totals.pop(rid, None)
        sending, receiving = super().get_finished(finished_req_ids)
        if self._end_prefix_results:
            receiving = set(receiving or ()) | self._end_prefix_results.keys()
        return sending, receiving

    def build_connector_worker_meta(self):
        meta = super().build_connector_worker_meta()
        results = self._end_prefix_results
        shards = getattr(self, "_ready_prefix_d", {})
        done = getattr(self, "_end_writes_done", {})
        if meta is None and not results and not shards and not done:
            return None
        self._end_prefix_results = {}
        self._ready_prefix_d = {}
        self._end_writes_done = {}
        base_fields = vars(meta) if meta is not None else {"is_mla": self.is_mla}
        return KVBWorkerMetadata(
            **base_fields, end_prefix_loads=results, prefix_d_shards=shards, end_writes_done=done
        )

    def shutdown(self):
        # Do not enter TP collectives during teardown. Uncommitted data pages
        # are unreachable because the keys include the unique attempt.
        for write in self._kvb_writes:
            self._finish_kvb_write(write, publish=False)
        self._kvb_writes.clear()
        getattr(self, "_timing_pool", []).clear()
        getattr(self, "_stage_totals", {}).clear()
        self._step_timing = None
        parent = getattr(super(), "shutdown", None)
        if parent is not None:
            parent()

    def handle_preemptions(self, kv_connector_metadata):
        """处理父类待保存任务，并删除被抢占请求的跨步状态。"""
        super().handle_preemptions(kv_connector_metadata)
        request_ids = (
            kv_connector_metadata
            if isinstance(kv_connector_metadata, set)
            else getattr(kv_connector_metadata, "preempted_req_ids", ())
        )
        self._progress_kvb_writes(requests=request_ids or ())
        for rid in request_ids or ():
            self._write_stats.pop(rid, None)
            getattr(self, "_stage_totals", {}).pop(rid, None)
            getattr(self, "kvb_cross_step_states", {}).pop(rid, None)
            self._reuse_totals.pop(rid, None)
