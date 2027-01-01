"""Explicit numerical/storage oracles. No checkpoint loader or GPU runtime."""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, asdict

GIB = 1 << 30
TOTAL_PARAMS_APPROX = 29_600_000_000
GLOBAL_LAYERS = 13
LOCAL_LAYERS = 39
WINDOW = 2048
KV_ELEMENTS = 2 * 2 * 128  # K and V, 2 KV heads, width 128
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def bounded_int(value: int, label: str, minimum: int = 0, maximum: int = 10**15) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{label} must be an integer from {minimum} to {maximum}")
    return value


def ceildiv(n: int, d: int) -> int:
    return (n + d - 1) // d


def bf16_bits(value: float) -> int:
    """Round finite float32 to bfloat16 using ties-to-even; reject overflow."""
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("expected finite numeric value")
    try:
        bits = struct.unpack(">I", struct.pack(">f", value))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError("value exceeds float32") from exc
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    if rounded & 0x7F80 == 0x7F80:
        raise ValueError("value exceeds finite bfloat16")
    return rounded


def bf16_value(bits: int) -> float:
    bounded_int(bits, "bits", 0, 65535)
    if bits & 0x7F80 == 0x7F80:
        raise ValueError("nonfinite bfloat16 encoding")
    return struct.unpack(">f", struct.pack(">I", bits << 16))[0]


def decode_e2m1(code: int) -> float:
    bounded_int(code, "FP4 code", 0, 15)
    return math.copysign(E2M1[code & 7], -1 if code & 8 else 1)


def decode_scale_e4m3(code: int) -> float:
    """Nonnegative finite E4M3FN scale. Reject negative and NaN encodings."""
    bounded_int(code, "scale code", 0, 127)
    exponent, mantissa = (code >> 3) & 15, code & 7
    if exponent == 15 and mantissa == 7:
        raise ValueError("NaN scale")
    if exponent == 0:
        return math.ldexp(mantissa / 8, -6)
    return math.ldexp(1 + mantissa / 8, exponent - 7)


def decode_nvfp4_block(packed: bytes, scale_code: int, tensor_multiplier: float = 1.0) -> tuple[float, ...]:
    """Decode 16 codes, even element in low nibble, then multiply by local and explicit global scale.

    This linear block oracle is not a hardware-swizzled tensor or a checkpoint parser.
    The multiplier is the multiplicative dequantization convention, not an upstream
    checkpoint field. For the model-card global KV format use multiplier=1.
    """
    if type(packed) is not bytes or len(packed) != 8:
        raise ValueError("expected exactly eight packed bytes")
    if isinstance(tensor_multiplier, bool) or not math.isfinite(tensor_multiplier) or tensor_multiplier <= 0:
        raise ValueError("tensor multiplier must be finite and positive")
    scale = decode_scale_e4m3(scale_code) * tensor_multiplier
    out = tuple(decode_e2m1(c) * scale for byte in packed for c in (byte & 15, byte >> 4))
    if not all(math.isfinite(v) for v in out):
        raise ValueError("decoded value overflow")
    return out


def nvfp4_dot(a: bytes, b: bytes, a_scale: int, b_scale: int, a_multiplier: float = 1.0, b_multiplier: float = 1.0) -> float:
    result = math.fsum(x*y for x,y in zip(decode_nvfp4_block(a, a_scale, a_multiplier), decode_nvfp4_block(b, b_scale, b_multiplier), strict=True))
    if not math.isfinite(result):
        raise ValueError("dot overflow")
    return result


def nvfp4_weight_payload(params: int, tensors: int) -> int:
    """Aggregate ideal block-rounded bytes + 4-byte tensor scales, not row-aligned layout."""
    bounded_int(params, "FP4 parameters")
    bounded_int(tensors, "FP4 tensors")
    if bool(params) != bool(tensors) or tensors > params:
        raise ValueError("FP4 parameter/tensor counts inconsistent")
    return ceildiv(params, 16) * 9 + tensors * 4


@dataclass(frozen=True)
class Plan:
    variant: str
    context_tokens: int
    sequences: int
    bf16_params: int
    nvfp4_params: int
    nvfp4_tensors: int
    weight_bytes: int
    global_kv_bytes: int
    local_kv_bytes: int
    explicit_other_bytes: int
    modeled_total_bytes: int
    budget_bytes: int
    remaining_modeled_bytes: int
    assumptions: str = "Synthetic aggregate payload estimate; no hardware, checkpoint, activation, allocator or throughput measurement."

    def report(self) -> dict:
        result = asdict(self)
        result["modeled_total_gib"] = self.modeled_total_bytes / GIB
        result["within_modeled_budget"] = self.remaining_modeled_bytes >= 0
        return result


def plan(variant: str, *, context: int, sequences: int, bf16_params: int, nvfp4_params: int = 0,
         nvfp4_tensors: int = 0, other_bytes: int = 0, budget_bytes: int = 128 * GIB) -> Plan:
    if variant not in ("bf16", "nvfp4"):
        raise ValueError("unknown variant")
    bounded_int(context, "context", 1, 1_048_576)
    bounded_int(sequences, "sequences", 1, 4096)
    bounded_int(bf16_params, "BF16 parameters", 0, 10**13)
    bounded_int(nvfp4_params, "NVFP4 parameters", 0, 10**13)
    bounded_int(other_bytes, "other bytes")
    bounded_int(budget_bytes, "budget bytes", 1)
    if bf16_params + nvfp4_params == 0 or (variant == "bf16" and nvfp4_params) or (variant == "nvfp4" and not nvfp4_params):
        raise ValueError("variant and weight partition inconsistent")
    weights = 2 * bf16_params + nvfp4_weight_payload(nvfp4_params, nvfp4_tensors)
    # Model card: global layers NVFP4 block 16 without FP32 global scale; local layers BF16.
    global_token = KV_ELEMENTS * 2 if variant == "bf16" else ceildiv(KV_ELEMENTS, 16) * 9
    global_kv = GLOBAL_LAYERS * context * sequences * global_token
    local_kv = LOCAL_LAYERS * min(context, WINDOW) * sequences * KV_ELEMENTS * 2
    total = weights + global_kv + local_kv + other_bytes
    return Plan(variant, context, sequences, bf16_params, nvfp4_params, nvfp4_tensors, weights, global_kv, local_kv,
                other_bytes, total, budget_bytes, budget_bytes-total)
