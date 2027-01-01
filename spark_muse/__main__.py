from __future__ import annotations
import argparse
import json
from .reference import GIB, TOTAL_PARAMS_APPROX, bf16_bits, bf16_value, decode_nvfp4_block, plan


def main(argv=None):
    parser=argparse.ArgumentParser(description="Muse Glimmer CPU-only synthetic planning/reference tool")
    subs=parser.add_subparsers(dest="cmd", required=True)
    p=subs.add_parser("plan")
    p.add_argument("--variant", choices=("bf16","nvfp4"), required=True)
    p.add_argument("--context", type=int, required=True)
    p.add_argument("--sequences", type=int, default=1)
    p.add_argument("--bf16-params", type=int)
    p.add_argument("--nvfp4-params", type=int, default=0)
    p.add_argument("--nvfp4-tensors", type=int, default=0)
    p.add_argument("--other-bytes", type=int, default=0)
    p.add_argument("--budget-gib", type=int, default=128)
    q=subs.add_parser("bf16")
    q.add_argument("value", type=float)
    q=subs.add_parser("nvfp4-block")
    q.add_argument("packed_hex")
    q.add_argument("scale", type=lambda s:int(s,0))
    q.add_argument("--tensor-multiplier", type=float, default=1.0)
    a=parser.parse_args(argv)
    try:
        if a.cmd=="plan":
            if a.variant=="nvfp4" and a.bf16_params is None:
                raise ValueError("NVFP4 requires an explicit BF16 parameter partition; use --bf16-params 0 only for a hypothetical all-FP4 payload")
            result=plan(a.variant, context=a.context, sequences=a.sequences, bf16_params=TOTAL_PARAMS_APPROX if a.bf16_params is None else a.bf16_params,
                        nvfp4_params=a.nvfp4_params, nvfp4_tensors=a.nvfp4_tensors, other_bytes=a.other_bytes, budget_bytes=a.budget_gib*GIB).report()
        elif a.cmd=="bf16":
            bits=bf16_bits(a.value);result={"kind":"CPU reference", "bits":f"0x{bits:04x}","decoded":bf16_value(bits)}
        else:
            if len(a.packed_hex)!=16 or any(c not in "0123456789abcdefABCDEF" for c in a.packed_hex):raise ValueError("packed_hex must have exactly 16 hex characters")
            result={"kind":"CPU reference", "decoded":decode_nvfp4_block(bytes.fromhex(a.packed_hex),a.scale,a.tensor_multiplier)}
        print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
    except (ValueError,OverflowError) as exc:
        parser.error(str(exc))

if __name__=="__main__":main()
