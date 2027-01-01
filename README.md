# Spark Muse Glimmer

Experimental native-inference research foundation for Meta Muse Glimmer 1.5 30B, comparing BF16 and NVFP4. **CPU-only reference and planning tools today; not a functioning GPU inference engine.** No weights, private profiles, server scripts, or benchmark results are distributed.

## Model-specific architecture

According to the [BF16 model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and [NVFP4 release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), the model is about 29.6B parameters including a perception encoder. The 52 language layers use 39 local attention layers (window 2,048) and 13 global layers, with 32 query heads, two KV heads and width 128. The published NVFP4 variant uses block-16 weights with local FP8 scales and a tensor-level FP32 scale. Its listed global cache uses NVFP4 without the tensor scale; local cache remains BF16. Activations and perception-encoder precision are mixed rather than uniformly four-bit. The reference calculations below deliberately do not assume a precise checkpoint partition.

Current research scope links to the two existing example profiles in [local-llm-lab](https://github.com/tbols2721/local-llm-lab): `muse-glimmer-1.5-bf16` and `muse-glimmer-1.5`. That project is separate; this repository neither copies its server/client configurations nor connects to them.

| Profile | Research focus |
|---|---|
| BF16 | Reference rounding, weight byte count, separate local/global KV accounting |
| NVFP4 | E2M1 nibble decode, E4M3 scale, synthetic block dot oracle, mixed-precision weight planner and BF16-local/NVFP4-global cache |

## Run offline (Python 3.11+ standard library)

```sh
python3 -m unittest discover -s tests -v
python3 .github/check_source.py
python3 -m spark_muse plan --variant bf16 --context 32768
python3 -m spark_muse plan --variant nvfp4 --context 32768 --bf16-params 1800000000 --nvfp4-params 27800000000 --nvfp4-tensors 1000 --other-bytes 4294967296
python3 -m spark_muse bf16 1.00390625
python3 -m spark_muse nvfp4-block 1032547698badcfe 0x38
```

The NVFP4 command is a **hypothetical** partition with a guessed tensor count and an explicit 4 GiB reservation. It is not the actual mixed-precision checkpoint. Default budget 128 GiB is a numerical scenario, not a claim about available unified memory. BF16's 29.6B is the approximate published total, not a file manifest.

## Accounting and oracle limits

- BF16 costs two bytes per scalar. A conceptual linear NVFP4 block uses eight packed value bytes and one E4M3 scale byte per 16 scalars, plus a four-byte per-tensor multiplier for weights. The estimator rounds aggregate FP4 count to blocks, so it does not account for per-row/per-tensor tail padding, hardware swizzle, metadata, buffers, vision processing, temporary activations, or allocator overhead. The explicit reservation represents a user-supplied scenario, not measured overhead.
- GQA KV elements per token/layer are `2 × 2 × 128 = 512`. Formula: `sequences × [13 × context × global_token_bytes + 39 × min(context, 2048) × 1024]`. Global token bytes are 1,024 for BF16 and 288 for the conceptual NVFP4 cache. This counts logical storage only, with no page rounding or sharing. Even a positive modeled margin is not a fit guarantee.
- BF16 rounding implements float32-to-BF16 round-nearest-even; the FP4 decoder treats the lower nibble as the even position. E4M3FN scales are nonnegative finite codes; decode uses an explicitly multiplicative tensor scale. Runtime checkpoints can encode a reciprocal convention or a tiled layout. The reference never reads, converts, or validates checkpoints.
- `nvfp4_dot` is a 16-element Python/float64 reference, not Blackwell tensor-core parity under a specified GPU accumulation path. It provides test vectors for future CPU/GPU differential testing.

## Roadmap

1. Document and verify exact model artifact revisions, per-tensor shape/dtype/quantization layout, tokenizer and model policy without downloading in CI.
2. Implement bounded metadata-only inspection; prove cache placement, numerical format and quantization scale conventions against known arrays.
3. Add native C/CUDA microkernels for authorized local ARM64/GB10 testing only after CPU oracles; validate actual precision/layout and report measured memory, not synthetic arithmetic.
4. Validate complete model inference and optional drafter separately; compare identical BF16/NVFP4 cases under [controlled conditions](BENCHMARK.md). No native inference milestone has been reached.

## Provenance and terms

Model artifacts are governed by their upstream terms: [Meta BF16 model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) identifies Apache-2.0 and model usage guidance; [NVFP4 model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) identifies its corresponding checkpoint. See the [NVIDIA cuDNN block-scaling documentation](https://docs.nvidia.com/cudnn/operations/BlockScaling/) and [NVIDIA Transformer Engine NVFP4 documentation](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html) for format conventions. The code here is original and does not incorporate upstream source or weights. No repository-wide license grant is made in this initial candidate. No affiliation with Meta or NVIDIA is claimed.
