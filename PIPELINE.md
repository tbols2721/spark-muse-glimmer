# Pipeline, architecture and maintenance guide

## Scope and architecture

Spark Muse Glimmer. First-party, CPU-only numerical planning and reference code under `spark_muse/`. BF16 path rounds float32 nearest-even and models weight and local/global KV accounting; conceptual NVFP4 path decodes E2M1 nibbles and E4M3 scales, computes a synthetic block dot and models mixed-precision partition with local BF16/global NVFP4 cache. [BENCHMARK.md](BENCHMARK.md) is a future controlled comparison protocol, not measured results.

Independent research, not a delivered inference engine. Read [README.md](README.md) and [AGENTS.md](AGENTS.md). Configuration reviewed 2027-01-01 at [98e3214dd82a](https://github.com/tbols2721/spark-muse-glimmer/tree/98e3214dd82a850ae8b0280a6b47ba24ab732ed7). Preserve source/terms and explicit distinction between arithmetic, synthetic correctness and measured hardware evidence.

## Current CI

[CPU reference integrity](.github/workflows/ci.yml) runs on pull requests, pushes to main and manual workflow dispatch. `reference` (Ubuntu 24.04, 5 min) pinned checkout without retained credential, tracked-source/credential-pattern check then CPU unit tests. `Full tracked-source Gitleaks scan` (job ID `secret-scan`, Ubuntu 24.04, 5 min) independent pinned checkout and redacted scan of exact committed snapshot.

Default permissions are `contents: read`; Actions are pinned to complete SHAs. No publisher, GPU runner, deploy or model download job exists. Manual dispatch only repeats offline checks. No custom secret is referenced; the built-in checkout token is short-lived and not persisted. Do not configure PATs, model API keys or credentials for this pipeline.

## Local verification

Python 3.11+ standard library, Git and Bash; local CPU reference requires no package manager or network. Use an isolated source checkout. The Gitleaks step separately needs Bash, curl, tar, SHA-256 tooling and access to its public tool release. Run the existing CPU-only commands on synthetic data:

```sh
python3 .github/check_source.py
python3 -m unittest discover -s tests -v
python3 -m spark_muse plan --variant bf16 --context 32768
python3 -m spark_muse plan --variant nvfp4 --context 32768 --bf16-params 1800000000 --nvfp4-params 27800000000 --nvfp4-tensors 1000 --other-bytes 4294967296
python3 -m spark_muse bf16 1.00390625
python3 -m spark_muse nvfp4-block 1032547698badcfe 0x38
git diff --check
```

Reference tests exercise synthetic BF16 and FP4 format handling, numeric edge cases, hypothetical byte planning and CLI output. A 16-value scalar dot is a Python/float64 oracle, not a Blackwell tensor-core experiment. No models or runtime configurations are loaded, copied or contacted.

## Security checks and trust boundaries

`python3 .github/check_source.py` self-tests limited credential/credential-bearing URL patterns, restricts root file names and source directories/suffixes, rejects unsafe/symlink paths and source files over 256 KiB, reads UTF-8 and parses Python AST. Add individual reviewed documentation path only, not unrestricted root files. This is not comprehensive DLP or a full scanner.

The separate inline scanner step in `.github/workflows/ci.yml` downloads Gitleaks 8.30.1 over HTTPS, verifies its pinned archive SHA-256, uses default rules with no repository allow/inline suppressions and scans a clean committed snapshot with 100% redaction. It does not scan ignored data, local environments or complete Git history. Stop on acquisition, integrity or scanner error. Do not expose matched values, copy private files, or relax the exact source boundary. There is no third-party Python dependency graph in this milestone, and no dedicated CodeQL, package-advisory or OS vulnerability scan is configured.

No credentials, host identifiers, real prompts, user configurations, logs, model weights, checkpoints or compiled runtime binaries belong in Git, tests or CI artifacts. Do not inspect real model files, caches or local GPU state when documenting or testing this project. Rotate or revoke a confirmed leaked token and review historical exposure separately. Upstream artifacts and licenses are external; a source URL/model card or public project does not grant redistribution rights. Preserve origin citations and current independent-source license posture.

## Numerical limits and staged future work

BF16 and NVFP4 projected counts are based on explicit modeled assumptions, not the exact checkpoint partition. Conceptual block packing/scale bytes and separate local/global cache formulas exclude alignment, metadata, runtime memory and actual tensor layout. Default 128 GiB budget is an arithmetic scenario, not measured shared memory. Retain original upstream model/format citations and license boundaries.

Before any separately approved actual model experiment, review exact model/tokenizer/config/runtime revisions and license, model-supplied code risk, bounded metadata-first loading, actual numerical tolerance and small CPU oracle agreement. Plan explicit resource limits and abort conditions. Match actual tokens, precision and context to a separately reviewed baseline; report failures, measured memory, sample count and uncertainty rather than predicted or selected best-case results. Do not execute that work via this routine documentation/test pipeline.

## Change control, release and rollback

Active main rules require pull requests with resolved review threads, up-to-date successful status contexts `Full tracked-source Gitleaks scan`, `reference`, and no bypass actors; required approval count is zero, independent review remains project practice. Default-branch deletion/non-fast-forward and version-tag updates/deletion are blocked. Use normal reviewed PRs, not administrative bypass or forced changes.

Main merge publishes source only. No build artifact, model package, registry, benchmark or endpoint is released or deployed. Verify exact head and main checks. Do not update tags, overwrite an asset or mint a release for a documentation-only change. Future GPU or model runtime deployment is separate work requiring explicit approval; no built runtime can be rolled back by this pipeline.

If a bounded source gate, test or scanner fails, inspect exact job and redacted output, fix the underlying source or numerical issue, and rerun. Preserve original source and exact reviewed provenance. Revert changes through a reviewed PR rather than retagging or rewriting history. Keep synthetic plan results separate from operating device evidence and preserve user local data.
