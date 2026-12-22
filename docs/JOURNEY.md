# Journey — Qwen4-35B-A3B NVFP4 on a single RTX 5090 (32 GB, WSL2)

What we tried, what broke, what fixed it. Ordered chronologically, 2026-12-21.

## 1. The task

Serve Qwen4-35B-A3B on OMEN (RTX 5090, 32 GB, SM120, WSL2 Ubuntu 24.04) with vLLM, using the
same harness (`qwen4_tests.py`) and test shapes as the GB10 playbooks, then write it down.

The GB10 playbooks ran Qwen's own `Qwen/Qwen4-35B-A3B-FP8` (60 GB) on a 128 GiB GB10. Neither
the FP8 checkpoint nor the 128 GiB fit in 32 GB, so the questions were:
- which checkpoint fits? → NVIDIA's `nvidia/Qwen4-35B-A3B-NVFP4` (46.9 GB, ModelOpt
  MIXED_PRECISION; only the routed experts are NVFP4, the PLE n-gram table is FP8 20.5 GB).
- which flags move enough of it off the GPU? → `--engram-config '{"disk_offload":true}'`.

## 2. Setting up

- Original OMEN WSL (Ubuntu-24.04, user golden7) has docker 29.6.1 with GPU, vllm 0.22 env etc.
  Docker GPU passthrough works (`docker run --gpus all ... nvidia-smi` → RTX 5090).
- Pulled the same pinned image as the GB10 official-engines playbook:
  `vllm/vllm-openai@sha256:63a160da…d286` (vLLM 0.1.dev26393+gf247de72b, torch 2.14.0+cu132).
  It is multi-arch (amd64 manifest exists); it includes SM120 kernels — first boot JIT-compiled
  the GDN CuTe-DSL kernels for SM120 (`gdn_delta_rule_dsl_sm120a_cute_dsl`), ~1-2 min.
- Downloaded `nvidia/Qwen4-35B-A3B-NVFP4` (46.9 GB) to `~/models` (ext4 in WSL, not /mnt/c).
- `--moe-backend marlin`, MTP 1, fp8 KV and `--async-scheduling-depth 3` taken from the GB10
  tuned profile.

## 3. Failure 1 — max_model_len 262144 too big
```
Available KV cache memory: 1.75 GiB
ValueError: To serve at least one request with the model's max seq len (262144),
(3.24 GiB KV cache is needed, which is larger than the available KV cache memory (1.75 GiB).
... estimated maximum model length is 122496.
```
Weights loaded fine (24.81 GiB) — the rest of the 32 GB went to CUDA graphs (0.88 GiB) and
activations (1.6 GiB), leaving ~1.7 GiB for KV. Lowered `max-model-len`.

## 4. Failure 2 — max_num_seqs default 256 > Mamba blocks
```
ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (100).
```
Qwen4's Gated DeltaNet layers reserve one state block per sequence. With 256 sequences the
Mamba cache alone ate the pool. Tried `max-num-seqs 100` → KV left 0.14 GiB (too small).
Tried 16 → KV 1.44 GiB at gmu 0.94 → vLLM estimated max model length 97,152. Booted with
`max-num-seqs 16`, `max-model-len 97152`, gmu 0.94: **KV 106,404 tokens**, ready.

## 5. Display cable off the 5090
The desktop display on the RTX 5090 cost ~270 MiB of VRAM at idle (905 MiB → 633 MiB after
moving the display to the iGPU by unplugging the cable; no reboot needed). With that headroom,
gmu 0.945 + `max-num-seqs 16` + `max-model-len 104448` booted: **KV 110,683 tokens,
max concurrency 1.06× for 104,448 tokens**.

On WSL `--gpu-memory-utilization` ceiling is ~0.945 (WSL reserves ~1.6 GiB) — same note as the
Qwen3.8-27B RTX 5090 playbook.

## 6. Tests (same harness as the GB10 playbooks)

| test | final config |
|---|---|
| decode (2048 out) | 224.2 tok/s, TTFT 0.23 s |
| sweep 1,2,4,8,16 | aggregate 211 / 427 / 721 / 744 / 689 tok/s; TTFT p50 0.26/0.11/0.13/0.12/3.20 s |
| prefix 64000 (41,384 tok prompt) | cold 2.1 s → cached 0.09 s (24×), answer correct both passes |
| NIAH 4K / 32K / 65K | 5/5, 5/5, 5/5; prefill 16.7k / 17.9k / 17.9k tok/s; TTFT 0.2 / 1.8 / 3.7 s |

Not run: 131K/245K NIAH and the 1M needle — the context cap is 104,448 tokens on this card
(1M KV would need ~13 GiB).

## 7. Dead ends / notes

- `nvidia/Qwen4-35B-A3B-NVFP4` is mixed precision; the 20.5 GB PLE n-gram table must be
  disk-offloaded (`--engram-config '{"disk_offload":true}'`) or nothing fits.
- `--max-num-seqs 100` boots the scheduler but leaves 0.14 GiB KV → still fails max-model-len.
- The KV pool on this arch pays for both attention KV (block 2112 tokens) and GDN state per
  sequence (~26 MiB/seq) — context and concurrency are two ends of the same 1.7 GiB pool.
- Numbers are n=1; the 5090 is also the desktop GPU (though the display was moved off).

## 8. Post-reboot: display off the 5090, context ladder

After moving the monitor fully to the iGPU (no cable on the 5090) and rebooting:
- VRAM idle = **0 MiB** (the 633 MiB display session does not clear until reboot; the cable
  removal alone only dropped 905 → 633 MiB).
- `--gpu-memory-utilization 0.97` now boots and gives a context ladder as `max_num_seqs` falls:
  16 → 109,824 tokens; 8 → 120,384; 1 → **126,720** (KV 128,365 tokens).
- NIAH: 110,086 tok → 5/5 (TTFT 9.2 s); 122,954 tok → 5/5 (TTFT 9.1 s, 13.5k tok/s prefill).
- vLLM still reports "Free memory on device (30.0/31.84 GiB)" — WSL caps what CUDA can see.
  Results: `results/niah-5090-120k.json`, `results/niah-5090-126k.json`.
