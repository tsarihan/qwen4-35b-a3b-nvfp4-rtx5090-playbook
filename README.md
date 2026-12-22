# Qwen4-35B-A3B **NVFP4** on one RTX 5090 (32 GB, SM120, WSL2)

Serving NVIDIA's `nvidia/Qwen4-35B-A3B-NVFP4` (35B total / **3B active**, hybrid Gated DeltaNet +
Qwen Sparse Attention, MTP head, vision tower) on a single consumer **RTX 5090** (32 GB, SM120) in
**WSL2** with the official vLLM image, and measuring it with the same harness as the other
playbooks in this series.

**Companion repos (same model / same harness):**
- https://github.com/tsarihan/qwen4-35b-a3b-fp8-official-engines-dgx-spark-playbook (DGX Spark GB10, FP8, official engines)
- https://github.com/tsarihan/qwen4-35b-a3b-fp8-dgx-spark-gb10-playbook (DGX Spark GB10, TensorFold)
- https://github.com/tsarihan/qwen3.8-27b-rtx5090-playbook (the other RTX 5090 model)

© 2026 Tom Sarihan, Desnet AI LLC. Apache-2.0 (see `LICENSE`, `NOTICE`).

*Author accounts: GitHub [@tsarihan](https://github.com/tsarihan), Hugging Face [@tomsarihan](https://huggingface.co/tomsarihan). The Hugging Face account `tsarihan` is a different person and is unrelated to this work.*

> **Status:** decode, concurrency ladder, prefix cache and NIAH are measured on the RTX 5090.
> **The 1M needle from the GB10 playbooks is NOT runnable on a 32 GB card** — see
> [Finding 4](#4-1m-context-does-not-fit-on-a-32-gb-card).

---

## The short version

| | **RTX 5090 · NVFP4** | *DGX Spark GB10 · FP8 (ref.)* |
|---|---|---|
| script | `scripts/serve-qwen4-5090.sh` | [official-engines playbook](https://github.com/tsarihan/qwen4-35b-a3b-fp8-official-engines-dgx-spark-playbook) |
| provenance | official vLLM image + **NVIDIA NVFP4** | official vLLM image + Qwen FP8 |
| single stream (2048 tok, reasoning on) | **224 tok/s** (TTFT 0.23 s) | 46–48 tok/s |
| concurrency ladder (512 out, c=1..16) | c2 **427** · c4 **721** · c8 **744** · c16 **689** tok/s aggregate | knee 128 → 786 tok/s |
| max concurrency | **16** (`max_num_seqs`, Mamba-cache bound) | 128 (tuned) |
| prefix cache (41K tok) | TTFT 2.1 s → **0.09 s** (**24×**) | — |
| prefill | **16.7–17.9k tok/s** (TTFT 0.2 s @4K, 1.8 s @32K, 3.7 s @65K) | 3.5–3.8k tok/s |
| NIAH 5/5 | 4K, 32K, 65K, 110K, 123K (last two post-reboot) | 4K, 32K, 131K, 245K |
| **context cap** | **104,448 tokens** shipped config (gmu 0.945, 16 seq, KV 110,683); **126,720** with display off + reboot + gmu 0.97, 1 seq (KV 128,365) | 1,048,576 |
| 1M needle | ❌ doesn't fit (needs ~13 GiB KV) | ✅ 370 s |

**The one thing to take away:** Qwen4-35B-A3B fits one 32 GB consumer card **only** as NVIDIA's
mixed-precision NVFP4 checkpoint *plus* `--engram-config '{"disk_offload":true}'` — the 20.5 GB
PLE n-gram table has to move off the GPU. What remains on the card (24.8 GiB weights) leaves
**~1.7 GiB for KV cache**, and on this hybrid arch that pool pays for both attention KV **and**
one GDN (Mamba) state block per concurrent sequence (~26 MiB each). That is why
`max_num_seqs` is capped at 16 and the context at 104,448 — they trade against each other
(see [Findings](#findings)).

---

## Reproducibility — everything is pinned

| component | pin |
|---|---|
| Model weights | [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) @ `00b1f612` (46.9 GB; ModelOpt MIXED_PRECISION) |
| vLLM | `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (`vLLM 0.1.dev26393+gf247de72b`, torch 2.14.0+cu132) |
| KV cache | fp8 (`--kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8`) |
| Host | 1× NVIDIA GeForce RTX 5090 (32,607 MiB, SM120) in **WSL2** (Ubuntu 24.04), Windows driver 610.74 |
| Flags | tuned: `--moe-backend marlin --speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}' --engram-config '{"disk_offload":true}' --async-scheduling-depth 3 --enable-prefix-caching --gpu-memory-utilization 0.945 --max-num-seqs 16 --max-model-len 104448` |

**Tags are not pins**: `:qwen4` moves; the script pins the digest above.

## Sources and provenance

| component | source | first-party? |
|---|---|---|
| NVFP4 weights | [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) (ModelOpt MIXED_PRECISION, base `Qwen/Qwen4-35B-A3B`) | ✅ NVIDIA |
| vLLM image + qwen4 flags | Docker Hub `vllm/vllm-openai:qwen4` (same image as the GB10 official-engines playbook) | ✅ vLLM project |
| Tests | `scripts/qwen4_tests.py` (from the GB10 official-engines playbook) | ✅ this series |

No patches, no custom builds, no community quantizations. Every flag used is a stock flag of the
pinned image.

---

## Quick start

```bash
git clone https://github.com/tsarihan/qwen4-35b-a3b-nvfp4-rtx5090-playbook
cd qwen4-35b-a3b-nvfp4-rtx5090-playbook/scripts

# 1. weights (46.9 GB) on ext4 inside WSL — not on /mnt/c
hf download nvidia/Qwen4-35B-A3B-NVFP4 --local-dir ~/models/Qwen4-35B-A3B-NVFP4

# 2. serve (tuned profile, port 8000)
./serve-qwen4-5090.sh tuned
# PROFILE=throughput  # MTP off
# PROFILE=recipe      # MTP 3 (GB10 recipe setting)

# 3. tests
API=http://localhost:8000 MODEL=Qwen4-35B-A3B python3 qwen4_tests.py decode
API=http://localhost:8000 MODEL=Qwen4-35B-A3B python3 qwen4_tests.py sweep 1,2,4,8,16
API=http://localhost:8000 MODEL=Qwen4-35B-A3B python3 qwen4_tests.py prefix 64000
API=http://localhost:8000 MODEL=Qwen4-35B-A3B python3 qwen4_tests.py niah 4096,32768,65536
```

All ladders: unique prompt per stream, 512 output tokens, temperature 0, streaming, thinking on
(the model's default). Aggregate = total output tokens / wall time of the batch.

**Before you start:** keep ≥ 50 GB disk free inside WSL (46.9 GB weights), make sure the display
is **not** on the RTX 5090 (put it on the iGPU — a display on the card costs ~270 MiB that the KV
cache needs), and remember `--gpu-memory-utilization` ceiling on WSL is **~0.945** (WSL reserves
~1.6 GiB). If the card is in a desktop that also drives a display, unplugging the display cable
is enough — no reboot needed.

---

## Results

### Single stream — `decode` (2048 out, reasoning on)
| run | tok/s | TTFT |
|---|---|---|
| 5090 final (gmu 0.945, 104,448 ctx) | **224.2** | 0.23 s |
| 5090 (gmu 0.94, 97,152 ctx) | 222.4 | 0.17 s |

### Concurrency ladder — `sweep` (512 out/stream, TTFT p50)
| conc | per-stream tok/s | aggregate tok/s | TTFT p50 | TTFT max |
|---|---|---|---|---|
| 1 | 236.6 | 211.3 | 0.26 s | 0.26 s |
| 2 | 227.9 | **427.2** | 0.11 s | 0.11 s |
| 4 | 196.9 | **721.4** | 0.13 s | 0.13 s |
| 8 | 169.0 | **743.8** | 0.12 s | 3.33 s |
| 16 | 139.9 | 688.9 | 3.20 s | 9.58 s |

`max_num_seqs` = 16 is the ceiling on this card (see Finding 3), so the ladder stops there.
Knee (TTFT p50 still < 5 s) = **16**. At 16 streams the p50 TTFT of 3.2 s is already queueing.

### Prefix cache — `prefix 64000` (41,384-token prompt)
| pass | TTFT | code found |
|---|---|---|
| 1 (cold) | 2.1 s | ✅ `ZEBRA-FACET-2210` |
| 2 (cached) | **0.09 s** | ✅ |

**24× speedup**, correct answer both passes.

### NIAH — 5 needles at 10/30/50/70/90 % depth
| target | prompt tok | needles | TTFT | prefill tok/s |
|---|---|---|---|---|
| 4K | 4,172 | **5/5** | 0.2 s | 16.7k |
| 32K | 33,059 | **5/5** | 1.8 s | 17.9k |
| 65K | 65,513 | **5/5** | 3.7 s | 17.9k |

Not run: 131K/245K NIAH and the 1M needle — they exceed the context cap (104,448 shipped config; 126,720 max post-reboot, see Finding 7).

---

## Findings

### 1. Only the mixed-precision NVFP4 checkpoint fits, and only with the PLE table on disk
`nvidia/Qwen4-35B-A3B-NVFP4` is **not** a uniform FP4 checkpoint. From the safetensors headers:
experts NVFP4 (19.73 GB), PLE n-gram table FP8 (20.48 GB), everything else (attention, shared
experts, embeddings, vision, MTP) FP8/BF16 (6.65 GB) — 46.9 GB total. On a 32 GB card the
weights alone are 24.8 GiB after `--engram-config '{"disk_offload":true}'` moved the 20.5 GB
PLE table off the GPU. Without `disk_offload` there is no way to fit.

### 2. Memory math — where the 32 GB goes (gmu 0.945, 104,448 ctx)
- weights + non-torch: **25.19 GiB** (model load reported 24.81 GiB)
- CUDA graphs: **0.88 GiB**
- transient activations: **1.6 GiB**
- KV cache: left over = **~1.7 GiB → 110,683 tokens** (KV block size 2112 tokens; fp8)

### 3. `max_num_seqs` is a Mamba-cache budget, not just a scheduler knob
Qwen4's Gated DeltaNet layers need one cache block per sequence. At the default 256:
`ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (100)`.
Raising sequences eats the same pool as KV: at `max_num_seqs=16` the KV pool is big enough for
104,448 tokens; **the context cap and concurrency trade 1:1 against each other** — reducing
`max_num_seqs` buys context, increasing it buys streams. The shipped config
(`max-num-seqs 16`, `max-model-len 104,448`, `gmu 0.945`) is the balanced point.

### 4. 1M context does not fit on a 32 GB card
The GB10 playbooks serve the same model at 1,048,576 tokens on 128 GB unified memory. On the
5090 the KV budget is ~1.7 GiB: 262,144 tokens alone needs ~3.24 GiB of KV (vLLM's own estimate),
and a 1M-token request needs ~13 GiB. **The 1M needle and 245K NIAH remain GB10-only numbers.**

### 5. The display on the 5090: unplugging frees ~270 MiB, a reboot is needed to free the rest
Idle (nothing on the card): **905 MiB** with a display attached → **633 MiB** right after
unplugging the display cable. Windows keeps the display session (dwm.exe, 1920×1200) on the 5090
until a **reboot**; after rebooting with no cable on the 5090 it idles at **0 MiB** and the
driver reports no display output on the card. With the card truly display-free, gmu **0.97**
boots (the first 633 MiB step alone raised the cap 97,152 → 104,448 at gmu 0.945).

### 7. Post-reboot context ladder — how far a 32 GB card can actually go
After moving the display off the 5090 and rebooting (VRAM idle 0 MiB), with `--gpu-memory-utilization 0.97`:

| `max_num_seqs` | `max-model-len` | KV tokens | NIAH at the top of the range |
|---|---|---|---|
| 16 | 109,824 | 113,007 | — |
| 8 | 120,384 | 122,010 | 110,086 tok → **5/5** (TTFT 9.2 s, 11.9k tok/s) |
| 1 | **126,720** | 128,365 | 122,954 tok → **5/5** (TTFT 9.1 s, 13.5k tok/s) |

vLLM still reports "Free memory on device (30.0/31.84 GiB)" — WSL caps what CUDA sees — so the
gain comes entirely from the higher `gpu_memory_utilization` now that nothing else is on the card.
Each halving of `max_num_seqs` buys ~5–10K tokens; 126,720 is the ceiling (1 stream).
Results: `results/niah-5090-120k.json`, `results/niah-5090-126k.json`.

### 6. What we did NOT test / known limits
- SWE-bench Pro / evalplus (the GB10 FP8 playbooks have SWE-bench pending too).
- MTP off (`throughput`) and MTP 3 (`recipe`) profiles were not benchmarked on this card.
- Numbers are single runs (n=1); the 5090 is shared with the desktop, expect a few % jitter.

---

## Repository layout

```
README.md            this file
NOTICE, LICENSE      Apache-2.0
docs/JOURNEY.md      what we tried, what failed, what fixed it
scripts/
  serve-qwen4-5090.sh   vLLM serve (pinned image, tuned/throughput/recipe profiles)
  qwen4_tests.py        decode | prefix | sweep | niah | needle1m (same as the GB10 playbooks)
results/
  decode-5090-final.json, sweep-5090-final.json, prefix-5090-final.json, niah-5090-final.json
  niah-5090-120k.json, niah-5090-126k.json   (post-reboot context ladder, Finding 7)
  decode-5090-tuned.json, sweep-5090-tuned.json, prefix-5090-tuned.json, niah-5090-tuned.json
  qwen4-5090-final.log  container log of the final boot (memory accounting lines)
```

`*-tuned` = the first working config (gmu 0.94, 97,152 ctx, before the display was moved);
`*-final` = the shipped config (gmu 0.945, 104,448 ctx).
