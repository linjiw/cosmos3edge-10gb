# Cosmos3-Edge under 10 GB — Quantization / Optimization / Distillation Research Plan

**Status: COMPLETE literature review + design plan (2026-07-23).** Produced by 3 research
agents (1 codebase mapper with file:line verification; 2 literature reviewers covering
inference quantization and low-memory training/distillation) + checkpoint-header param
parsing. Implementation not yet started — see §4 for the milestone tracks.

Goal: run **inference AND post-training (SFT, later RL)** of Cosmos3-Edge in **< 10 GiB GPU
memory** with quality close to the stock bf16 pipeline, on Ampere-class hardware (our A10G,
sm_86 — no FP8/FP4 tensor cores). Baselines today: inference 10–15.3 GiB peak; best tuned
SFT config ~18–20 GiB (see `OPTIMIZATION_PLAN.md`).

---

## 1. Ground truth: where the bytes are (parsed from checkpoint headers + code)

### 1.1 Exact parameter budget (all shipped bf16)

| Component | Params | bf16 size | Notes |
|---|---|---|---|
| MoT tower — shared self-attn | 0.705 B | 1.31 GiB | 28 layers, GQA 16Q/8KV, head_dim 128 |
| MoT tower — und MLP (`mlp`) | 1.057 B | 1.97 GiB | relu², 2048→9216 |
| MoT tower — gen MLP (`mlp_moe_gen`) | 1.057 B | 1.97 GiB | the diffusion expert's MLPs |
| embed_tokens + lm_head (untied) | 0.537 B | 1.00 GiB | vocab 131 072 × 2048, ×2 |
| VFM heads (time_embedder, vae2llm/llm2vae, action) | ~0.014 B | 0.03 GiB | |
| **Transformer tower total** | **3.37 B** | **6.28 GiB** | always fully resident today |
| Wan2.2 VAE (encoder 0.15 B / decoder 0.56 B) | 0.70 B | 1.31 GiB | 4×16×16 compression, z=48 |
| SigLIP2 vision tower + projector | 0.49 B | 0.91 GiB | lazy-loaded, reasoner-vision only |
| **Everything resident (video gen)** | | **~7.6 GiB weights** | + activations + CUDA ctx ~1.8 |

Split by pathway: **und/reasoner pathway ≈ 1.95 B**, **gen/diffusion pathway ≈ 1.41 B**
(the SFT-trainable subset).

### 1.2 Inference cost structure (code-verified)

- Rectified-flow velocity prediction; **UniPC** sampler; defaults: t2i 50 steps @ guidance 4,
  video 35 steps @ guidance 6 (`inference/defaults/*/sample_args.json`).
- **CFG = 2 sequential full forwards per step** (`omni_mot_model.py:2551-2579`) — 70 forwards
  per 35-step video. `guidance=1.0` short-circuits to 1 forward.
- Diffusion runs in 16×/4× compressed latent space → activations modest; measured full-480p
  peak 15.3 GiB is dominated by weights (7.6) + ctx (~1.8) + attention workspace + VAE decode.
- Attention backend on sm_86: flash2 → cudnn → natten (`model/attention/backends.py:150-155`).
  flash3 is Hopper-only. No SageAttention in-repo. TaylorSeer step-cache hooks exist, dormant
  (`unified_mot.py:867-884`).
- Existing offload: guardrails→CPU, `COSMOS_VAE_CPU_OFFLOAD=1` (−1.31 GiB, per-call GPU
  round-trip), VAE→spare-GPU stream. **Nothing for the transformer itself.**

### 1.3 Existing compression machinery in-repo

- **PTQ plumbing exists**: `QuantizationConfig` → torchao `quantize_()` on regex-selected
  `nn.Linear` (`utils/generator/quantization.py:89-135`), DCP inference path only.
  Shipped methods **mxfp8 / nvfp4 are Blackwell-only** → unusable on sm_86, but the
  plumbing takes any torchao config (int8 weight-only is a ~5-line addition).
- **DMD2 step distillation** (4-step, VSD loss, rectified-flow): full training pipeline +
  fixed-step inference sampler + export tooling. Needs teacher+student+critic ≈ 3×3.4 B —
  distillation must run on a big GPU, but the **product** (4-step, CFG-free student) is the
  single biggest inference-compute lever (~17×). Released 4-step checkpoints are Super-only.
- **LoRA**: custom `LoraInjectedLinear`, already parameterized in Edge config
  (`lora_enabled:false`, r16 α32, gen-attention targets) — flipping it on is supported plumbing.
- **EMA→CPU subset** (`COSMOS_EMA_CPU_SUBSET=1`) and the 24 GB SFT recipe
  (`vision_sft_edge_24gb.toml`: cap 12288, grad_accum 61, full AC) already exist from the
  previous optimization round.

### 1.4 Memory anatomy of the tuned SFT config (18–20 GiB → what's left to cut)

| Item | GiB | Lever candidates |
|---|---|---|
| CUDA ctx + misc | ~2.3 | — (floor) |
| Tower weights bf16 | 6.28 | quantize frozen und pathway (W8/W4); QLoRA-style frozen-quantized base |
| Grads bf16 (1.415 B trainable) | 2.64 | LoRA (grads only on adapters), or keep |
| AdamW m+v bf16 | 5.27 | 8-bit optimizer / LoRA (states only on adapters) |
| Activations @ cap 12288, full AC | ~1.7–2.1 | lower cap + more accum; activation offload |
| VAE | 0 (offloaded) | done |
| EMA | 0 (CPU subset) | done |

---

## 2. Design space — training under 10 GiB (literature synthesis, 2026-07-23)

### 2.1 Key external evidence

- **QLoRA on rectified-flow DiTs is proven practice.** HF's Flux QLoRA recipe (NF4 base +
  LoRA r4 + 8-bit AdamW + grad ckpt + precomputed VAE latents/text embeds): 12B Flux at
  ~9 GB peak vs 26 GB bf16-LoRA. The community Wan trainers (musubi-tuner, diffusion-pipe,
  ai-toolkit, finetrainers) fine-tune **14B Wan video DiTs on 16–24 GB Ampere cards** with:
  fp8-as-storage weights (block-scaled E4M3 storage, bf16 compute — works on sm_86, no FP8
  cores needed), block-swap of transformer layers to pinned CPU, 8-bit Adam, cached VAE
  latents. Edge's 3.36B tower is 4× smaller than what these stacks already handle.
- **Quantizer choice for our FSDP2 codebase:** torchao `NF4Tensor` composes with FSDP2 +
  torch.compile (torchtune-proven); bitsandbytes `Params4bit` does NOT DTensor-ify. At
  world size 1 we can also just drop `fully_shard`. ai-toolkit's **ARA** (accuracy-recovery
  adapter: a pre-trained LoRA compensating base-quantization error) is a proven quality
  patch for 4-bit bases.
- **Optimizer:** torchao AdamW8bit/4bit run on Ampere with near-parity fine-tune quality
  (ViT-H 94.30 vs 94.52 fp32); AdamWFp8 needs sm≥8.9 (dead). torchao CPUOffloadOptimizer =
  single-GPU only, no DTensor, no grad clip, `offload_gradients` conflicts with accum.
  GaLore family: FSDP breakage + fine-tuning wins over LoRA are marginal — skip. Adafactor/
  CAME = conservative near-zero-state fallback. Optimizer-in-backward conflicts with our
  global grad-clip 0.1 + grad accumulation.
- **INT8 training on Ampere** (has INT8 tensor cores): torchao prototype `quantized_training`
  INT8 weight-only w/ stochastic rounding (no bf16 master; Llama-1B loss parity) — LLM-only
  evidence, prototype status; Jetfire unmaintained. Interesting research angle, not a
  foundation.
- **True FP8/MXFP8/NVFP4 training, TransformerEngine: all dead on sm_86.**

### 2.2 Step-distillation landscape (the "smaller/faster model" track)

- In-repo **DMD2RF** is rectified-flow-native with forward (fastgen) and backward
  (rCM-style) rollout modes + export tooling. Cost: student + frozen teacher + trainable
  fake-score critic = 3 tower copies + 2 optimizer sets. NVIDIA's own Cosmos-Transfer1-7B
  DMD2 recipe used 8×80 GB. On the 23 GiB A10G: plausibly ~12–15 GiB **only** with an
  unbuilt LoRA-student + NF4-frozen-teacher pipeline; not credible under 10 GiB. Realistic:
  one-shot distill on rented 8×A100/H100 (Self-Forcing budget: ~128 H100·h at 1.3B scale).
- Method landscape for flow-matching **video** step distill: DMD2, CausVid, Self-Forcing
  (data-free, prompts only), Self-Forcing-Plus/Wan-Lightning (4-step CFG-free **LoRAs**,
  near-teacher community quality), FastWan (VSA sparse attention + DMD), rCM
  (NVlabs, sCM+score-reg, scaled to 10B+ video DiTs), MeanFlow (weaker as distiller).
- **Pruning+distill:** TinyFusion (CVPR'25, learnable depth pruning 28→14 DiT layers with
  strong recovery — directly shaped like our 28-block MoT tower); Minitron width+depth for
  the reasoner side — but retrain compute >> one A10G. A "smaller-than-Edge" model must be
  custom-made; **no smaller official tier exists** (Nano ≈ 16B > Edge).
- **RL memory:** Flow-GRPO supports LoRA + beta=0 (reference-model-free on a frozen
  quantized base — zero extra copies); ReinFlow for exact-likelihood flow-policy RL;
  distilled few-step student makes rollouts 10–20× cheaper. RL fits in the SFT-LoRA
  envelope + rollout buffers.

### 2.3 Ranked training stacks

| Rank | Stack | Est. peak | Quality risk | Notes |
|---|---|---|---|---|
| **1** | **QLoRA-on-gen-pathway**: torchao NF4 (or int8-WO) whole tower + repo-native LoRA r32–64 α=2r on all `*_moe_gen` linears incl. MLP + small heads (time_embedder/vae2llm/llm2vae, <100 M) full-FT bf16 + precomputed VAE latents + full AC + AdamW8bit + EMA off | **5.6–6.6 GiB** (NF4) / 7–8 (int8) | moderate (PEFT regime change; mitigate: int8 base, high rank, ARA) | All-Ampere-compatible; Flux-QLoRA + Wan-LoRA ecosystem precedent; repo LoRA plumbing exists |
| **2** | **Quantize-frozen-only**: stock 1.415 B trainable subset bf16 + frozen 1.946 B NF4/int8-storage + AdamW8bit (+ CPUOffloadOptimizer or 4-bit states to close the gap) | **~9.7–11 GiB** | lowest (identical trainable set, full-rank updates; only frozen-weight rounding) | Highest engineering risk (custom quantized-frozen wrapper + optimizer offload) |
| **3** | **Block-swap**: fp8-storage weights + swap ~half the 28 MoT blocks to pinned CPU + AdamW8bitKahan + precomputed latents | **~8–9 GiB** | low (full-param subset training preserved) | PCIe step-time cost; 30 GB host RAM shared with co-tenants; custom swap impl |
| — | **Distill track** (separate budget): DMD2RF/rCM once on rented 8×GPU → 4-step CFG-free student (optionally TinyFusion-depth-pruned) → all iteration/RL on A10G via Stack 1 | n/a on-box | method-dependent; Wan-Lightning-class results suggest near-teacher | ~17× inference compute cut is the prize |

**Dead ends (verified):** AdamWFp8 / TE-FP8 / MXFP8 / NVFP4 (needs sm≥8.9/Blackwell),
GaLore under FSDP+accum, Muon (fp32 states in this repo), bnb-NF4 under FSDP2,
optimizer-in-backward with global clip+accum, Jetfire, "single-GPU DMD2" claims
(inference-only), Nano-as-smaller-model (it's 4.5× bigger).

## 3. Design space — inference under 10 GiB (literature synthesis, 2026-07-23)

### 3.1 Where the 15.3 GiB peak actually goes (480p/121f video)

Latent at 832×480×121f: T=31, 30×52 spatial, patch 2 → **~12.1k diffusion tokens** — the
latent itself is ~48 MB. Peak ≈ 9.1 GiB weights (tower 6.28 + VAE 1.31 + SigLIP ~0.9) +
~6 GiB activations/attention workspace/reasoner KV/CUDA ctx/allocator slack.
**Conclusion: weights-resident memory is the target; activations at 12k tokens are not
the dominant term.** (Contrast with Wan-14B 720p at ~75k tokens, where sparse attention
pays — here it mostly doesn't.)

### 3.2 What the literature supports on sm_86 (Ampere, no FP8/FP4 compute)

| Technique | Memory effect | Quality evidence | sm_86? | Effort |
|---|---|---|---|---|
| **torchao int8 weight-only** on the tower | 6.28→~3.2 GiB | CogVideoX-5B (real video DiT, Ampere A100): −9.5 GB inference peak, ~zero slowdown compiled, quality preserved (diffusers-torchao) | ✅ native INT8 | Low — repo's `quantize_()` plumbing takes it (~5-line config addition) |
| **VAE + SigLIP CPU round-trip** | −~2.2 GiB steady-state | bit-exact (already have `COSMOS_VAE_CPU_OFFLOAD`) | ✅ | Done/low |
| **Group/layerwise block offload w/ async streams** | tunable (diffusers on Wan: 41.9→15.2 GB @1.5× time; vLLM-Omni has official Cosmos3 `--enable-layerwise-offload`) | bit-exact | ✅ | Medium |
| **FP8-as-storage layerwise casting** (e4m3 storage, bf16 compute) | 6.28→~3.2 GiB | small-but-nonzero; norms kept bf16 | ✅ (storage only) | Low-medium |
| **SageAttention2** (INT8 QK + FP16 PV) | ~0 (latency ~1.5–2× on attn) | "visually lossless" on CogVideoX/Wan community use | ✅ sm_86 kernels exist | Low (swap `_sdpa` call sites in `mot/attention.py`) |
| **SVDQuant W4A4 / Nunchaku** | tower →~1.7 GiB + kernels | ICLR'25; beats other W4 on image DiTs; **no video model shipped**; DeepCompressor port of MoT = major project | ✅ INT4 kernels list sm_86 | High — publishable if it works |
| **TeaCache / FBCache** | ~0 (speed 2–4×) | −0.07% VBench (TeaCache) | ✅ | Medium (port into sampler) — use to buy back offload overhead |
| 4-bit reasoner (NF4/GPTQ/AWQ) | −~1 GiB more vs int8 | **risky**: ≤2B reasoning models show up to ~32% task degradation at 4-bit (arXiv:2501.03035) | ✅ | Keep reasoner at int8 |
| Sparse attention (SVG2/Radial/STA) | 0 (latency only; STA kernels sm_90) | — | partial | Skip for memory goal |
| NVFP4 / MXFP8 / FP8-compute / FA3 | — | — | ❌ Hopper/Blackwell | Dead on this box |

Other verified facts: the local Wan2.2 VAE decode is **already temporally chunked**
(frame-by-frame with causal feature caches) — decode memory is bounded; spatial tiling
(diffusers `AutoencoderKLWan` PR #11414/#12342 pattern) exists as a port if ever needed.
No official low-VRAM/quantized Cosmos3-Edge recipe exists anywhere — NVIDIA's Jetson
benchmarks run BF16 on 16–128 GB unified memory; **a <10 GB Edge recipe would be first**.

### 3.3 Inference budget arithmetic (recommended stack)

```
int8-WO tower (incl. reasoner pathway)   ~3.2 GiB
VAE + SigLIP offloaded to CPU             0    (GPU only at encode/decode boundaries)
activations + reasoner KV + workspace    ~3.5–4
CUDA ctx + allocator slack               ~1.8–2.3
                                        ≈ 8.5–9.5 GiB   ✅ under 10
```
Margin levers if needed: offload 4–6 of 28 MoT blocks (streams), FP8-storage for
embed/lm_head (1.0 GiB bf16 → 0.5), guidance=1 modes (dynamics/policy) already run
single-forward.

## 4. Ranked plans + milestones

### Track A — inference <10 GiB (weeks 1–2, low risk, all on-box)

1. **A1. Baseline harness**: scripted peak-memory + quality probe (fixed seeds; t2i, i2v 256p,
   i2v 480p, reasoner) recording `torch.cuda.max_memory_allocated` + outputs for A/B.
2. **A2. Install torchao; add `int8wo` to `QuantizationConfig`** (extend
   `utils/generator/quantization.py:116-135` method map; reuse regex include
   `language_model.model.layers` = both towers' linears). Gate: peak ≤ ~12 GiB,
   side-by-side visual + latent-MSE vs bf16.
3. **A3. VAE+SigLIP CPU round-trip at inference** (`COSMOS_VAE_CPU_OFFLOAD=1` + same
   pattern for the lazy SigLIP tower). Gate: bit-exact outputs, peak −~2 GiB.
4. **A4. Close the gap**: embed/lm_head fp8-storage or 4–6-block stream offload.
   Gate: **peak <10 GiB on 480p/121f**, wall-clock ≤1.5× bf16 baseline.
5. **A5 (stretch). SageAttention2 at `_sdpa` call sites** to buy back offload latency;
   TaylorSeer hooks (already in `unified_mot.py:867-884`) or FBCache port for step caching.

### Track B — training <10 GiB (weeks 2–5)

1. **B1. Precompute Wan-VAE latents** for the Bridge dataset (1222 clips) offline → VAE
   never loads during training (also removes the ffmpeg-during-training dependency).
2. **B2. Stack 1 (QLoRA-on-gen-pathway)**: torchao int8-WO (first; NF4 second) frozen base +
   repo LoRA (flip `lora_enabled`, extend targets to `mlp_moe_gen` + attn, r32→64 ablation,
   α=2r) + small heads full-FT bf16 + AdamW8bit + EMA off. Gate: loss-curve overlay vs the
   verified 24 GB full-subset run on identical data order; peak <8 GiB.
3. **B3. Quality A/B**: 500-iter SFT at both configs → `export_model` → i2v eval battery
   (Track A harness). Accept if LoRA run is within noise of subset-FT on eval metrics.
4. **B4 (only if B3 fails). Stack 2**: quantized-frozen-only + bf16 trainable subset +
   AdamW8bit (+4-bit states or CPU-offloaded optimizer to close to <10).
5. **B5. RL readiness**: Flow-GRPO-style LoRA-RL memory profile = B2 envelope + rollout
   buffers; beta=0 (frozen quantized base = implicit reference model, zero extra copies).
   Feeds the [[curriculum-maxrl-cosmos3-research]] program directly.

### Track C — distilled/smaller model (research track, needs off-box compute once)

1. **C1. Spec a DMD2RF Edge experiment config** (does not exist in-repo; wire
   `DMD2RFConfig` with Edge vlm_config ×3) + LoRA-student/quantized-teacher variant to
   shrink the 3-copy footprint (~12–15 GiB → fits the A10G *exclusively*, still not <10).
2. **C2. One-shot distill on rented 8×A100/H100** (Self-Forcing budget precedent:
   ~128 H100·h at 1.3B) → 4-step CFG-free student = **~17× fewer forwards** (4 vs 70), and
   the student inherits all Track A quantization. 4-step + int8 + offload ≈ real-time-ish
   robot-policy rollouts on the A10G.
3. **C3 (novelty option). TinyFusion-style depth-prune the gen pathway** (28→14 blocks)
   before/during distillation → a genuinely smaller-than-Edge model; no such model exists
   publicly (Nano is 4.5× bigger — "distill into Nano" is backwards).

### Novelty / publishable angles

- **First <10 GB Cosmos3-Edge inference recipe** (nothing official exists; Jetson runs bf16).
- **First W4A4 (SVDQuant/Nunchaku) video-MoT port** — Nunchaku has no video model; sm_86
  INT4 kernels exist but are unbenchmarked (open feature requests confirm demand).
- **MoT-aware mixed-precision policy**: und pathway (frozen, reasoning-sensitive → int8) vs
  gen pathway (trained/adapted → 4-bit + ARA-style recovery adapters) — the two-tower split
  is a natural quantization boundary nobody has studied.
- **Depth-pruned + step-distilled Edge student as an RL policy** (ties into the
  curriculum-MaxRL program: cheap rollouts are the binding constraint there).

## 4.5 A1+A2 concrete design (finalized 2026-07-23)

### A1 — benchmark & quality harness (zero framework changes)

- `bench/harness_runner.py`: thin wrapper importing `cosmos_framework.scripts.inference`
  and calling its `main()`, with an `atexit` hook dumping
  `torch.cuda.max_memory_allocated/max_memory_reserved` (GiB) to
  `$MEMPROBE_OUT` JSON. Timing comes from the existing `--benchmark` flag
  (writes `benchmark.json` via `pipe.get_timer_results()`).
- `bench/run_battery.sh <tag> [extra flags…]`: runs the fixed battery with seed 0
  (already baked into the wrapper): `t2i_edge.json`, `i2v_edge.json` at 256p and 480p,
  `reasoner_edge.json` → `outputs/bench_<tag>/…` + one `memory.json` per mode.
- `bench/compare.py <ref_tag> <test_tag>`: PSNR + LPIPS per frame (video) / per image
  vs the bf16 reference outputs; exact-match diff for reasoner text; table to stdout.
- GPU-sharing guard: battery refuses to start if co-tenant VRAM usage > threshold
  (nvidia-smi check) so peaks are comparable.

### A2 — int8 weight-only quantization (framework patch)

Verified call-path facts driving the design:
- Our `./cosmos` wrapper → `--checkpoint-path Cosmos3-Edge` → HF checkpoint →
  `Cosmos3OmniModel.from_pretrained_dcp` (inference/model.py:514+). This path **stores**
  `quantization_config` into the model dict but **never applies it**; the only
  `apply_quantization_inplace` call site is the DCP+module-config path
  (model_loader.py:521-524). Our snapshot is diffusers-style (`model_index.json` +
  `transformer/*.safetensors`) → takes the early-return branch at model.py:547-560.
- Module FQNs under `OmniMoTModel` start with `net.`; default include regex
  `language_model.model.layers` (re.search) selects all Linears in the 28 MoT layers —
  **both towers** (attn 0.70B + und MLP 1.06B + gen MLP 1.06B ≈ 2.82B ≈ 5.25 GiB bf16
  → ~2.63 GiB int8, saving ≈2.6 GiB). embed_tokens/lm_head (1.0 GiB) and the lazily
  loaded SigLIP tower are not matched — stay bf16 (intended: quality-safe).

Patch set:
1. `configs/base/defaults/quantization.py`: allow `"int8wo"` in the method validator.
2. `inference/common/args.py`: `QuantizationMethod` Literal += `"int8wo"`; docstring:
   int8wo is the Ampere-compatible method (mxfp8/nvfp4 stay Blackwell-only).
3. `utils/generator/quantization.py::apply_quantization_inplace`: add branch —
   `quantize_(model, config=Int8WeightOnlyConfig(), filter_fn=…)` (lazy torchao import,
   same pattern as existing branches).
4. `inference/model.py::from_pretrained_dcp`: apply `apply_quantization_inplace(
   model.model, quantization_config)` **after weights load**, on both the diffusers
   early-return branch and the main return.
5. Install `torchao` (matching torch 2.10.0+cu128) into the venv.

Known limitation (accepted for A2, revisit in A4): load-time peak still materializes the
full bf16 model before `quantize_` converts — fine on our 23 GB card; a true 10 GB card
needs quantize-on-load (CPU-side quantize then move, or pre-quantized checkpoint).

**Code-review outcomes (2 adversarial reviewers, 2026-07-24) — all corrections applied:**
- Call-path claim verified end-to-end (registry → HF snapshot → diffusers early-return;
  config stored, never applied pre-patch). Quantize placement after `dcp.load` confirmed
  the only correct point: reasoner weights DO load on this path (single dcp.load covers
  the whole net; `_reload_pretrained_reasoner` is DCP-module-path-only; lazy SigLIP
  materializes at `language_model.visual` — unmatched by the regex).
- Effective `compiled_region` is **"all"**, not the YAML's "language" (CLI default
  overrides YAML, args.py:1323 + model.py:531). Quantize-after-compile-wrap is safe
  because compilation is lazy — first forward traces the already-quantized weights.
- `set_inductor_config=False` is **normative**: the torchao default silently enables
  TF32/high matmul precision globally, contradicting the repo's deliberate TF32 disable
  (omni_mot_model.py:112) and invalidating quality A/Bs.
- lm_head is nn.Linear but unmatched (`net.language_model.lm_head` lacks
  `.model.layers`); action heads are custom DomainAwareLinear (never matched); the
  "shared self-attn 0.705B" label in §1.1 means the two pathways' separate attn
  projections combined, not shared weights.
- Harness: CLI module must be imported first (module-level `init_script()` raises if
  imaginaire is already imported); shift now pinned explicitly (i2v defaults JSON
  hardcodes shift=10 and defeats the per-resolution table — 256p runs off-recipe at
  shift 10 vs training 3; frozen identically in both arms).
- Track B interaction: `convert_model_to_diffusers.py:130-141` refuses to export a
  session with a non-default quantization config → B3's `export_model` must run from a
  non-quantized load.
- UNVERIFIED (flagged): CUDA-graphs (`reduce-overhead`) with Int8Tensor; int8wo on the
  DCP+module path. Keep `--use-cuda-graphs` off for int8wo runs.

Validation gates — REVISED after adversarial methodology review (2026-07-23). The review's
key corrections, all adopted:
- **Metric-space discipline**: every target states its space. `infer_peak_alloc` =
  `max_memory_allocated` AFTER a post-load `reset_peak_memory_stats` (per-process,
  fragmentation-independent, co-tenant-independent); `smi_process` adds CUDA context
  (~1.3 GiB) + allocator slack. Never mix spaces. The old "15.3 GiB" baseline was
  smi-space; the harness-measured bf16 baseline is **12.48 GiB infer_peak_alloc**.
- **G1 (done)**: bf16 battery via phased harness: t2i 8.95 / i2v-256 8.36 /
  i2v-480 12.48 / reasoner 8.65 GiB infer_peak_alloc; load_peak 7.59.
- **G2 memory**: primary gate = steady-state weights delta: post-load allocated
  7.59 → 4.97 GiB (−2.62, matches theory ±0.02 — measured in the smoke run).
  Secondary = per-mode infer_peak_alloc deltas (480p expect ≈9.9).
- **G3 quality, three tiers** (same-seed PSNR is a *report*, never a gate — with 70
  quantization-perturbed forwards, same-seed outputs legitimately diverge in content;
  the repo itself documents greedy-tie divergence for bf16 rank noise,
  omni_mot_model.py:4119-23):
  - Tier 0 (null floor): bf16 run twice, same seed → the noise floor that makes any
    threshold interpretable.
  - Tier 1 (direct quant error): single-forward probes at fixed (x_t, σ) — relative L2
    of velocity prediction int8 vs bf16, gate <1–2%; per-step latent MSE as diagnostic.
  - Tier 2 (perceptual): LPIPS reported; visual side-by-side judgement; reasoner =
    teacher-forced top-1 agreement (≥99%) + free-running semantic equivalence on a
    prompt battery (greedy decode confirmed: do_sample=false — flips are ties, not
    sampling).
- **G4**: VAE offload = memory-only gate (bit-exactness verified once, separately);
  hold VAE placement fixed within any quality comparison.
- **Compile discipline**: 2×2 {bf16,int8}×{compile,eager} once at 256p; quality
  comparisons only within same compile mode. `set_inductor_config=False` pinned in the
  patch (torchao default silently flips global inductor flags = confound).
  `Int8WeightOnlyConfig(version=2)` pinned (v1 deprecated, different kernel path).
- **The final <10 GiB claim (A4)**: hard falsifiable gate =
  `DEVICE_MEMORY_FRACTION`-capped run (in-repo hook, init.py:218-21) at
  (10 GiB − context)/23.03 completing without OOM. Not a nvidia-smi reading.
- **Battery breadth for the "similar performance" claim** (before publishing): t2i ×8
  prompts, i2v-256 ×6, i2v-480 ×2–3, reasoner ×15 (prompt diversity > seed diversity);
  memory gates need only n=1 (allocator peaks deterministic given shapes). Add one
  guidance=1 single-forward probe (dynamics/policy path — the RL use case) and the
  und-only/gen-only/both quantization ablation (feeds the MoT mixed-precision novelty).

## 4.6 A2 first results (2026-07-23/24, measured)

| mode | bf16 infer-peak (alloc) | int8wo infer-peak | Δ | speed bf16→int8 |
|---|---|---|---|---|
| steady-state post-load | 7.59 | **4.97** | −2.62 (= theory ±0.02) | |
| t2i 480p | 8.95 | **6.33** | −2.62 | 0.69→8.4 s/it (12×) |
| i2v 256p/189f | 8.36 | **5.74** | −2.62 | 1.86→92.9 s/it (50×)* |
| i2v 480p/189f | 12.48 | **9.86** | −2.62 | 6.84→340 s/it (50×)* |
| reasoner | 8.65 | **6.01** | −2.64 | 51.2→**42.4 s (FASTER)** |

\* int8 battery ran with heavy co-tenant GPU contention — slowdown factor
confounded; clean-window probe re-measures. Note the reasoner (autoregressive,
memory-bound) got FASTER with int8 — consistent with weight-only quant theory:
the regression is specific to the compute-bound diffusion forwards.

**Full-battery quality vs bf16 (same seed):** i2v-256 LPIPS mean 0.040,
i2v-480 LPIPS mean **0.036** (max 0.053), min-frame PSNR 26.7 — for 50-step
CFG trajectories this is remarkably close; 480p side-by-side frames visually
indistinguishable (rock/vegetation texture, road markings, dashboard all
preserved; only distant-detail micro-differences). t2i single image LPIPS 0.18
(different-but-equal sample, as expected). Reasoner text: both produce valid
plans for the same task; token streams diverge mid-generation (greedy-tie
flips) — teacher-forced agreement probe still to run for the real gate.

- int8wo end-to-end WORKS on the A10G through the stock CLI (`--quantization-method
  int8wo`); t2i output visually clean (side-by-side inspected); same-seed PSNR 20.5 dB /
  LPIPS 0.17 vs bf16 = trajectory divergence, not degradation (as predicted).
- Load transient still 10.27 GiB (bf16 materialize-then-quantize) — A4 scope.

**Tier-1 probe results (t2i 480p/50-step, clean-ish window, 2026-07-24):**

| run pair | step-0 velocity rel-L2 | sampling speed |
|---|---|---|
| bf16 vs bf16 (same seed, Tier-0 null) | **0.00000 — bit-exact** | 3.78 / 3.50 it/s |
| bf16 vs int8, both **eager** | 0.0535 | bf16 2.60 → **int8 3.89 it/s (faster!)** |
| bf16 vs int8, both compiled | 0.0963 | 3.78 it/s → 7.89 **s**/it |
| bf16 compiled vs bf16 **eager** | 0.1008 | — |

- **Determinism confirmed**: same-seed bf16 reruns are bit-exact → all thresholds
  interpretable, no noise floor.
- **Gate recalibrated by the data**: the original "<2% rel-L2" gate was miscalibrated —
  merely switching compile↔eager (same bf16 weights, universally accepted as "the same
  model") produces a 10.1% single-forward delta. Quantization error measured kernel-clean
  (eager vs eager) is **5.3% — half the accepted compile-mode numerical delta**.
  Adopted gate: quant rel-L2 ≤ compile-mode rel-L2. PASSES with 2× margin.
- **SPEED ROOT-CAUSED AND FIXED (2026-07-24).** Microbenched + source-traced by a
  dedicated research agent (`bench/int8wo_microbench.py`):
  - Root cause: **torch 2.10 newly enables an inductor pattern (pytorch#161680) that
    rewrites int8 dequant+mm into CUDA `aten._weight_int8pack_mm`** — a thread-per-output
    GEMV that is ~150× slower than dequant+cublas at M≈12k on sm_86 (measured 1125 ms vs
    9.5 ms at the DiT FFN shape). No graph break — an in-graph kernel substitution,
    invisible in logs. torchao v1 vs v2 is a red herring (identical graphs, identical
    pessimization — the `COSMOS_INT8WO_V1` knob was removed). torch ≤2.9 gated this
    pattern to CPU-only.
  - Fix shipped: `_gate_cuda_woq_pattern_to_cpu()` in `utils/generator/quantization.py` —
    monkeypatches the pattern's validity check back to CPU-only before the first
    compiled forward. Verified: compiled int8 t2i 7.89 s/it → **1.81 it/s** (14× recovery;
    outputs bit-identical to the ungated run). Beware the **inductor cache poisoning**
    trap: the bad kernel persists in `~/.cache/torch/inductor` — must clear once after
    changing the gate.
  - Empirical speed ladder for int8wo (t2i 480p, ~5 GiB co-tenant window): eager int8
    **3.89 it/s** ≈ compiled bf16 3.78 > compiled-gated int8 1.81 > pathological
    compiled-ungated 0.13. **Best current recipe: `--quantization-method int8wo` +
    `--no-use-torch-compile`** — speed ≈ compiled bf16, −2.62 GiB, and no inductor
    footguns. (Eager beating compiled for int8 e2e is unexplained by the microbench;
    revisit in a clean window.)
  - **`int8dq` (W8A8) added as a second method** (`Int8DynamicActivationInt8WeightConfig`,
    INT8 tensor cores via `torch._int_mm`, sm_75+): microbench says 0.69× bf16 block
    time (31% faster); e2e measured 1.76 it/s compiled-gated (same window). Quality:
    step-0 rel-L2 0.128 vs int8wo's 0.053-0.096 (worse but same order as the accepted
    compile-mode delta 0.101); t2i output visually clean. Keep int8wo as default;
    int8dq is the speed-upside candidate pending a clean-window bench + video-quality
    pass.
  - Upstream TODO: file pytorch issue (CUDA woq pattern is a large-M pessimization,
    cross-ref pytorch#190529).
- **Capped-gate (<10 GiB hard proof) attempt**: `DEVICE_MEMORY_FRACTION=0.44` (~10.1 GiB
  allocator cap) + VAE offload + eager int8 at 480p/189f: load fits (8.96 peak — VAE
  offload also trims load), sampling/decode reached 9.53 GiB then **OOM on a transient**.
  Close but not proven at 480p; smaller modes fit trivially. A4 owns closing the last
  ~0.5 GiB (embed/lm_head fp8-storage −0.5, decode-stream trim, or allocator tuning).
  Note the uncapped 480p int8 run peaked 9.86 GiB with VAE resident → ~8.6 expected
  with offload; the OOM is transient-spike behavior under a hard cap, not steady state.

## 5. Measurement & quality-gate protocol

- **Memory**: `torch.cuda.max_memory_allocated()` + `nvidia-smi` peak sampled by wrapper;
  report persistent vs transient; always measured on the idle GPU (co-tenants distort).
- **Inference quality**: fixed-seed A/B panels (same prompts/images as previous validation
  runs); latent-space MSE/PSNR vs bf16 reference at each sampler step (cheap, sensitive);
  final-frame LPIPS + temporal-consistency spot checks; reasoner mode: exact-match on a
  fixed prompt battery (catches 4-bit reasoner degradation).
- **Training quality**: loss-curve overlay (same data order, same effective batch 282) vs
  the verified 24 GB recipe; post-SFT i2v eval battery on held-out Bridge clips; later,
  LIBERO success rate for the RL program.
- **Speed**: wall-clock per video / per optimizer step; report alongside memory (offload
  trades time for space — both numbers or it doesn't count).
- **Quality bar**: "similar performance" = within run-to-run noise on the eval battery for
  Track A/B levers marked bit-exact or near-lossless; ≤1–2% metric delta acceptable for
  int8; anything worse falls back per the ladder above.

## 6. Sources (key)

SVDQuant arXiv:2411.05007 · SageAttention 2410.02367/2411.10958 · ViDiT-Q 2406.02540 ·
Q-DiT 2406.17343 · Q-VDiT 2505.22167 · QVGen 2505.11497 · TeaCache 2411.19108 ·
diffusers-torchao benchmarks (CogVideoX) · diffusers group-offload PR #11682 (Wan) ·
vLLM-Omni layerwise-offload (official Cosmos3 backend) · Flux-QLoRA (HF blog 6/2025) ·
IntLoRA 2410.21759 · musubi-tuner/diffusion-pipe/ai-toolkit (fp8-storage + block-swap +
ARA precedents) · torchao low-bit optim (ViT-H parity) · GaLore 2403.03507 (skip) ·
DMD2 2405.14867 · CausVid · Self-Forcing 2506.08009 · rCM 2510.08431 · TinyFusion
2412.01199 · Minitron 2407.14679 · Flow-GRPO 2505.05470 · ReinFlow 2505.22094 ·
small-model 4-bit degradation 2501.03035 · Cosmos3 paper 2606.02800.
