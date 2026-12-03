# BRIEF — Strata fork (strata-inkling2) optimization

## What this is
A fork of the Strata GGUF inference engine, patched to run **Inkling-2-Mini**
(a large MoE model) on a consumer PC far below the model's comfortable size.
The goal is decode/prefill speed on the target machine below, without breaking
generation quality. This repo is the source-only tree (models and build
artifacts are excluded). Measurement reports are in `docs/`.

## Target hardware (hard constraints)
- GPU: **NVIDIA GTX 1650, 4 GB VRAM, compute capability sm_75 (Turing)**
- CPU: AMD Ryzen 5 5500 (6C/12T, **AVX2 only — no AVX-512**)
- RAM: 24 GB
- OS: Windows 11; build with the existing CMake setup (CUDA)

## Model
- Inkling-2-Mini-Abliterated-Balanced-UD-IQ3_XXS.gguf (11.66 GB, MoE, 3072 experts)
- Not in this repo. The engine places a subset of experts in VRAM and the rest
  in system RAM; expert placement count is the dominant speed factor.

## History that matters
- The fork originally crashed on this GPU: it had been built for sm_120.
  Rebuilt for sm_75; generation works.
- Baselines (llama-bench style, same model):
  - Default config (tight_hybrid, 0/3072 experts placed): pp 0.89 / tg 1.05 tok/s
  - Reference config (394/3072 placed): pp 7.51 / tg 7.99 tok/s

## Confirmed gains (paired A/B measurements, see docs/speedup-report.md)
1. Kernel fix (`iq256_gu_rows_s` tail-scaled path) + H2 early-out
   (`placed_slots==0`): zero-placement tg 1.05 -> 2.44 tok/s, pp 0.89 -> 5.46.
2. **H6 `STRATA_SM75_PERF=1`**: at identical placement (222/3072),
   tg 1.71 -> 5.06 tok/s (3.0x), CPU time cut to ~1/3. The Turing expert-kernel
   layout was off by default.
3. Best single readings: tg 5.87 tok/s at 223 experts placed (`--expert-vram 0.85`),
   pp 10.34 in a pair run.
4. Rejected by measurement: more worker threads (worse), chunk 2048 (decode tanked).

**Recommended current config: `STRATA_SM75_PERF=1` + `--expert-vram 0.85`.**

## Backlog (in expected-value order)
1. **H5** — T=1 attention split tuning for sm_75.
2. **H3** — MoE route: fuse/double-buffer the PCIe round-trip.
3. **H2-deep** — async `d_hits` readback.
4. Route handoff / pinned-blob placement / placement-policy improvements
   (see the Codex #4–#6 notes in docs/speedup-report.md).

## Rules for contributors (human or agent)
- Every optimization claim needs a **paired A/B measurement** on the target
  hardware (same model, same placement, same prompt set) before it counts.
  Unmeasured ideas are welcome as proposals, labeled as such.
- Do not break the sm_75 build. No AVX-512 assumptions. No CUDA features
  newer than Turing.
- Keep changes reviewable: small, focused diffs with the measured effect
  (or the measurement plan) in the commit message / PR description.
- Generation quality must not regress: a short fixed prompt set is replayed
  after changes (coherent Japanese output, finish=stop, no repetition loops).

## Context numbers (other people's results, for orientation only)
- A different fork + GSQ-RCO IQ3_XS build of Inkling-2-Mini has been reported
  at 17.9–18.6 tok/s at 128K context on similar-class hardware. That is the
  aspirational range, not a measured result for this tree.
- Stock llama.cpp on this machine with the same GGUF: prefill ~39.5 tok/s,
  decode ~3.43 tok/s on a real 14.7K-token agent payload.
