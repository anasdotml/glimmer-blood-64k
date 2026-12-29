# Glimmer 1.5 on Blood · 64K Speculative Coding & DNeo Ablation Study

> **739–864 tok/s** coding decode on a **single RTX 5090 (20.64 GiB peak VRAM)** with **Muse Glimmer 1.5 30B (Ora 3.1bpw)**, a custom-trained **DFlash2** drafter, **83 ms** cached 64K prefix-reuse TTFT, and **40/40** container-verified held-out edits + tool calls — plus a 4-GPU ablation of 8 architectural variants adapting the [DNeo paper (`arXiv:2611.21925`)](https://arxiv.org/html/2611.21925v1).

---

## Headline Results (1× RTX 5090 · 20.64 GiB Peak VRAM)

All trials ran on a fresh single-agent Blood server over HTTP using **Muse Glimmer 1.5 30B Ora 3.1bpw**, greedy verification (`temp=0`), `73,728` context capacity, and up to `15` speculative proposals per round.

### 1. Locked Evaluation on 40 Held-Out Coding Edits

Each task requires a real source-file search tool call and generating a complete replacement Python module verified inside an isolated, read-only, network-disabled container. The 20 short and 20 long (64K shared public repo prefix) edits are strictly held out from training.

| Variant | Context | Edits Passed | Tool Searches | Code Decode | Mean Agent Time |
|---|---|---:|---:|---:|---:|
| **Blood + Trained DFlash2 (Control)** | Short | **20/20** | **20/20** | **863.7 tok/s** | 0.54 s |
| **Blood + Trained DFlash2 (Control)** | 64K | **20/20** | **20/20** | **748.3 tok/s** | 1.49 s |
| Best DNeo Challenger (Residual MoFA) | Short | 20/20 | 20/20 | **876.4 tok/s** | 0.55 s |
| Best DNeo Challenger (Residual MoFA) | 64K | 20/20 | 20/20 | 736.6 tok/s | 1.50 s |

- **Pooled held-out edit decode:** **797.1 tok/s** (Control) vs. **795.3 tok/s** (Residual MoFA)
- **Cached 64K prefix-reuse TTFT:** **83 ms** median first-token latency on follow-up turns

---

### 2. Full 4-GPU DNeo Ablation Study (16 Evaluated Configurations)

We adapted [DNeo (`arXiv:2611.21925`)](https://arxiv.org/html/2611.21925v1) onto our Glimmer 1.5 DFlash2 assistant across 4 GPUs (3× RTX 4090 + 1× RTX 5090), testing **Residual MoFA**, **Direct MoFA**, **Rejection Memory**, **Prefix-Only Attention**, and a **Fused Causal Head** with custom CUDA kernels (`src/engine/neo.cu`).

| Variant | Short tok/s | 64K tok/s | Pooled tok/s | ms/round | Tokens/round | Checks | Tool Flows | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Blood DFlash2 control** | **739.3** | **667.7** | **704.5** | 12.645 | **8.908** | 40/40 | 2/2 | 20.64 |
| Residual MoFA | 727.8 | 636.4 | 684.1 | 12.698 | 8.686 | 40/40 | 2/2 | 20.71 |
| Rejection memory alone | 721.6 | 618.4 | 670.8 | 12.730 | 8.539 | 40/40 | 2/2 | 20.64 |
| Fused causal head, tree | 594.9 | 641.0 | 613.7 | 12.557 | 7.706 | 40/40 | 2/2 | 20.64 |
| Rejection memory alone, first pass | 721.8 | — | — | 12.079 | 8.718 | 20/20 | 1/1 | 20.34 |
| Residual MoFA + orig. attn + rejection memory + fused tree | 713.9 | — | — | 12.110 | 8.645 | 20/20 | 1/1 | 20.39 |
| Trained rejection memory + fused tree | 702.6 | — | — | 12.093 | 8.496 | 20/20 | 1/1 | 20.34 |
| Full causal head alone | 629.9 | — | — | 12.622 | 7.951 | 20/20 | 1/1 | 20.30 |
| Prefix-only attention, step 12,000 | 568.4 | — | — | 12.033 | 6.840 | 20/20 | 1/1 | 20.34 |
| Prefix-only attention, step 5,000 | 543.7 | — | — | 11.998 | 6.524 | 20/20 | 1/1 | 20.34 |
| Prefix-only + rejection memory | 467.7 | — | — | 12.029 | 5.626 | 20/20 | 1/1 | 20.34 |
| Direct MoFA, original attention | 456.8 | — | — | 12.308 | 5.623 | 20/20 | 1/1 | 20.47 |
| Direct MoFA tree, rejection memory disabled | 436.5 | — | — | 12.081 | 5.274 | 20/20 | 1/1 | 20.47 |
| Direct MoFA, rejection memory, tree | 399.1 | — | — | 12.105 | 4.832 | 20/20 | 1/1 | 20.47 |
| Residual MoFA + prefix-only + rejection memory + fused tree | 380.0 | — | — | 12.072 | 4.587 | 20/20 | 1/1 | 20.39 |
| Direct MoFA + rejection memory + full causal head | 372.4 | — | — | 12.624 | 4.701 | 20/20 | 1/1 | 20.47 |

---

## Key Engineering Findings

1. **The Physics Wall to 1,000 tok/s on 1× RTX 5090:**
   - The winning Blood + DFlash2 control delivers **8.908 accepted tokens every 12.645 ms** (`704.5 tok/s` pooled; `748–864 tok/s` on edits).
   - Crossing **1,000 tok/s** requires either **+42% higher acceptance** (`12.65` tokens/round) or **−30% lower cycle latency** (`8.91 ms`/round).
2. **Draft-Block Self-Attention Matters:**
   - Removing draft self-K/V (prefix-only attention) shaved only ~0.6 ms/round while dropping accepted length from `8.91` to `5.6–6.8` tokens/round — a net regression (`372–568 tok/s`).
3. **Why We Froze the Clean DFlash2 Build:**
   - Even the fastest DNeo challenger (Residual MoFA) was **−2.9% pooled** vs. control and slightly slower at 64K edits (`736.6` vs. `748.3 tok/s`). Keeping the simpler, cleaner DFlash2 build won on both speed and maintainability.
4. **Hopper (H100 SXM) Projection:**
   - Scaling memory-bandwidth-bound cycle components (`1.792 TB/s` RTX 5090 → `3.35 TB/s` H100 SXM) projects **880–990 tok/s** (short) and **810–910 tok/s** (64K) on a dedicated H100 SXM (pending live Hopper measurement).

---

## Repository Layout

```text
├── README.md                  # Full results, ablation table, and engineering takeaways
├── LICENSE                    # MIT License
└── src/
    ├── engine/
    │   ├── neo.cu             # Custom CUDA kernels (prefix mask, full causal head, rejection memory)
    │   ├── native.cpp         # Blood inference engine C++/CUDA integration
    │   └── native_draft.hpp   # Speculative draft graph & shortlist token selection
    ├── draft.py               # Base DNeo/DFlash2 PyTorch draft architectures
    ├── drafthybrid.py         # Residual MoFA + hybrid attention draft
    ├── draftlocal.py          # Local rejection-memory & tree-selection draft
    ├── draftpure.py           # Direct MoFA draft (skipping dense encoder)
    ├── train.py               # Remote multi-record drafter training loop
    ├── trainlocal.py          # Local replay-trace drafter training loop
    ├── fitpure.py / fithybrid.py  # Layer feature-gate fitting & activation projection
    ├── data.py / trace.py     # Target accept/reject trace capture & preparation
    ├── pack.py                # GGUF checkpoint exporter
    ├── evaluate.py / held.py  # Qualification & 40-edit container-verified eval harnesses
    └── metrics.py / report.py # Throughput, round latency, and report aggregation
```

## Scope & Limitations

- Model weights (`Muse Glimmer 1.5 30B Ora 3.1bpw` and trained `DFlash2` GGUFs) are **not** included in this repository.
- These DNeo experiments adapt an existing DFlash2 assistant rather than training a full DNeo drafter from scratch.
- Held-out evaluation measures 40 synthetic Python maintenance edits with container-executed tests and real file-search tool calls.

---

**Author:** Anas A · [@anasdotml](https://x.com/anasdotml) · [linkedin.com/in/anasdotml](https://www.linkedin.com/in/anasdotml/)
