# Prompt for Claude Fable — Build the Surya-Based Probabilistic Solar Eruption Forecasting Pipeline

## Context

You are implementing the modeling pipeline for an IAC 2026 research paper: **"Probabilistic Solar Eruption Forecasting for Radiation Risk Mitigation in Deep Space Missions."** The dataset construction stage is already complete (see Dataset Specification below). Your task is to build the four downstream modeling components — forecasting backbone, physics-informed constraints, probabilistic uncertainty module, and evaluation/benchmarking suite — as a working, well-documented codebase.

The scientific goal: ingest 24–48 hour multi-channel solar sequences (AIA + HMI) and produce **calibrated, uncertainty-quantified forecasts** of active-region evolution, flare probability, and CME likelihood over 6–48 hour horizons, benchmarked against operational NOAA forecasts.

---

## 1. Dataset Specification (already built — treat as fixed input contract)

The dataset pipeline produces sharded `.npz` files per split (`train/`, `val/`, `test/`) with the following **frozen interface**:

```
X        : (N, 8, 7, 256, 256) float32   — 8 timesteps (96 min history, 12-min cadence) × 7 channels × 256×256, normalized
scalars  : (N, 8, 3)            float32  — [pil_length_px, shear_angle_deg/90, flux_rate_z] per timestep
labels   : (N, 12)              int8     — [flare_M, flare_X, cme] × [6h, 12h, 24h, 48h] horizons
t_end    : (N,)                 datetime64 — window end timestamp
```

**Channel order (7 channels, fixed contract — do not reorder):**
```python
AIA_CHANNELS = ["131A", "171A", "193A", "1600A"]
HMI_CHANNELS = ["Bx", "By", "Bz"]
CHANNEL_ORDER = AIA_CHANNELS + HMI_CHANNELS   # index 0-3 = AIA, index 4-6 = HMI (Bx, By, Bz)
```

Note: derived feature channels (Jz, PIL mask, grad171) are **no longer stored** in `X`. They must be computed on-the-fly downstream from predicted Bx/By/Bz/171A whenever needed (see Section 3).

**Chronological splits (no leakage — respect strictly):**
```
train : 2010–2014  (Solar Cycle 24 rising + maximum)
val   : 2015–2017  (Solar Cycle 24 declining)
test  : 2018–2020  (Solar Cycle 24 minimum + Cycle 25 rising)
```

**Label semantics — read carefully:**
- `flare_M_{h}h`, `flare_X_{h}h` ∈ {0, 1} — independent binary labels per horizon, not mutually exclusive with each other across horizons
- `cme_{h}h` ∈ {1, 0, -1} — **1 = fast CME (>500 km/s) present in window; 0 = no DONKI CME event; -1 = slow CME only (ambiguous)**. The `-1` class must be **excluded from both positive and negative sets** during training and evaluation — never treat it as a negative.
- Class rates (expect roughly): M-flare ~1–3% of 24h windows, X-flare ~0.1–0.3%, fast CME ~0.5–1.5%. Severe imbalance — accuracy is not an acceptable metric anywhere in this pipeline.
- ~40% of M-class flares are "confined" (no associated CME) — do not assume flare and CME co-occurrence when designing any joint likelihood head.

**Known upstream caveat to respect, not silently "fix":** the HMI 180° disambiguation jump scan (`RUN_DISAMBIG_SCAN`) may be OFF in the source data depending on which shard version you're given. If you observe abrupt frame-to-frame sign flips in Bx/By disk-integrated magnitude, flag it in your logs rather than silently smoothing it away — it affects Jz/PIL computed downstream in Section 3.

---

## 2. Backbone: Surya-1.0 Foundation Model (fine-tuned, not trained from scratch)

Use **NASA/IBM's Surya-1.0** (`nasa-ibm-ai4science/Surya-1.0` on HuggingFace) as the forecasting backbone instead of training a video-transformer/diffusion model from scratch.

**What Surya is (confirmed facts — do not assume beyond this):**
- 366M-parameter spatiotemporal transformer, pretrained on 9 years of SDO AIA+HMI data (13 channels: 8 AIA + 5 HMI) at native 4096×4096 resolution, 12-minute cadence
- Architecture: 2 spectral gating layers (frequency-domain filtering, learnable complex weights) → 8 long-short attention layers (local + global attention)
- Pretraining objective: 1-hour-ahead forecasting + autoregressive rollout tuned up to 12 hours
- First layer is a `PatchEmbed3D`-style module — a Conv2D/Conv3D whose weight tensor shape is `(embed_dim, in_channels, patch_h, patch_w)`. **This is the only layer whose parameter count depends on channel count.** All spectral-gating and attention blocks operate purely on embedding dimension.
- Officially supports parameter-efficient LoRA fine-tuning for downstream tasks (flare forecasting, solar wind speed, active region segmentation, EUV spectral forecasting all demonstrated in their downstream examples).

### 2.1 Patch-embedding surgery for the 7-channel input (do this first, before any other fine-tuning)

Since our 7 channels (4 AIA + 3 HMI) are a **direct subset** of Surya's own 13-channel pretraining set, this is clean channel-subsetting, not channel-extension:

1. Load the pretrained Surya checkpoint and locate the patch embedding layer (introspect with `model.named_modules()`, search for `patch_embed`/`proj`).
2. **Before hardcoding any channel index mapping, verify Surya's exact channel ordering** from its own `config.yaml` / `scalers.yaml` in the HuggingFace repo (or the model's own channel-name registry if exposed in code) — do not guess.
3. Construct a new `Conv2d`/`Conv3d` layer with `in_channels=7`, keeping `out_channels`, `kernel_size`, `stride`, and `bias` identical to the original.
4. Warm-start every one of the 7 new input slices from the corresponding pretrained slice at Surya's verified channel index for `131A, 171A, 193A, 1600A, Bx, By, Bz`. No random initialization should be needed anywhere in the stem, since all 7 channels have a direct pretrained counterpart.
5. Replace the model's patch embedding module with this new layer.
6. Freeze all pretrained parameters (`requires_grad = False` on every module) **except** the new patch embedding layer initially. Confirm parameter count of trainable params is a few hundred thousand, not 366M, before proceeding.
7. Resolve the resolution mismatch: our windows are 256×256, Surya is natively 4096×4096. Determine from `config.yaml` whether:
   - image size and positional embeddings are hardcoded (requiring position-embedding interpolation, similar to ViT resizing techniques), or
   - a smaller `img_size`/patch-grid configuration is exposed and can simply be set to 256.
   Document whichever path is taken and why.
8. Resolve the horizon mismatch: Surya's rollout is tuned natively only to 12h. For the 24h and 48h horizons, implement **autoregressive chaining** (feed the model's own t+12h prediction back in as input to reach t+24h, etc.) and explicitly propagate the resulting compounded uncertainty forward — do not present 24h/48h outputs with the same confidence framing as the natively-tuned 6h/12h outputs.

### 2.2 Second-stage fine-tuning (after stem warm-up)

Once the patch-embed stem has stabilized, optionally unfreeze small **LoRA adapters** on the attention projection layers (per Surya's own supported fine-tuning path) for the actual flare/CME forecasting task. Keep the spectral-gating layers and the bulk of attention weights frozen throughout.

### 2.3 Backbone I/O contract for downstream components

```
Input  : X_surya  (batch, 8, 7, H, W)     — H,W per whatever resolution decision was made in step 7 above
Output : Y_raw     (batch, K, 7, H, W)    — K forecast horizons (K=4 for 6h/12h/24h/48h), same 7-channel order
```
Downsample `Y_raw` back to 256×256 if a larger internal resolution was used, so Sections 3–5 can operate at a consistent 256×256 for physics computation, uncertainty maps, and evaluation.

---

## 3. Physics-Informed Constraint Module

Since Jz, PIL mask, and grad171 are **not stored channels** anymore, compute them **on the fly** from the model's predicted Bx/By/Bz/171A at inference and training time — never from a cached/precomputed feature — so training and inference use an identical, consistent definition.

```python
# Bx, By, Bz are at CHANNEL_ORDER indices 4, 5, 6 respectively; 171A is at index 1
jz_pred  = compute_jz(Y_raw[:, t, 4], Y_raw[:, t, 5])                       # vertical current density
pil_pred, pil_len = compute_pil_mask(Y_raw[:, t, 4], Y_raw[:, t, 5], Y_raw[:, t, 6])
grad171_pred = compute_gradient_map(Y_raw[:, t, 1])                        # coronal loop gradient proxy
```

Implement (or port from the existing dataset-construction notebook) exactly one canonical version each of:
- `compute_jz(bx, by, pixel_size_m)` — central finite-difference vertical current density
- `compute_pil_mask(bx, by, bz)` — Bz zero-crossing where |B| > 150 G, dilated
- `compute_unsigned_flux(bz, pixel_area_cm2)` — Σ|Bz|·pixel_area

**This must be a single shared module** imported by both this component and Section 4 (uncertainty/eruption-proxy module) — do not let two independent implementations of the same physical quantity drift apart.

**Constraint terms to implement as differentiable loss components:**
1. **Temporal magnetic flux continuity**: penalize `|Φ(Y_raw_t) − Φ(Y_raw_{t-1})|` when it exceeds a physically plausible flux-emergence rate (derive a reasonable bound from the training data's own flux-rate statistics, don't hardcode an arbitrary constant).
2. **Radiative-intensity consistency**: penalize implausible frame-to-frame jumps in 171Å intensity (e.g., an L2 or Huber penalty on the temporal gradient of predicted 171A beyond a data-derived threshold).

**Outputs:**
```
physics_loss           : (batch,)            — scalar loss term added to the training objective
constraint_violation_map : (batch, 256, 256)  — spatial diagnostic map for qualitative inspection
```

This loss should be added directly into the LoRA/patch-embed fine-tuning objective from Section 2.2 (not used as a purely post-hoc regularizer computed after training).

---

## 4. Probabilistic & Uncertainty Module

Since a single fine-tuned Surya forward pass is deterministic, generate the ensemble needed for epistemic uncertainty via **multiple stochastic passes over the fine-tuned adapter layers** (MC-dropout on LoRA adapters, or multiple LoRA seeds), not by resampling the frozen backbone. This keeps ensemble sampling cost bounded by adapter size, not the full 366M parameters.

**Steps:**
1. Run M stochastic forward passes (recommend M ≥ 20; document the exact value chosen and justify against compute budget) to obtain M samples of `Y_raw` per input window.
2. Compute per-pixel mean and variance across the ensemble at each horizon → decompose into:
   - **Epistemic uncertainty**: variance attributable to model/adapter stochasticity
   - **Aleatoric uncertainty**: variance attributable to inherent data noise (estimate via a learned per-pixel variance head, or residual-based heuristic — state which approach is used)
3. Calibrate both uncertainty estimates (e.g., temperature scaling or isotonic regression against validation-set residuals) so that predicted uncertainty intervals have correct empirical coverage — do not report raw uncalibrated ensemble variance as "uncertainty."
4. Derive flare probability and CME likelihood from the calibrated ensemble, reading off Bz/Jz/PIL (from Section 3's shared module) and 171A/193A as eruption proxies (filament destabilization ≈ PIL/shear changes, coronal dimming ≈ localized intensity drops in 171A/193A).

**Outputs:**
```
uncertainty_map  : (batch, 4, 256, 256)  — one spatial uncertainty map per horizon
flare_prob       : (batch, 4)            — separate M-class and X-class probability per horizon (so effectively two such tensors, or shape (batch, 4, 2))
cme_likelihood   : (batch, 4)            — must exclude/handle the -1 ambiguous-CME class per the label semantics in Section 1; state explicitly how ambiguous training examples are handled (exclude from loss vs. separate uncertainty flag)
```
Do not assume flare–CME co-occurrence anywhere in this module's logic, per the confined-flare note in Section 1.

---

## 5. Evaluation & Benchmarking Suite

**Inputs:** `flare_prob`, `cme_likelihood`, `uncertainty_map` from Section 4; ground-truth `labels (N, 12)` from the shards; NOAA operational forecast archive (fetch and align by timestamp — document data source/access method used).

**Required outputs:**
1. **Structural similarity (SSIM)** between predicted and ground-truth 7-channel maps, reported per horizon and per channel (4 horizons × 7 channels table).
2. **Event-based precision/recall/F1** per horizon per class (M, X, CME) — minimum 4×3 = 12 numeric scores. Given severe class imbalance (Section 1), also report at least one imbalance-aware metric (e.g., PR-AUC or Matthews correlation coefficient) alongside precision/recall.
3. **Reliability diagram** (predicted probability vs. observed empirical frequency, binned) — used to sanity-check the calibration claimed in Section 4.
4. **Skill score vs. NOAA** (Brier Skill Score or equivalent) per horizon per class, using NOAA's published operational probabilities for the same events as baseline.
5. **Baseline comparison against vanilla pretrained Surya** (zero-shot, no fine-tuning) in addition to NOAA — this isolates how much the physics constraints and fine-tuning specifically contribute. Flag if any temporal overlap exists between Surya's original pretraining window and our 2018–2020 test split, since this would bias the zero-shot baseline favorably and must be disclosed.

---

## 6. Final Deliverable Format (per test-set inference run)

For each input window in the test set, the end-to-end pipeline must produce:
- **4 predicted 7-channel maps** (one per horizon), visualized as Bz/171Å images with active regions highlighted via PIL-mask contour + Jz overlay (reuse the existing `verify_jz_pil()`-style visualization from the dataset notebook)
- **4 uncertainty heatmaps** (256×256, one per horizon) overlaid on the same active region
- **Flare probabilities**: M-class and X-class probability at each of 4 horizons (8 scalar numbers)
- **CME likelihood**: 1 score per horizon (4 scalar numbers), with ambiguous-class handling stated
- **Evaluation summary table** (aggregated over the full test set, not per-sample): SSIM per horizon/channel, precision/recall/F1/PR-AUC per horizon per class, reliability diagram, Brier Skill Score vs. NOAA and vs. vanilla Surya

---

## 7. Engineering & Reproducibility Requirements

- **Environment**: primary compute is Google Colab / IndiaAI H100 SXM. Surya is a PyTorch model; if other components of the existing pipeline are in TensorFlow/Keras, clearly document the framework boundary and any interop (e.g., exporting Surya outputs to numpy before handing off to a Keras-based downstream head) rather than silently mixing framework state.
- **Determinism/versioning**: pin the exact Surya checkpoint version/commit hash used, and record which scaler set (project's own `scalers.json` vs. Surya's native `scalers.yaml`) was applied at each stage — do not mix them silently.
- **Logging**: every training run must log which parameters were trainable (patch-embed only vs. patch-embed + LoRA), which loss terms were active, ensemble size M, and calibration method used, so results are reproducible and comparable across ablations.
- **No silent shape/contract changes**: `CHANNEL_ORDER`, `X` shape, and `labels` layout as defined in Section 1 are frozen. Any change must be explicitly logged and propagated to every downstream section, since Sections 3–5 index channels positionally.
- **State assumptions explicitly**: anywhere this prompt says "document," "state," "confirm," or "verify" — do not silently pick a default; write the decision and its justification into code comments or a short README section, since these choices need to be defensible in the eventual paper's methodology section.

---

## 8. What NOT to do

- Do not reintroduce Jz/PIL/grad171 as stored dataset channels — compute them downstream only, per Section 3.
- Do not treat CME label `-1` as a negative class anywhere.
- Do not report raw ensemble variance as calibrated uncertainty.
- Do not fine-tune the full 366M Surya backbone end-to-end unless explicitly instructed later — the point of this design is parameter-efficient adaptation (patch-embed surgery + LoRA), not full fine-tuning.
- Do not assume flare/CME co-occurrence in the joint likelihood module.
- Do not use plain accuracy as a headline metric anywhere given the class imbalance.
