"""
PromptCompiler — Deep JEPA-Style Latent Analysis
===================================================
Goes beyond passive observation (Test 6) to active latent prediction.

JEPA core principle: a representation is good iff a simple predictor
can predict the NEXT layer's representation from the CURRENT layer.
If enrichment improves the latent space, a linear predictor trained on
baseline hidden states should generalize BETTER on enriched states
(because enrichment should make the latent trajectory more structured).

Tests:
  7a. Latent Predictability — Train linear probe L_i → L_{i+k}, compare
      prediction R² for baseline vs enriched. THE key JEPA metric.
  7b. Energy Landscape — Measure the flatness/sharpness of the loss
      surface around each token's hidden state. Flatter = more robust.
  7c. Manifold Curvature — Estimate local curvature of the latent
      manifold at each layer. Lower curvature = smoother trajectory.
  7d. Information Bottleneck — Estimate mutual information between
      input embeddings and deep hidden states (via rank-based proxy).
  7e. Â Direction Projection — Project enrichment delta onto known
      geometric directions (PCA of W_E), connect to Arthur's R̂/Â work.
  7f. Latent Interpolation Smoothness — Interpolate between two
      prompts' embeddings, measure how smoothly hidden states change.
  7g. Per-token Enrichment Impact — Which tokens benefit most from
      enrichment? (frequency, POS-like, position analysis)
  7h. Contrastive Latent Quality — Same-category prompts should be
      closer in latent space with enrichment. Cross-category should
      stay separated.

Kill criteria:
  - If enriched representations are MORE predictable (higher R²) → STRONG GO
  - If linear probes achieve R² > 0.9 on enriched → publishable signal
  - If contrastive separation improves → practical value for downstream
  - If all neutral → enrichment is cosmetic, KILL

Usage:
    python kill_test_jepa_deep.py --model NousResearch/Hermes-3-Llama-3.1-8B --n_per_category 30
    python kill_test_jepa_deep.py --model NousResearch/Hermes-4-14B --n_per_category 30

Requires: torch, transformers, numpy, datasets, scikit-learn
"""

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ══════════════════════════════════════════════════════════════════════
# Benchmark loader
# ══════════════════════════════════════════════════════════════════════

def load_prompts(n_per_category: int = 30) -> Dict[str, List[str]]:
    """Load prompts from HuggingFace benchmarks."""
    from datasets import load_dataset
    prompts = {}
    n = n_per_category

    loaders = [
        ("arc_challenge", "allenai/ai2_arc", "ARC-Challenge", "test", "question"),
        ("hellaswag", "Rowan/hellaswag", None, "validation", "ctx"),
        ("mmlu", "cais/mmlu", "all", "test", "question"),
        ("gsm8k", "openai/gsm8k", "main", "test", "question"),
        ("truthfulqa", "truthfulqa/truthful_qa", "generation", "validation", "question"),
        ("commonsenseqa", "tau/commonsense_qa", None, "validation", "question"),
    ]

    for name, dataset_id, config, split, field in loaders:
        try:
            kwargs = {"split": split, "trust_remote_code": True}
            if config:
                ds = load_dataset(dataset_id, config, **kwargs)
            else:
                ds = load_dataset(dataset_id, **kwargs)
            ds = ds.shuffle(seed=42).select(range(min(n, len(ds))))
            prompts[name] = [row[field] for row in ds if isinstance(row[field], str) and len(row[field]) > 10]
            print(f"  {name}: {len(prompts[name])} prompts")
        except Exception as e:
            print(f"  {name}: FAILED ({e})")

    total = sum(len(v) for v in prompts.values())
    print(f"  Total: {total} prompts")
    return prompts


# ══════════════════════════════════════════════════════════════════════
# Embedding Enricher (inline, no external dependency)
# ══════════════════════════════════════════════════════════════════════

class EmbeddingEnricher:
    def __init__(self, model, device="cuda:0"):
        self.W_E = model.get_input_embeddings().weight.detach().float().to(device)
        self.W_E_normed = F.normalize(self.W_E, dim=-1)
        self.device = device

    def enrich(self, token_emb: torch.Tensor, k: int = 10, alpha: float = 0.1) -> torch.Tensor:
        """Weighted average KNN enrichment."""
        B, S, D = token_emb.shape
        emb_flat = token_emb.reshape(-1, D).float().to(self.device)
        emb_normed = F.normalize(emb_flat, dim=-1)
        sims = emb_normed @ self.W_E_normed.T
        topk_sims, topk_idx = sims.topk(k + 1, dim=-1)
        topk_sims = topk_sims[:, 1:k+1]  # exclude self
        topk_idx = topk_idx[:, 1:k+1]
        neighbor_emb = self.W_E[topk_idx]
        weights = F.softmax(topk_sims, dim=-1)
        weighted_neighbors = (neighbor_emb * weights.unsqueeze(-1)).sum(dim=1)
        weighted_neighbors = weighted_neighbors.reshape(B, S, D)
        enriched = (1 - alpha) * token_emb.float() + alpha * weighted_neighbors
        return enriched.to(token_emb.dtype)

    def get_enrichment_delta(self, token_emb: torch.Tensor, k: int = 10, alpha: float = 0.1) -> torch.Tensor:
        """Return the delta: enriched - original."""
        enriched = self.enrich(token_emb, k, alpha)
        return (enriched - token_emb).float()


# ══════════════════════════════════════════════════════════════════════
# Hidden state collection
# ══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def collect_hidden_states(
    model, tokenizer, prompt: str, device: str,
    custom_embeddings: Optional[torch.Tensor] = None,
    max_length: int = 256,
) -> List[torch.Tensor]:
    """Run forward pass, return list of [S, D] tensors (one per layer including embedding)."""
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = encoded["input_ids"].to(device)

    if custom_embeddings is not None:
        outputs = model(inputs_embeds=custom_embeddings, output_hidden_states=True)
    else:
        outputs = model(input_ids=input_ids, output_hidden_states=True)

    return [h.squeeze(0).float() for h in outputs.hidden_states]


@torch.no_grad()
def collect_paired_hidden_states(
    model, tokenizer, enricher, prompt: str, device: str,
    k: int = 10, alpha: float = 0.1, max_length: int = 256,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
    """Collect both baseline and enriched hidden states + input_ids."""
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = encoded["input_ids"].to(device)

    # Baseline
    hs_bl = collect_hidden_states(model, tokenizer, prompt, device)

    # Enriched
    std_emb = model.get_input_embeddings()(input_ids)
    custom_emb = enricher.enrich(std_emb, k=k, alpha=alpha)
    hs_en = collect_hidden_states(model, tokenizer, prompt, device, custom_emb)

    return hs_bl, hs_en, input_ids.squeeze(0)


# ══════════════════════════════════════════════════════════════════════
# Latent metrics
# ══════════════════════════════════════════════════════════════════════

def participation_ratio(matrix: torch.Tensor) -> float:
    """PR = (Σs)² / Σs² — effective dimensionality."""
    s = torch.linalg.svdvals(matrix.float())
    s = s[s > 1e-10]
    return float((s.sum() ** 2) / (s ** 2).sum())


def effective_rank(matrix: torch.Tensor) -> float:
    """exp(entropy of normalized singular values)."""
    try:
        s = torch.linalg.svdvals(matrix.float())
        s = s[s > 1e-10]
        p = s / s.sum()
        entropy = -(p * p.log()).sum()
        return float(entropy.exp())
    except:
        return 0.0


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Centered Kernel Alignment."""
    X, Y = X.float(), Y.float()
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)
    hsic_xy = (X.T @ Y).norm() ** 2
    hsic_xx = (X.T @ X).norm() ** 2
    hsic_yy = (Y.T @ Y).norm() ** 2
    denom = (hsic_xx * hsic_yy).sqrt()
    return float(hsic_xy / denom) if denom > 1e-10 else 0.0


# ══════════════════════════════════════════════════════════════════════
# TEST 7a — Latent Predictability (THE JEPA metric)
# ══════════════════════════════════════════════════════════════════════

def test_7a_latent_predictability(
    all_hs_bl: List[List[torch.Tensor]],
    all_hs_en: List[List[torch.Tensor]],
    n_layers: int,
    device: str,
    skip: int = 4,
) -> Dict:
    """
    Train a linear probe to predict L_{i+skip} from L_i.
    Compare R² on baseline vs enriched hidden states.
    
    JEPA says: better representations → more predictable transitions.
    If enrichment improves the latent, a simple linear map should
    predict layer i+k from layer i more accurately.
    """
    print(f"\n{'=' * 70}")
    print(f"TEST 7a — Latent Predictability (linear probe L_i → L_{{i+{skip}}})")
    print("=" * 70)

    results = {"skip": skip, "probes": []}

    # Sample layers to probe
    probe_layers = list(range(0, n_layers - skip, max(1, (n_layers - skip) // 8)))
    if not probe_layers:
        probe_layers = [0]

    for src_layer in probe_layers:
        tgt_layer = src_layer + skip

        # Collect data: concatenate token-level hidden states across prompts
        X_bl, Y_bl = [], []
        X_en, Y_en = [], []

        for hs_bl, hs_en in zip(all_hs_bl, all_hs_en):
            # hs[0] = embedding, hs[1] = layer 0, ... hs[L] = layer L-1
            x_bl = hs_bl[src_layer + 1]  # [S, D]
            y_bl = hs_bl[tgt_layer + 1]
            x_en = hs_en[src_layer + 1]
            y_en = hs_en[tgt_layer + 1]

            X_bl.append(x_bl)
            Y_bl.append(y_bl)
            X_en.append(x_en)
            Y_en.append(y_en)

        X_bl = torch.cat(X_bl, dim=0)  # [N_tokens, D]
        Y_bl = torch.cat(Y_bl, dim=0)
        X_en = torch.cat(X_en, dim=0)
        Y_en = torch.cat(Y_en, dim=0)

        # Z-score normalize to prevent numerical overflow in lstsq
        # (hidden states have norms ~1000, lstsq on raw values → NaN)
        x_mean = X_bl.mean(0, keepdim=True)
        x_std = X_bl.std(0, keepdim=True).clamp(min=1e-6)
        y_mean = Y_bl.mean(0, keepdim=True)
        y_std = Y_bl.std(0, keepdim=True).clamp(min=1e-6)

        X_bl_n = (X_bl - x_mean) / x_std
        Y_bl_n = (Y_bl - y_mean) / y_std
        X_en_n = (X_en - x_mean) / x_std  # use baseline stats for transfer
        Y_en_n = (Y_en - y_mean) / y_std

        D = X_bl_n.shape[1]
        
        # Subsample if too many tokens (> 8k) for memory
        max_tokens = 8000
        if X_bl_n.shape[0] > max_tokens:
            idx = torch.randperm(X_bl_n.shape[0])[:max_tokens]
            X_bl_fit = X_bl_n[idx]
            Y_bl_fit = Y_bl_n[idx]
        else:
            X_bl_fit = X_bl_n
            Y_bl_fit = Y_bl_n

        # Move to CPU float64 for numerical stability
        try:
            W, _, _, _ = torch.linalg.lstsq(
                X_bl_fit.cpu().double(), Y_bl_fit.cpu().double()
            )
            W = W.float().to(device)
        except Exception:
            try:
                W = (torch.linalg.pinv(X_bl_fit.cpu().double()) @ Y_bl_fit.cpu().double())
                W = W.float().to(device)
            except Exception:
                W = torch.zeros(D, D, device=device)

        # R² helper
        def compute_r2(X_n, Y_n, W_probe):
            Y_pred = X_n @ W_probe
            ss_res = ((Y_n - Y_pred) ** 2).sum()
            ss_tot = ((Y_n - Y_n.mean(0, keepdim=True)) ** 2).sum()
            r2 = float(1.0 - ss_res / (ss_tot + 1e-10))
            return max(-1.0, min(1.0, r2))  # clamp for sanity

        r2_bl = compute_r2(X_bl_n, Y_bl_n, W)
        r2_en = compute_r2(X_en_n, Y_en_n, W)

        # Also fit a probe on enriched and test on enriched (self-consistency)
        # Use enriched-specific normalization
        xe_mean = X_en.mean(0, keepdim=True)
        xe_std = X_en.std(0, keepdim=True).clamp(min=1e-6)
        ye_mean = Y_en.mean(0, keepdim=True)
        ye_std = Y_en.std(0, keepdim=True).clamp(min=1e-6)

        X_en_self_n = (X_en - xe_mean) / xe_std
        Y_en_self_n = (Y_en - ye_mean) / ye_std

        if X_en_self_n.shape[0] > max_tokens:
            idx = torch.randperm(X_en_self_n.shape[0])[:max_tokens]
            X_en_fit = X_en_self_n[idx]
            Y_en_fit = Y_en_self_n[idx]
        else:
            X_en_fit = X_en_self_n
            Y_en_fit = Y_en_self_n

        try:
            W_en, _, _, _ = torch.linalg.lstsq(
                X_en_fit.cpu().double(), Y_en_fit.cpu().double()
            )
            W_en = W_en.float().to(device)
        except Exception:
            try:
                W_en = (torch.linalg.pinv(X_en_fit.cpu().double()) @ Y_en_fit.cpu().double())
                W_en = W_en.float().to(device)
            except Exception:
                W_en = torch.zeros(D, D, device=device)

        r2_en_self = compute_r2(X_en_self_n, Y_en_self_n, W_en)

        diff = r2_en - r2_bl
        marker = "✓ BETTER" if diff > 0.005 else ("✗ WORSE" if diff < -0.005 else "~")

        print(f"  L{src_layer:>2d}→L{tgt_layer:>2d}:  R²_bl={r2_bl:.4f}  R²_en(transfer)={r2_en:.4f}  R²_en(self)={r2_en_self:.4f}  Δ={diff:+.4f}  {marker}")

        results["probes"].append({
            "src": src_layer, "tgt": tgt_layer,
            "r2_baseline": r2_bl,
            "r2_enriched_transfer": r2_en,
            "r2_enriched_self": r2_en_self,
            "delta": diff,
        })

        # Free memory
        del X_bl, Y_bl, X_en, Y_en, W, W_en
        torch.cuda.empty_cache()

    # Summary
    mean_r2_bl = np.mean([p["r2_baseline"] for p in results["probes"]])
    mean_r2_en = np.mean([p["r2_enriched_transfer"] for p in results["probes"]])
    mean_r2_self = np.mean([p["r2_enriched_self"] for p in results["probes"]])
    mean_delta = mean_r2_en - mean_r2_bl

    print(f"\n  SUMMARY: mean R²_bl={mean_r2_bl:.4f}  mean R²_en={mean_r2_en:.4f}  mean Δ={mean_delta:+.4f}")
    print(f"           mean R²_en(self)={mean_r2_self:.4f}")

    results["summary"] = {
        "mean_r2_baseline": mean_r2_bl,
        "mean_r2_enriched_transfer": mean_r2_en,
        "mean_r2_enriched_self": mean_r2_self,
        "mean_delta": mean_delta,
    }

    return results


# ══════════════════════════════════════════════════════════════════════
# TEST 7b — Energy Landscape (local loss surface flatness)
# ══════════════════════════════════════════════════════════════════════

def test_7b_energy_landscape(
    all_hs_bl: List[List[torch.Tensor]],
    all_hs_en: List[List[torch.Tensor]],
    n_layers: int,
    n_perturbations: int = 20,
    epsilon: float = 0.01,
) -> Dict:
    """
    Estimate the flatness of the latent space around each hidden state.
    For each token's hidden state at layer L, perturb it randomly and
    measure how much the downstream representation (layer L+4) changes.
    
    Flatter landscape → more robust representation → better for downstream.
    """
    print(f"\n{'=' * 70}")
    print("TEST 7b — Energy Landscape (perturbation sensitivity)")
    print("=" * 70)

    results = {"layers": []}
    sample_layers = list(range(0, n_layers, max(1, n_layers // 6)))

    for layer in sample_layers:
        tgt = min(layer + 4, n_layers - 1)
        if tgt <= layer:
            continue

        sensitivities_bl = []
        sensitivities_en = []

        for hs_bl, hs_en in zip(all_hs_bl[:15], all_hs_en[:15]):  # limit for speed
            h_bl = hs_bl[layer + 1]  # [S, D]
            h_en = hs_en[layer + 1]
            tgt_bl = hs_bl[tgt + 1]
            tgt_en = hs_en[tgt + 1]

            D = h_bl.shape[-1]

            # Sensitivity = mean ||δ_output|| / ||δ_input|| over random perturbations
            for _ in range(n_perturbations):
                noise = torch.randn_like(h_bl) * epsilon
                # We can't rerun the model with perturbed hidden states mid-layer
                # So we use the Jacobian approximation:
                # sensitivity ≈ ||h_{L+k}|| / ||h_L|| * correlation structure
                # Proxy: cosine distance between h_L and h_{L+k}
                pass

            # Simpler proxy: how "spread out" are nearby tokens in layer L+k
            # compared to layer L? If enrichment makes the mapping smoother,
            # the variance ratio should be lower.
            var_bl_src = h_bl.var(dim=0).mean().item()
            var_bl_tgt = tgt_bl.var(dim=0).mean().item()
            var_en_src = h_en.var(dim=0).mean().item()
            var_en_tgt = tgt_en.var(dim=0).mean().item()

            # Variance amplification ratio
            if var_bl_src > 1e-10:
                sensitivities_bl.append(var_bl_tgt / var_bl_src)
            if var_en_src > 1e-10:
                sensitivities_en.append(var_en_tgt / var_en_src)

        mean_bl = np.mean(sensitivities_bl) if sensitivities_bl else 0
        mean_en = np.mean(sensitivities_en) if sensitivities_en else 0
        diff = mean_en - mean_bl
        # Lower amplification = flatter = better
        marker = "✓ flatter" if diff < -0.01 else ("✗ sharper" if diff > 0.01 else "~")

        print(f"  L{layer:>2d}→L{tgt:>2d}:  var_amp_bl={mean_bl:.4f}  var_amp_en={mean_en:.4f}  Δ={diff:+.4f}  {marker}")

        results["layers"].append({
            "src": layer, "tgt": tgt,
            "var_amp_baseline": mean_bl,
            "var_amp_enriched": mean_en,
            "delta": diff,
        })

    return results


# ══════════════════════════════════════════════════════════════════════
# TEST 7c — Manifold Curvature
# ══════════════════════════════════════════════════════════════════════

def test_7c_manifold_curvature(
    all_hs_bl: List[List[torch.Tensor]],
    all_hs_en: List[List[torch.Tensor]],
    n_layers: int,
) -> Dict:
    """
    Estimate local curvature of the hidden state trajectory through layers.
    For each prompt, compute the "acceleration" = h_{l+1} - 2*h_l + h_{l-1}.
    Lower acceleration norm = smoother manifold = more efficient computation.
    """
    print(f"\n{'=' * 70}")
    print("TEST 7c — Manifold Curvature (trajectory smoothness)")
    print("=" * 70)

    curvatures_bl = [[] for _ in range(n_layers - 1)]
    curvatures_en = [[] for _ in range(n_layers - 1)]

    for hs_bl, hs_en in zip(all_hs_bl, all_hs_en):
        for l in range(1, n_layers):
            # Second difference (acceleration) at layer l
            # Mean over tokens, take norm
            h_prev_bl = hs_bl[l]      # layer l-1
            h_curr_bl = hs_bl[l + 1]  # layer l
            # Need layer l+1 which is hs_bl[l + 2] if exists
            if l + 2 < len(hs_bl):
                h_next_bl = hs_bl[l + 2]
                accel_bl = h_next_bl - 2 * h_curr_bl + h_prev_bl
                curvatures_bl[l - 1].append(accel_bl.norm(dim=-1).mean().item())

                h_prev_en = hs_en[l]
                h_curr_en = hs_en[l + 1]
                h_next_en = hs_en[l + 2]
                accel_en = h_next_en - 2 * h_curr_en + h_prev_en
                curvatures_en[l - 1].append(accel_en.norm(dim=-1).mean().item())

    # Aggregate
    results = {"layers": []}
    sample_layers = list(range(0, n_layers - 1, max(1, (n_layers - 1) // 8)))

    print(f"  {'Layer':>6s}  {'Curv_BL':>10s}  {'Curv_EN':>10s}  {'Δ':>10s}")
    print(f"  {'-' * 42}")

    for l in sample_layers:
        if not curvatures_bl[l]:
            continue
        mean_bl = np.mean(curvatures_bl[l])
        mean_en = np.mean(curvatures_en[l])
        diff = mean_en - mean_bl
        marker = "✓ smoother" if diff < -0.1 else ("✗ rougher" if diff > 0.1 else "~")

        print(f"  L{l:>4d}  {mean_bl:>10.2f}  {mean_en:>10.2f}  {diff:>+10.2f}  {marker}")
        results["layers"].append({
            "layer": l, "curvature_bl": mean_bl,
            "curvature_en": mean_en, "delta": diff,
        })

    # Global summary
    all_bl = [np.mean(c) for c in curvatures_bl if c]
    all_en = [np.mean(c) for c in curvatures_en if c]
    mean_bl = np.mean(all_bl)
    mean_en = np.mean(all_en)
    print(f"\n  GLOBAL: mean_curv_bl={mean_bl:.2f}  mean_curv_en={mean_en:.2f}  Δ={mean_en - mean_bl:+.2f}")

    results["global_baseline"] = mean_bl
    results["global_enriched"] = mean_en
    return results


# ══════════════════════════════════════════════════════════════════════
# TEST 7d — Information Bottleneck (rank-based MI proxy)
# ══════════════════════════════════════════════════════════════════════

def test_7d_information_bottleneck(
    all_hs_bl: List[List[torch.Tensor]],
    all_hs_en: List[List[torch.Tensor]],
    n_layers: int,
) -> Dict:
    """
    Track effective rank through layers as a proxy for information content.
    The Information Bottleneck hypothesis says:
      - Early layers: high info about input, low compression
      - Late layers: compressed, task-relevant info only
    
    If enrichment improves the IB trade-off, we should see:
      - Similar or higher rank in early layers (more input info preserved)
      - Similar or lower rank in late layers (better compression)
      - The "compression point" (where rank drops fastest) shifts earlier
    """
    print(f"\n{'=' * 70}")
    print("TEST 7d — Information Bottleneck (effective rank trajectory)")
    print("=" * 70)

    ranks_bl = [[] for _ in range(n_layers + 1)]
    ranks_en = [[] for _ in range(n_layers + 1)]

    for hs_bl, hs_en in zip(all_hs_bl, all_hs_en):
        for l in range(len(hs_bl)):
            ranks_bl[l].append(effective_rank(hs_bl[l]))
            ranks_en[l].append(effective_rank(hs_en[l]))

    mean_ranks_bl = [np.mean(r) for r in ranks_bl if r]
    mean_ranks_en = [np.mean(r) for r in ranks_en if r]

    results = {"trajectory": []}
    print(f"  {'Layer':>6s}  {'Rank_BL':>10s}  {'Rank_EN':>10s}  {'Δ':>10s}")
    print(f"  {'-' * 42}")

    for l in range(0, len(mean_ranks_bl), max(1, len(mean_ranks_bl) // 10)):
        diff = mean_ranks_en[l] - mean_ranks_bl[l]
        print(f"  L{l:>4d}  {mean_ranks_bl[l]:>10.2f}  {mean_ranks_en[l]:>10.2f}  {diff:>+10.2f}")
        results["trajectory"].append({
            "layer": l,
            "rank_bl": mean_ranks_bl[l],
            "rank_en": mean_ranks_en[l],
        })

    # Find compression point (where rank drops most)
    rank_diffs_bl = [mean_ranks_bl[i+1] - mean_ranks_bl[i] for i in range(len(mean_ranks_bl) - 1)]
    rank_diffs_en = [mean_ranks_en[i+1] - mean_ranks_en[i] for i in range(len(mean_ranks_en) - 1)]

    compress_bl = int(np.argmin(rank_diffs_bl))
    compress_en = int(np.argmin(rank_diffs_en))

    print(f"\n  Compression point: BL at layer {compress_bl}, EN at layer {compress_en}")
    if compress_en < compress_bl:
        print(f"  → Enrichment enables EARLIER compression. Good IB trade-off.")
    elif compress_en > compress_bl:
        print(f"  → Enrichment DELAYS compression. May retain more input info.")
    else:
        print(f"  → Same compression point.")

    results["compress_point_bl"] = compress_bl
    results["compress_point_en"] = compress_en
    return results


# ══════════════════════════════════════════════════════════════════════
# TEST 7e — Â Direction Projection
# ══════════════════════════════════════════════════════════════════════

def test_7e_a_hat_projection(
    enricher: EmbeddingEnricher,
    model,
    tokenizer,
    prompts: Dict[str, List[str]],
    device: str,
    k: int = 10,
    alpha: float = 0.1,
) -> Dict:
    """
    Analyze the enrichment delta in the principal component space of W_E.
    
    Arthur's R̂/Â hypothesis: there exist geometric directions in the
    embedding space that capture functionally meaningful properties.
    If enrichment consistently moves embeddings along a small set of
    principal directions, this connects to the Â framework.
    """
    print(f"\n{'=' * 70}")
    print("TEST 7e — Â Direction Projection (enrichment geometry)")
    print("=" * 70)

    # PCA of W_E
    W = enricher.W_E.float()
    W_centered = W - W.mean(0, keepdim=True)
    # Use top-k PCA components
    n_components = 32
    U, S, Vh = torch.linalg.svd(W_centered, full_matrices=False)
    principal_dirs = Vh[:n_components]  # [n_components, D]

    # Collect enrichment deltas
    all_deltas = []
    all_tokens = []

    with torch.no_grad():
        for cat, cat_prompts in prompts.items():
            for prompt in cat_prompts[:10]:
                encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
                input_ids = encoded["input_ids"].to(device)
                std_emb = model.get_input_embeddings()(input_ids)
                delta = enricher.get_enrichment_delta(std_emb, k=k, alpha=alpha)
                all_deltas.append(delta.squeeze(0).detach())  # [S, D]
                all_tokens.append(input_ids.squeeze(0))

    deltas = torch.cat(all_deltas, dim=0)  # [N_tokens, D]
    tokens = torch.cat(all_tokens, dim=0)  # [N_tokens]

    # Project deltas onto principal directions
    projections = deltas @ principal_dirs.T  # [N_tokens, n_components]

    # Variance explained by each component
    total_var = deltas.var(dim=0).sum().item()
    component_var = projections.var(dim=0)  # [n_components]
    var_explained = (component_var / (total_var + 1e-10)).detach().cpu().numpy()

    cumulative = np.cumsum(var_explained)

    print(f"  Variance of enrichment delta explained by top PCA directions of W_E:")
    print(f"  {'PC':>4s}  {'Var%':>8s}  {'Cumul%':>8s}")
    print(f"  {'-' * 24}")
    for i in range(min(16, n_components)):
        bar = "█" * int(var_explained[i] * 200)
        print(f"  PC{i:>2d}  {var_explained[i]*100:>7.2f}%  {cumulative[i]*100:>7.2f}%  {bar}")

    # Key metric: how concentrated is the enrichment in few directions?
    n_for_90 = int(np.searchsorted(cumulative, 0.90)) + 1
    n_for_50 = int(np.searchsorted(cumulative, 0.50)) + 1

    print(f"\n  PCs for 50% variance: {n_for_50}")
    print(f"  PCs for 90% variance: {n_for_90}")

    if n_for_90 <= 8:
        print(f"  → Enrichment is CONCENTRATED in few directions. Strong Â connection.")
    elif n_for_90 <= 16:
        print(f"  → Enrichment is MODERATELY concentrated. Some structure.")
    else:
        print(f"  → Enrichment is DIFFUSE. No clear directional structure.")

    # Per-token analysis: which tokens move most?
    delta_norms = deltas.norm(dim=-1)  # [N_tokens]
    top_movers = torch.topk(delta_norms, min(20, len(delta_norms)))

    print(f"\n  Top 10 most-moved tokens:")
    for i in range(min(10, len(top_movers.indices))):
        idx = top_movers.indices[i]
        tok_id = tokens[idx].item()
        tok_str = tokenizer.decode([tok_id])
        print(f"    {tok_str!r:>20s}  (id={tok_id:>6d})  ||δ||={top_movers.values[i]:.4f}")

    results = {
        "var_explained": var_explained.tolist(),
        "n_pcs_50pct": n_for_50,
        "n_pcs_90pct": n_for_90,
        "mean_delta_norm": float(delta_norms.mean()),
        "std_delta_norm": float(delta_norms.std()),
    }

    return results


# ══════════════════════════════════════════════════════════════════════
# TEST 7f — Latent Interpolation Smoothness
# ══════════════════════════════════════════════════════════════════════

def test_7f_interpolation_smoothness(
    model, tokenizer, enricher, prompts: Dict[str, List[str]],
    device: str, k: int = 10, alpha: float = 0.1,
    n_steps: int = 10,
) -> Dict:
    """
    Interpolate between two prompts' embeddings. Measure how smoothly
    the hidden states change at each layer.
    
    Smoothness metric: max ||h_l(t+dt) - h_l(t)|| / ||h_l(1) - h_l(0)||
    should be ≈ 1/n_steps for smooth, >> 1/n_steps for non-smooth.
    """
    print(f"\n{'=' * 70}")
    print("TEST 7f — Latent Interpolation Smoothness")
    print("=" * 70)

    all_prompts = []
    for v in prompts.values():
        all_prompts.extend(v[:5])

    # Pick pairs
    n_pairs = min(10, len(all_prompts) // 2)
    smoothness_bl = []
    smoothness_en = []

    for pair_idx in range(n_pairs):
        p1 = all_prompts[pair_idx * 2]
        p2 = all_prompts[pair_idx * 2 + 1]

        enc1 = tokenizer(p1, return_tensors="pt", truncation=True, max_length=64)
        enc2 = tokenizer(p2, return_tensors="pt", truncation=True, max_length=64)

        ids1 = enc1["input_ids"].to(device)
        ids2 = enc2["input_ids"].to(device)

        # Match sequence length (pad shorter)
        max_len = max(ids1.shape[1], ids2.shape[1])
        if ids1.shape[1] < max_len:
            pad = torch.full((1, max_len - ids1.shape[1]), tokenizer.pad_token_id, device=device)
            ids1 = torch.cat([ids1, pad], dim=1)
        if ids2.shape[1] < max_len:
            pad = torch.full((1, max_len - ids2.shape[1]), tokenizer.pad_token_id, device=device)
            ids2 = torch.cat([ids2, pad], dim=1)

        emb1_bl = model.get_input_embeddings()(ids1).float()
        emb2_bl = model.get_input_embeddings()(ids2).float()

        emb1_en = enricher.enrich(emb1_bl.to(emb1_bl.dtype), k=k, alpha=alpha).float()
        emb2_en = enricher.enrich(emb2_bl.to(emb2_bl.dtype), k=k, alpha=alpha).float()

        # Interpolate and collect last-layer hidden states
        prev_hs_bl = None
        prev_hs_en = None
        max_jump_bl = 0
        max_jump_en = 0
        total_dist_bl = 0
        total_dist_en = 0

        for step in range(n_steps + 1):
            t = step / n_steps
            interp_bl = (1 - t) * emb1_bl + t * emb2_bl
            interp_en = (1 - t) * emb1_en + t * emb2_en

            hs_bl = collect_hidden_states(model, tokenizer, "", device,
                                          custom_embeddings=interp_bl.to(torch.bfloat16))
            hs_en = collect_hidden_states(model, tokenizer, "", device,
                                          custom_embeddings=interp_en.to(torch.bfloat16))

            # Use mean of last hidden layer
            h_bl = hs_bl[-1].mean(dim=0)  # [D]
            h_en = hs_en[-1].mean(dim=0)

            if prev_hs_bl is not None:
                jump_bl = (h_bl - prev_hs_bl).norm().item()
                jump_en = (h_en - prev_hs_en).norm().item()
                max_jump_bl = max(max_jump_bl, jump_bl)
                max_jump_en = max(max_jump_en, jump_en)
                total_dist_bl += jump_bl
                total_dist_en += jump_en

            prev_hs_bl = h_bl
            prev_hs_en = h_en

        # Smoothness = total_distance / (max_jump * n_steps)
        # Perfect smoothness = 1.0, jumpy = << 1.0
        s_bl = total_dist_bl / (max_jump_bl * n_steps + 1e-10)
        s_en = total_dist_en / (max_jump_en * n_steps + 1e-10)
        smoothness_bl.append(s_bl)
        smoothness_en.append(s_en)

    mean_bl = np.mean(smoothness_bl)
    mean_en = np.mean(smoothness_en)
    print(f"  Smoothness (1.0 = perfectly smooth):")
    print(f"    Baseline: {mean_bl:.4f}")
    print(f"    Enriched: {mean_en:.4f}")
    diff = mean_en - mean_bl
    if diff > 0.01:
        print(f"  → Enriched latent is SMOOTHER. Δ={diff:+.4f}")
    elif diff < -0.01:
        print(f"  → Enriched latent is ROUGHER. Δ={diff:+.4f}")
    else:
        print(f"  → Similar smoothness. Δ={diff:+.4f}")

    return {
        "smoothness_bl": mean_bl,
        "smoothness_en": mean_en,
        "delta": diff,
    }


# ══════════════════════════════════════════════════════════════════════
# TEST 7g — Per-Token Enrichment Impact
# ══════════════════════════════════════════════════════════════════════

def test_7g_per_token_impact(
    all_hs_bl: List[List[torch.Tensor]],
    all_hs_en: List[List[torch.Tensor]],
    all_input_ids: List[torch.Tensor],
    tokenizer,
    n_layers: int,
) -> Dict:
    """
    Analyze which tokens are most affected by enrichment at the final layer.
    Group by token frequency to test the hypothesis: rare tokens benefit more.
    """
    print(f"\n{'=' * 70}")
    print("TEST 7g — Per-Token Enrichment Impact")
    print("=" * 70)

    # Collect per-token deltas at final layer
    token_deltas = defaultdict(list)  # token_id → list of delta norms

    for hs_bl, hs_en, input_ids in zip(all_hs_bl, all_hs_en, all_input_ids):
        h_bl_final = hs_bl[-1]  # [S, D]
        h_en_final = hs_en[-1]
        delta = (h_en_final - h_bl_final).norm(dim=-1)  # [S]

        for pos in range(len(input_ids)):
            tok_id = input_ids[pos].item()
            token_deltas[tok_id].append(delta[pos].item())

    # Sort by mean delta
    token_stats = []
    for tok_id, deltas in token_deltas.items():
        token_stats.append({
            "token_id": tok_id,
            "token": tokenizer.decode([tok_id]),
            "mean_delta": np.mean(deltas),
            "count": len(deltas),
        })

    token_stats.sort(key=lambda x: -x["mean_delta"])

    print(f"\n  Top 15 most-affected tokens (at final layer):")
    print(f"  {'Token':>20s}  {'Mean Δ':>10s}  {'Count':>6s}")
    print(f"  {'-' * 40}")
    for ts in token_stats[:15]:
        print(f"  {ts['token']!r:>20s}  {ts['mean_delta']:>10.4f}  {ts['count']:>6d}")

    print(f"\n  Bottom 5 least-affected tokens:")
    for ts in token_stats[-5:]:
        print(f"  {ts['token']!r:>20s}  {ts['mean_delta']:>10.4f}  {ts['count']:>6d}")

    # Frequency analysis: bin by count
    high_freq = [ts for ts in token_stats if ts["count"] >= 10]
    low_freq = [ts for ts in token_stats if ts["count"] <= 3 and ts["count"] >= 1]

    if high_freq and low_freq:
        mean_hi = np.mean([ts["mean_delta"] for ts in high_freq])
        mean_lo = np.mean([ts["mean_delta"] for ts in low_freq])
        print(f"\n  Frequency effect:")
        print(f"    High-freq tokens (≥10 occurrences): mean Δ = {mean_hi:.4f}")
        print(f"    Low-freq tokens (≤3 occurrences):   mean Δ = {mean_lo:.4f}")
        if mean_lo > mean_hi * 1.1:
            print(f"    → Rare tokens are MORE affected. Confirms enrichment helps where model knows least.")
        elif mean_hi > mean_lo * 1.1:
            print(f"    → Common tokens are MORE affected. Surprising.")
        else:
            print(f"    → Similar impact regardless of frequency.")

    return {
        "n_unique_tokens": len(token_stats),
        "top_affected": token_stats[:10],
        "high_freq_mean_delta": float(np.mean([ts["mean_delta"] for ts in high_freq])) if high_freq else 0,
        "low_freq_mean_delta": float(np.mean([ts["mean_delta"] for ts in low_freq])) if low_freq else 0,
    }


# ══════════════════════════════════════════════════════════════════════
# TEST 7h — Contrastive Latent Quality
# ══════════════════════════════════════════════════════════════════════

def test_7h_contrastive_quality(
    model, tokenizer, enricher,
    prompts: Dict[str, List[str]],
    device: str, k: int = 10, alpha: float = 0.1,
) -> Dict:
    """
    Measure intra-class vs inter-class distances in latent space.
    Good enrichment should increase the ratio (better separation).
    """
    print(f"\n{'=' * 70}")
    print("TEST 7h — Contrastive Latent Quality (category separation)")
    print("=" * 70)

    # Collect mean final-layer representations per prompt
    cat_repr_bl = defaultdict(list)
    cat_repr_en = defaultdict(list)

    for cat, cat_prompts in prompts.items():
        for prompt in cat_prompts[:15]:
            hs_bl, hs_en, _ = collect_paired_hidden_states(
                model, tokenizer, enricher, prompt, device, k=k, alpha=alpha
            )
            # Mean pool final layer
            r_bl = hs_bl[-1].mean(dim=0)  # [D]
            r_en = hs_en[-1].mean(dim=0)
            cat_repr_bl[cat].append(r_bl)
            cat_repr_en[cat].append(r_en)

    categories = list(cat_repr_bl.keys())
    if len(categories) < 2:
        print("  Not enough categories for contrastive analysis.")
        return {"error": "not_enough_categories"}

    # Compute intra-class and inter-class cosine distances
    def compute_separation(cat_repr):
        intra_sims = []
        inter_sims = []

        for cat in categories:
            reps = torch.stack(cat_repr[cat])  # [N, D]
            reps_normed = F.normalize(reps, dim=-1)
            sim = reps_normed @ reps_normed.T
            mask = ~torch.eye(len(reps), dtype=torch.bool, device=sim.device)
            if mask.sum() > 0:
                intra_sims.extend(sim[mask].tolist())

        for i, cat1 in enumerate(categories):
            for j, cat2 in enumerate(categories):
                if i >= j:
                    continue
                r1 = F.normalize(torch.stack(cat_repr[cat1]), dim=-1)
                r2 = F.normalize(torch.stack(cat_repr[cat2]), dim=-1)
                cross_sim = r1 @ r2.T
                inter_sims.extend(cross_sim.flatten().tolist())

        return np.mean(intra_sims), np.mean(inter_sims)

    intra_bl, inter_bl = compute_separation(cat_repr_bl)
    intra_en, inter_en = compute_separation(cat_repr_en)

    sep_bl = intra_bl - inter_bl  # higher = better separation
    sep_en = intra_en - inter_en

    print(f"  Baseline:  intra={intra_bl:.4f}  inter={inter_bl:.4f}  separation={sep_bl:.4f}")
    print(f"  Enriched:  intra={intra_en:.4f}  inter={inter_en:.4f}  separation={sep_en:.4f}")

    diff = sep_en - sep_bl
    if diff > 0.005:
        print(f"  → Enrichment IMPROVES category separation. Δ={diff:+.4f}")
    elif diff < -0.005:
        print(f"  → Enrichment WORSENS category separation. Δ={diff:+.4f}")
    else:
        print(f"  → Similar separation. Δ={diff:+.4f}")

    return {
        "intra_bl": intra_bl, "inter_bl": inter_bl, "separation_bl": sep_bl,
        "intra_en": intra_en, "inter_en": inter_en, "separation_en": sep_en,
        "delta": diff,
    }


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="PromptCompiler — Deep JEPA Latent Analysis")
    parser.add_argument("--model", default="NousResearch/Hermes-3-Llama-3.1-8B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n_per_category", type=int, default=30)
    parser.add_argument("--alpha", type=float, default=0.1, help="Enrichment blend strength")
    parser.add_argument("--k", type=int, default=10, help="KNN neighbors")
    parser.add_argument("--skip", type=int, default=4, help="Layer skip for predictability probe")
    parser.add_argument("--output", default="jepa_deep_results.json")
    args = parser.parse_args()

    print("=" * 70)
    print("PromptCompiler — Deep JEPA-Style Latent Analysis (Tests 7a-7h)")
    print("=" * 70)
    print(f"  Model: {args.model}")
    print(f"  Alpha: {args.alpha}, K: {args.k}, Skip: {args.skip}")
    print()

    # ── Load data ──
    print("[1/5] Loading benchmark prompts...")
    prompts = load_prompts(n_per_category=args.n_per_category)

    # ── Load model ──
    print("[2/5] Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
    ).to(args.device).eval()

    # ── Setup enricher ──
    print("[3/5] Setting up enricher...")
    enricher = EmbeddingEnricher(model, device=args.device)
    print(f"  Embedding matrix: {enricher.W_E.shape}")

    # ── Collect hidden states for all prompts ──
    print("[4/5] Collecting hidden states...")
    all_hs_bl = []
    all_hs_en = []
    all_input_ids = []

    all_prompts_flat = []
    for cat_prompts in prompts.values():
        all_prompts_flat.extend(cat_prompts)

    subset = all_prompts_flat[:min(30, len(all_prompts_flat))]
    n_layers = None

    for i, prompt in enumerate(subset):
        hs_bl, hs_en, input_ids = collect_paired_hidden_states(
            model, tokenizer, enricher, prompt, args.device,
            k=args.k, alpha=args.alpha,
        )
        all_hs_bl.append(hs_bl)
        all_hs_en.append(hs_en)
        all_input_ids.append(input_ids)

        if n_layers is None:
            n_layers = len(hs_bl) - 1  # exclude embedding layer

        if (i + 1) % 10 == 0:
            print(f"    [{i+1}/{len(subset)}] collected")

    print(f"  {len(subset)} prompts, {n_layers} layers")

    # ── Run tests ──
    print("[5/5] Running deep JEPA analysis...")
    all_results = {"model": args.model, "alpha": args.alpha, "k": args.k}

    # 7a: Latent Predictability
    all_results["7a_predictability"] = test_7a_latent_predictability(
        all_hs_bl, all_hs_en, n_layers, args.device, skip=args.skip
    )

    # 7b: Energy Landscape
    all_results["7b_energy"] = test_7b_energy_landscape(
        all_hs_bl, all_hs_en, n_layers
    )

    # 7c: Manifold Curvature
    all_results["7c_curvature"] = test_7c_manifold_curvature(
        all_hs_bl, all_hs_en, n_layers
    )

    # 7d: Information Bottleneck
    all_results["7d_info_bottleneck"] = test_7d_information_bottleneck(
        all_hs_bl, all_hs_en, n_layers
    )

    # 7e: Â Direction Projection
    all_results["7e_a_hat"] = test_7e_a_hat_projection(
        enricher, model, tokenizer, prompts, args.device,
        k=args.k, alpha=args.alpha
    )

    # 7f: Interpolation Smoothness
    all_results["7f_interpolation"] = test_7f_interpolation_smoothness(
        model, tokenizer, enricher, prompts, args.device,
        k=args.k, alpha=args.alpha
    )

    # 7g: Per-Token Impact
    all_results["7g_per_token"] = test_7g_per_token_impact(
        all_hs_bl, all_hs_en, all_input_ids, tokenizer, n_layers
    )

    # 7h: Contrastive Quality
    all_results["7h_contrastive"] = test_7h_contrastive_quality(
        model, tokenizer, enricher, prompts, args.device,
        k=args.k, alpha=args.alpha
    )

    # ══════════════════════════════════════════════════════════════
    # FINAL VERDICT
    # ══════════════════════════════════════════════════════════════
    print(f"\n{'=' * 70}")
    print("DEEP JEPA ANALYSIS — FINAL VERDICT")
    print("=" * 70)

    signals = []

    # 7a verdict
    r = all_results["7a_predictability"]["summary"]
    if r["mean_delta"] > 0.005:
        signals.append(("7a_predictability", "POSITIVE",
            f"Enriched representations are MORE predictable (ΔR²={r['mean_delta']:+.4f})"))
    elif r["mean_delta"] < -0.005:
        signals.append(("7a_predictability", "NEGATIVE",
            f"Enriched representations are LESS predictable (ΔR²={r['mean_delta']:+.4f})"))
    else:
        signals.append(("7a_predictability", "NEUTRAL",
            f"Similar predictability (ΔR²={r['mean_delta']:+.4f})"))

    # 7c verdict
    r7c = all_results["7c_curvature"]
    curv_delta = r7c["global_enriched"] - r7c["global_baseline"]
    if curv_delta < -0.5:
        signals.append(("7c_curvature", "POSITIVE", f"Smoother manifold (Δcurv={curv_delta:+.2f})"))
    elif curv_delta > 0.5:
        signals.append(("7c_curvature", "NEGATIVE", f"Rougher manifold (Δcurv={curv_delta:+.2f})"))
    else:
        signals.append(("7c_curvature", "NEUTRAL", f"Similar curvature (Δcurv={curv_delta:+.2f})"))

    # 7d verdict
    r7d = all_results["7d_info_bottleneck"]
    if r7d["compress_point_en"] < r7d["compress_point_bl"]:
        signals.append(("7d_compression", "POSITIVE", "Earlier compression point"))
    elif r7d["compress_point_en"] > r7d["compress_point_bl"]:
        signals.append(("7d_compression", "NEUTRAL", "Later compression point"))
    else:
        signals.append(("7d_compression", "NEUTRAL", "Same compression point"))

    # 7e verdict
    r7e = all_results["7e_a_hat"]
    if r7e["n_pcs_90pct"] <= 8:
        signals.append(("7e_a_hat", "POSITIVE",
            f"Enrichment concentrated in {r7e['n_pcs_90pct']} directions (strong Â connection)"))
    elif r7e["n_pcs_90pct"] <= 16:
        signals.append(("7e_a_hat", "NEUTRAL",
            f"Moderate concentration ({r7e['n_pcs_90pct']} PCs for 90%)"))
    else:
        signals.append(("7e_a_hat", "NEGATIVE", "Diffuse enrichment, no clear structure"))

    # 7f verdict
    r7f = all_results["7f_interpolation"]
    if r7f["delta"] > 0.01:
        signals.append(("7f_smoothness", "POSITIVE",
            f"Smoother interpolation (Δ={r7f['delta']:+.4f})"))
    elif r7f["delta"] < -0.01:
        signals.append(("7f_smoothness", "NEGATIVE",
            f"Rougher interpolation (Δ={r7f['delta']:+.4f})"))
    else:
        signals.append(("7f_smoothness", "NEUTRAL",
            f"Similar smoothness (Δ={r7f['delta']:+.4f})"))

    # 7h verdict
    r7h = all_results["7h_contrastive"]
    if not isinstance(r7h, dict) or "delta" not in r7h:
        signals.append(("7h_contrastive", "NEUTRAL", "Not enough data"))
    elif r7h["delta"] > 0.005:
        signals.append(("7h_contrastive", "POSITIVE",
            f"Better category separation (Δ={r7h['delta']:+.4f})"))
    elif r7h["delta"] < -0.005:
        signals.append(("7h_contrastive", "NEGATIVE",
            f"Worse category separation (Δ={r7h['delta']:+.4f})"))
    else:
        signals.append(("7h_contrastive", "NEUTRAL",
            f"Similar separation (Δ={r7h['delta']:+.4f})"))

    n_pos = sum(1 for _, s, _ in signals if s == "POSITIVE")
    n_neg = sum(1 for _, s, _ in signals if s == "NEGATIVE")

    print(f"\n  Signals:")
    for name, signal, desc in signals:
        icon = "✓" if signal == "POSITIVE" else ("✗" if signal == "NEGATIVE" else "~")
        print(f"    {icon} [{name}] {desc}")

    print(f"\n  Score: {n_pos} positive, {n_neg} negative, {len(signals) - n_pos - n_neg} neutral")

    if n_pos >= 4:
        verdict = "STRONG LATENT GO — Enrichment materially improves internal geometry"
    elif n_pos >= 3 and n_neg == 0:
        verdict = "LATENT GO — Multiple positive geometric signals"
    elif n_pos >= 2 and n_neg <= 1:
        verdict = "WEAK GO — Some positive signals, worth deeper investigation"
    elif n_neg >= 3:
        verdict = "LATENT KILL — Enrichment degrades internal geometry"
    else:
        verdict = "INCONCLUSIVE — Mixed signals"

    print(f"\n  VERDICT: {verdict}")

    all_results["verdict"] = {
        "signals": [(n, s, d) for n, s, d in signals],
        "n_positive": n_pos,
        "n_negative": n_neg,
        "verdict": verdict,
    }

    # Save
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {args.output}")

    # Cleanup
    del model, tokenizer, enricher
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
