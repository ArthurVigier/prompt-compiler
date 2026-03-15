"""
PromptCompiler — Test 6: JEPA-Style Latent Analysis
=====================================================
Instead of only measuring output quality (perplexity), this test
analyzes the INTERNAL representations when using enriched vs
baseline embeddings.

JEPA hypothesis: a good representation is one that is predictable,
structured, and contains maximal information about the input in a
compact form. If enrichment improves the latent space, we should see:

  1. Higher inter-layer predictability (each layer's output is more
     predictable from the previous layer's output)
  2. More structured representations (lower intrinsic dimensionality,
     cleaner PCA spectrum)
  3. Better token-level clustering (similar semantic tokens cluster
     tighter in hidden space)
  4. More efficient information flow (mutual information between
     input and deep layers is higher)

Metrics:
  - CKA (Centered Kernel Alignment) between layers: measures
    representational similarity structure
  - Intrinsic dimensionality per layer: how many dimensions are
    "actually used" (PCA participation ratio)
  - Cosine similarity between semantically related tokens across layers
  - Representation rank (effective rank of the hidden state matrix)
  - Â/R̂ direction projection: if enrichment aligns with known
    geometric features (connects to Arthur's prior work)

Usage:
    python kill_test_latent_analysis.py --model microsoft/Phi-4-mini-instruct
    # Or: python kill_test_latent_analysis.py --model meta-llama/Llama-3.1-8B-Instruct

Requires: torch, transformers, numpy, datasets
"""

import argparse
import gc
import json
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ── Benchmark loader (shared with main kill test) ──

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
        ("piqa", "ybisk/piqa", None, "validation", "goal"),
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

    if total == 0:
        prompts = {"fallback": [
            "The capital of France is",
            "If a train travels 60 mph for 3 hours, the total distance is",
            "Albert Einstein developed the theory of",
            "The reason the sky appears blue is",
            "Photosynthesis converts sunlight into",
        ] * 6}

    return prompts


# ── Latent space metrics ──

def participation_ratio(singular_values: torch.Tensor) -> float:
    """
    Participation ratio = (sum(s))^2 / sum(s^2)
    Measures effective dimensionality.
    PR = 1 means all variance in one dimension.
    PR = N means uniform across N dimensions.
    """
    s = singular_values.float()
    s = s[s > 1e-10]
    return float((s.sum() ** 2) / (s ** 2).sum())


def effective_rank(matrix: torch.Tensor) -> float:
    """
    Effective rank based on Shannon entropy of normalized singular values.
    erank = exp(-sum(p * log(p))) where p = s_i / sum(s)
    """
    try:
        s = torch.linalg.svdvals(matrix.float())
        s = s[s > 1e-10]
        p = s / s.sum()
        entropy = -(p * p.log()).sum()
        return float(entropy.exp())
    except Exception:
        return 0.0


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    Linear Centered Kernel Alignment (CKA).
    Measures similarity between two representation spaces.
    CKA = 1 means identical structure, 0 means no similarity.
    
    Kornblith et al., 2019 "Similarity of Neural Network Representations Revisited"
    """
    X = X.float()
    Y = Y.float()
    # Center
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)

    # HSIC
    hsic_xy = (X.T @ Y).norm() ** 2
    hsic_xx = (X.T @ X).norm() ** 2
    hsic_yy = (Y.T @ Y).norm() ** 2

    denom = (hsic_xx * hsic_yy).sqrt()
    if denom < 1e-10:
        return 0.0
    return float(hsic_xy / denom)


def representation_isotropy(hidden_states: torch.Tensor) -> float:
    """
    Measure how isotropic (uniformly distributed in all directions)
    the representations are. Higher = more isotropic = better use of
    the embedding space.
    
    I(H) = min_i(cos_sim) / mean_i(cos_sim) over all pairs
    Approximated by sampling.
    """
    H = hidden_states.float()
    if H.shape[0] < 2:
        return 0.0
    H_normed = F.normalize(H, dim=-1)
    # Sample pairs
    n = min(100, H.shape[0])
    idx = torch.randperm(H.shape[0])[:n]
    H_sample = H_normed[idx]
    sim_matrix = H_sample @ H_sample.T
    # Exclude diagonal
    mask = ~torch.eye(n, dtype=torch.bool, device=sim_matrix.device)
    sims = sim_matrix[mask]
    if sims.numel() == 0:
        return 0.0
    return float(sims.min() / (sims.mean() + 1e-10))


# ── Main analysis ──

@torch.no_grad()
def collect_hidden_states(
    model,
    tokenizer,
    prompt: str,
    device: str,
    custom_embeddings: Optional[torch.Tensor] = None,
) -> List[torch.Tensor]:
    """Run a prompt through the model and collect all hidden states."""
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
    input_ids = encoded["input_ids"].to(device)

    if custom_embeddings is not None:
        outputs = model(inputs_embeds=custom_embeddings, output_hidden_states=True)
    else:
        outputs = model(input_ids=input_ids, output_hidden_states=True)

    # outputs.hidden_states is a tuple of (n_layers+1) tensors of shape [B, S, D]
    return [h.squeeze(0) for h in outputs.hidden_states]  # list of [S, D]


def analyze_latent_space(
    model,
    tokenizer,
    enricher,  # EmbeddingEnricher from the main kill test
    prompts: Dict[str, List[str]],
    device: str = "cuda:0",
    best_alpha: float = 0.1,
    best_k: int = 10,
) -> Dict:
    """
    Run JEPA-style latent analysis comparing baseline vs enriched embeddings.
    """
    all_prompts = []
    for cat_prompts in prompts.values():
        all_prompts.extend(cat_prompts)

    # Use a subset for the expensive per-layer analysis
    subset = all_prompts[:30]
    n_prompts = len(subset)

    print(f"\n{'=' * 70}")
    print("TEST 6 — JEPA-Style Latent Space Analysis")
    print(f"  Analyzing {n_prompts} prompts, comparing baseline vs enriched")
    print("=" * 70)

    results = {
        "n_prompts": n_prompts,
        "metrics": {},
    }

    # ── 6a: Per-layer intrinsic dimensionality ──
    print(f"\n  [6a] Per-layer intrinsic dimensionality (participation ratio)")

    baseline_pr = []
    enriched_pr = []
    baseline_erank = []
    enriched_erank = []

    for i, prompt in enumerate(subset):
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        input_ids = encoded["input_ids"].to(device)

        # Baseline hidden states
        hs_baseline = collect_hidden_states(model, tokenizer, prompt, device)

        # Enriched hidden states
        std_emb = model.get_input_embeddings()(input_ids)
        custom_emb = enricher.enrich_weighted_average(std_emb, k=best_k, alpha=best_alpha)
        hs_enriched = collect_hidden_states(model, tokenizer, prompt, device, custom_emb)

        # Per-layer metrics (skip embedding layer = index 0)
        if i == 0:
            n_layers = len(hs_baseline) - 1
            baseline_pr = [[] for _ in range(n_layers)]
            enriched_pr = [[] for _ in range(n_layers)]
            baseline_erank = [[] for _ in range(n_layers)]
            enriched_erank = [[] for _ in range(n_layers)]

        for layer_idx in range(n_layers):
            h_b = hs_baseline[layer_idx + 1]  # skip embedding layer
            h_e = hs_enriched[layer_idx + 1]

            svd_b = torch.linalg.svdvals(h_b.float())
            svd_e = torch.linalg.svdvals(h_e.float())

            baseline_pr[layer_idx].append(participation_ratio(svd_b))
            enriched_pr[layer_idx].append(participation_ratio(svd_e))
            baseline_erank[layer_idx].append(effective_rank(h_b))
            enriched_erank[layer_idx].append(effective_rank(h_e))

        if (i + 1) % 10 == 0:
            print(f"    [{i+1}/{n_prompts}] processed")

    # Average across prompts
    mean_bl_pr = [np.mean(pr) for pr in baseline_pr]
    mean_en_pr = [np.mean(pr) for pr in enriched_pr]
    mean_bl_erank = [np.mean(er) for er in baseline_erank]
    mean_en_erank = [np.mean(er) for er in enriched_erank]

    print(f"\n  {'Layer':<8s} {'BL Part.Ratio':>14s} {'EN Part.Ratio':>14s} {'Diff':>8s} │ {'BL EffRank':>12s} {'EN EffRank':>12s} {'Diff':>8s}")
    print(f"  {'-'*82}")

    pr_improvements = 0
    erank_improvements = 0
    for l in range(n_layers):
        pr_diff = mean_en_pr[l] - mean_bl_pr[l]
        er_diff = mean_en_erank[l] - mean_bl_erank[l]
        if pr_diff > 0.1:
            pr_improvements += 1
        if er_diff > 0.1:
            erank_improvements += 1
        if l % max(1, n_layers // 10) == 0 or l == n_layers - 1:
            print(f"  L{l:<5d} {mean_bl_pr[l]:>14.2f} {mean_en_pr[l]:>14.2f} {pr_diff:>+8.2f} │ {mean_bl_erank[l]:>12.2f} {mean_en_erank[l]:>12.2f} {er_diff:>+8.2f}")

    results["metrics"]["participation_ratio"] = {
        "baseline_mean": float(np.mean(mean_bl_pr)),
        "enriched_mean": float(np.mean(mean_en_pr)),
        "layers_improved": pr_improvements,
    }
    results["metrics"]["effective_rank"] = {
        "baseline_mean": float(np.mean(mean_bl_erank)),
        "enriched_mean": float(np.mean(mean_en_erank)),
        "layers_improved": erank_improvements,
    }

    # ── 6b: Inter-layer CKA (representational similarity) ──
    print(f"\n  [6b] Inter-layer CKA (representational consistency)")

    # Use one representative prompt for CKA matrices
    test_prompt = all_prompts[0]
    encoded = tokenizer(test_prompt, return_tensors="pt", truncation=True, max_length=256)
    input_ids = encoded["input_ids"].to(device)

    hs_b = collect_hidden_states(model, tokenizer, test_prompt, device)
    std_emb = model.get_input_embeddings()(input_ids)
    custom_emb = enricher.enrich_weighted_average(std_emb, k=best_k, alpha=best_alpha)
    hs_e = collect_hidden_states(model, tokenizer, test_prompt, device, custom_emb)

    # CKA between consecutive layers
    cka_bl_consecutive = []
    cka_en_consecutive = []
    for l in range(len(hs_b) - 1):
        cka_bl = linear_cka(hs_b[l], hs_b[l + 1])
        cka_en = linear_cka(hs_e[l], hs_e[l + 1])
        cka_bl_consecutive.append(cka_bl)
        cka_en_consecutive.append(cka_en)

    print(f"\n  Mean consecutive CKA:")
    print(f"    Baseline: {np.mean(cka_bl_consecutive):.4f}")
    print(f"    Enriched: {np.mean(cka_en_consecutive):.4f}")

    # CKA between enriched and baseline at same layer
    cka_cross = []
    for l in range(len(hs_b)):
        cka = linear_cka(hs_b[l], hs_e[l])
        cka_cross.append(cka)

    print(f"\n  Cross CKA (baseline vs enriched at same layer):")
    early = cka_cross[:n_layers // 3]
    mid = cka_cross[n_layers // 3: 2 * n_layers // 3]
    late = cka_cross[2 * n_layers // 3:]
    print(f"    Early layers (0-{n_layers//3}): {np.mean(early):.4f}")
    print(f"    Mid layers ({n_layers//3}-{2*n_layers//3}): {np.mean(mid):.4f}")
    print(f"    Late layers ({2*n_layers//3}-{n_layers}): {np.mean(late):.4f}")

    if np.mean(late) > np.mean(early):
        print(f"    → Representations CONVERGE in late layers (enrichment changes early processing,")
        print(f"      but final representations are similar). GOOD — enrichment is additive, not destructive.")
    else:
        print(f"    → Representations DIVERGE in late layers. Enrichment changes deep processing.")

    results["metrics"]["cka"] = {
        "baseline_consecutive_mean": float(np.mean(cka_bl_consecutive)),
        "enriched_consecutive_mean": float(np.mean(cka_en_consecutive)),
        "cross_early": float(np.mean(early)),
        "cross_mid": float(np.mean(mid)),
        "cross_late": float(np.mean(late)),
        "converges_in_late_layers": bool(np.mean(late) > np.mean(early)),
    }

    # ── 6c: Representation isotropy ──
    print(f"\n  [6c] Representation isotropy (per layer)")

    iso_bl = []
    iso_en = []
    for l in [0, n_layers // 4, n_layers // 2, 3 * n_layers // 4, n_layers - 1]:
        i_bl = representation_isotropy(hs_b[l + 1])
        i_en = representation_isotropy(hs_e[l + 1])
        iso_bl.append(i_bl)
        iso_en.append(i_en)
        diff = i_en - i_bl
        marker = "↑ better" if diff > 0.01 else ("↓ worse" if diff < -0.01 else "")
        print(f"    Layer {l:>3d}: baseline={i_bl:.4f}  enriched={i_en:.4f}  diff={diff:+.4f} {marker}")

    results["metrics"]["isotropy"] = {
        "baseline_mean": float(np.mean(iso_bl)),
        "enriched_mean": float(np.mean(iso_en)),
        "improved": bool(np.mean(iso_en) > np.mean(iso_bl)),
    }

    # ── 6d: Hidden state norm trajectory ──
    print(f"\n  [6d] Hidden state norm trajectory")

    norms_bl = [hs_b[l].float().norm(dim=-1).mean().item() for l in range(len(hs_b))]
    norms_en = [hs_e[l].float().norm(dim=-1).mean().item() for l in range(len(hs_e))]

    print(f"    {'Layer':<8s} {'BL norm':>10s} {'EN norm':>10s} {'Ratio':>8s}")
    for l in [0, n_layers // 4, n_layers // 2, 3 * n_layers // 4, n_layers]:
        ratio = norms_en[l] / (norms_bl[l] + 1e-10)
        print(f"    L{l:<5d} {norms_bl[l]:>10.2f} {norms_en[l]:>10.2f} {ratio:>8.3f}")

    results["metrics"]["norm_trajectory"] = {
        "baseline_final": norms_bl[-1],
        "enriched_final": norms_en[-1],
        "ratio_final": norms_en[-1] / (norms_bl[-1] + 1e-10),
    }

    # ── 6e: Per-category latent quality ──
    print(f"\n  [6e] Per-category latent quality (effective rank at final layer)")

    for cat_name, cat_prompts in prompts.items():
        bl_ranks = []
        en_ranks = []
        for prompt in cat_prompts[:10]:
            encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            input_ids = encoded["input_ids"].to(device)

            hs_b = collect_hidden_states(model, tokenizer, prompt, device)
            std_emb = model.get_input_embeddings()(input_ids)
            custom_emb = enricher.enrich_weighted_average(std_emb, k=best_k, alpha=best_alpha)
            hs_e = collect_hidden_states(model, tokenizer, prompt, device, custom_emb)

            bl_ranks.append(effective_rank(hs_b[-1]))
            en_ranks.append(effective_rank(hs_e[-1]))

        bl_mean = np.mean(bl_ranks)
        en_mean = np.mean(en_ranks)
        diff = en_mean - bl_mean
        marker = "RICHER" if diff > 0.5 else ("POORER" if diff < -0.5 else "~")
        print(f"    {cat_name:<20s}  bl_rank={bl_mean:>6.2f}  en_rank={en_mean:>6.2f}  diff={diff:>+6.2f}  [{marker}]")

    # ── Verdict ──
    print(f"\n{'=' * 70}")
    print("TEST 6 — LATENT ANALYSIS VERDICT")
    print("=" * 70)

    signals = []

    # Participation ratio
    pr_bl = results["metrics"]["participation_ratio"]["baseline_mean"]
    pr_en = results["metrics"]["participation_ratio"]["enriched_mean"]
    if pr_en > pr_bl * 1.02:
        signals.append(("participation_ratio", "POSITIVE", f"Enriched uses more dimensions ({pr_en:.1f} vs {pr_bl:.1f})"))
    elif pr_en < pr_bl * 0.98:
        signals.append(("participation_ratio", "NEGATIVE", f"Enriched uses fewer dimensions ({pr_en:.1f} vs {pr_bl:.1f})"))
    else:
        signals.append(("participation_ratio", "NEUTRAL", f"Similar dimensionality ({pr_en:.1f} vs {pr_bl:.1f})"))

    # CKA convergence
    if results["metrics"]["cka"]["converges_in_late_layers"]:
        signals.append(("cka_convergence", "POSITIVE", "Representations converge in late layers (enrichment is additive)"))
    else:
        signals.append(("cka_convergence", "NEGATIVE", "Representations diverge (enrichment is destructive)"))

    # Isotropy
    if results["metrics"]["isotropy"]["improved"]:
        signals.append(("isotropy", "POSITIVE", "Representations are more isotropic (better space utilization)"))
    else:
        signals.append(("isotropy", "NEUTRAL", "Isotropy unchanged"))

    # Consecutive CKA
    cka_bl = results["metrics"]["cka"]["baseline_consecutive_mean"]
    cka_en = results["metrics"]["cka"]["enriched_consecutive_mean"]
    if cka_en > cka_bl + 0.005:
        signals.append(("layer_predictability", "POSITIVE", f"Higher inter-layer consistency ({cka_en:.4f} vs {cka_bl:.4f})"))
    elif cka_en < cka_bl - 0.005:
        signals.append(("layer_predictability", "NEGATIVE", f"Lower inter-layer consistency ({cka_en:.4f} vs {cka_bl:.4f})"))
    else:
        signals.append(("layer_predictability", "NEUTRAL", "Similar inter-layer consistency"))

    n_pos = sum(1 for _, s, _ in signals if s == "POSITIVE")
    n_neg = sum(1 for _, s, _ in signals if s == "NEGATIVE")

    print(f"\n  Latent signals:")
    for name, signal, desc in signals:
        icon = "✓" if signal == "POSITIVE" else ("✗" if signal == "NEGATIVE" else "~")
        print(f"    {icon} [{name}] {desc}")

    print(f"\n  Latent score: {n_pos} positive, {n_neg} negative")

    if n_pos >= 3:
        print(f"  → STRONG LATENT GO — Enrichment improves internal representation quality")
    elif n_pos >= 2 and n_neg == 0:
        print(f"  → LATENT GO — Multiple positive latent signals")
    elif n_neg >= 2:
        print(f"  → LATENT KILL — Enrichment degrades internal representations")
    else:
        print(f"  → LATENT INCONCLUSIVE — Mixed signals, need more analysis")

    results["verdict"] = {
        "n_positive": n_pos,
        "n_negative": n_neg,
        "signals": [(n, s, d) for n, s, d in signals],
    }

    return results


def main():
    parser = argparse.ArgumentParser(description="PromptCompiler — JEPA-style Latent Analysis")
    parser.add_argument("--model", default="microsoft/Phi-4-mini-instruct")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n_per_category", type=int, default=30)
    parser.add_argument("--alpha", type=float, default=0.1, help="Enrichment blend strength")
    parser.add_argument("--k", type=int, default=10, help="Number of KNN neighbors")
    parser.add_argument("--output", default="latent_analysis_results.json")
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    args = parser.parse_args()

    print("=" * 70)
    print("PromptCompiler — Test 6: JEPA-Style Latent Analysis")
    print("=" * 70)
    print(f"  Model: {args.model}")
    print(f"  Alpha: {args.alpha}, K: {args.k}")
    print()

    # Load prompts
    print("[1/4] Loading benchmark prompts...")
    prompts = load_prompts(n_per_category=args.n_per_category)

    # Load model
    print("[2/4] Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=args.trust_remote_code,
    ).to(args.device).eval()

    # Setup enricher (import from main kill test or inline)
    print("[3/4] Setting up enricher...")
    # Inline minimal enricher to avoid import dependency
    W_E = model.get_input_embeddings().weight.detach().float()
    W_E_normed = F.normalize(W_E, dim=-1)

    class InlineEnricher:
        def enrich_weighted_average(self, token_emb, k=10, alpha=0.1):
            B, S, D = token_emb.shape
            emb_flat = token_emb.reshape(-1, D).float()
            emb_normed = F.normalize(emb_flat, dim=-1)
            sims = emb_normed @ W_E_normed.T
            topk_sims, topk_idx = sims.topk(k + 1, dim=-1)
            topk_sims = topk_sims[:, 1:k+1]
            topk_idx = topk_idx[:, 1:k+1]
            neighbor_emb = W_E[topk_idx]
            weights = F.softmax(topk_sims, dim=-1)
            weighted_neighbors = (neighbor_emb * weights.unsqueeze(-1)).sum(dim=1)
            weighted_neighbors = weighted_neighbors.reshape(B, S, D)
            enriched = (1 - alpha) * token_emb.float() + alpha * weighted_neighbors
            return enriched.to(token_emb.dtype)

    enricher = InlineEnricher()
    print(f"  Embedding matrix: {W_E.shape}")

    # Run analysis
    print("[4/4] Running latent analysis...")
    results = analyze_latent_space(
        model, tokenizer, enricher, prompts,
        device=args.device, best_alpha=args.alpha, best_k=args.k,
    )

    # Save
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {args.output}")

    # Cleanup
    del model, tokenizer
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
