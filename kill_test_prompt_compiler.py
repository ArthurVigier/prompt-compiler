"""
PromptCompiler — Kill Test
==============================
Test whether enriching token embeddings with the model's internal
knowledge (nearest neighbors in W_E) improves output quality.

Uses established HuggingFace benchmark datasets:
  - ARC-Challenge (allenai/ai2_arc): science reasoning
  - HellaSwag (Rowan/hellaswag): commonsense completion
  - MMLU (cais/mmlu): multitask knowledge
  - WinoGrande (allenai/winogrande): coreference
  - GSM8K (openai/gsm8k): math word problems
  - TruthfulQA (truthfulqa/truthful_qa): tricky factual questions
  - CommonsenseQA (tau/commonsense_qa): commonsense reasoning
  - PIQA (ybisk/piqa): physical intuition

Kill criteria:
  - If enriched embeddings IMPROVE perplexity → GO
  - If enriched embeddings DEGRADE perplexity by >10% → KILL
  - If neutral (±5%) → needs more sophisticated fusion, MAYBE

Usage:
    pip install datasets --break-system-packages
    python kill_test_prompt_compiler.py --model microsoft/Phi-4-mini-instruct --n_per_category 50
    # Or: python kill_test_prompt_compiler.py --model meta-llama/Llama-3.1-8B-Instruct --n_per_category 50

Requires: torch, transformers, numpy, datasets, scikit-learn (optional)
"""

import argparse
import gc
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ── Benchmark prompt loaders from HuggingFace datasets ──

def load_benchmark_prompts(n_per_category: int = 50) -> Dict[str, List[str]]:
    """
    Load prompts from established HuggingFace benchmark datasets.
    Returns a dict of {category_name: [prompts...]}.
    
    Datasets used:
      - ARC-Challenge (ai2_arc): grade-school science reasoning
      - HellaSwag (Rowan/hellaswag): commonsense completion
      - MMLU (cais/mmlu): multitask knowledge (diverse subjects)
      - WinoGrande (allenai/winogrande): coreference / commonsense
      - GSM8K (openai/gsm8k): grade school math word problems
      - TruthfulQA (truthfulqa/truthful_qa): tricky factual questions
    """
    from datasets import load_dataset

    prompts = {}
    n = n_per_category

    # 1. ARC-Challenge — science reasoning
    print("  Loading ARC-Challenge...")
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test", trust_remote_code=True)
        ds = ds.shuffle(seed=42).select(range(min(n, len(ds))))
        prompts["arc_challenge"] = [row["question"] for row in ds]
        print(f"    Loaded {len(prompts['arc_challenge'])} prompts")
    except Exception as e:
        print(f"    Failed: {e}")

    # 2. HellaSwag — commonsense sentence completion
    print("  Loading HellaSwag...")
    try:
        ds = load_dataset("Rowan/hellaswag", split="validation", trust_remote_code=True)
        ds = ds.shuffle(seed=42).select(range(min(n, len(ds))))
        prompts["hellaswag"] = [row["ctx"] for row in ds]
        print(f"    Loaded {len(prompts['hellaswag'])} prompts")
    except Exception as e:
        print(f"    Failed: {e}")

    # 3. MMLU — multitask knowledge (sample across subjects)
    print("  Loading MMLU...")
    try:
        ds = load_dataset("cais/mmlu", "all", split="test", trust_remote_code=True)
        ds = ds.shuffle(seed=42).select(range(min(n, len(ds))))
        prompts["mmlu"] = [row["question"] for row in ds]
        print(f"    Loaded {len(prompts['mmlu'])} prompts")
    except Exception as e:
        print(f"    Failed: {e}")

    # 4. WinoGrande — commonsense coreference
    print("  Loading WinoGrande...")
    try:
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation", trust_remote_code=True)
        ds = ds.shuffle(seed=42).select(range(min(n, len(ds))))
        prompts["winogrande"] = [row["sentence"] for row in ds]
        print(f"    Loaded {len(prompts['winogrande'])} prompts")
    except Exception as e:
        print(f"    Failed: {e}")

    # 5. GSM8K — math word problems
    print("  Loading GSM8K...")
    try:
        ds = load_dataset("openai/gsm8k", "main", split="test", trust_remote_code=True)
        ds = ds.shuffle(seed=42).select(range(min(n, len(ds))))
        prompts["gsm8k"] = [row["question"] for row in ds]
        print(f"    Loaded {len(prompts['gsm8k'])} prompts")
    except Exception as e:
        print(f"    Failed: {e}")

    # 6. TruthfulQA — tricky factual questions
    print("  Loading TruthfulQA...")
    try:
        ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation", trust_remote_code=True)
        ds = ds.shuffle(seed=42).select(range(min(n, len(ds))))
        prompts["truthfulqa"] = [row["question"] for row in ds]
        print(f"    Loaded {len(prompts['truthfulqa'])} prompts")
    except Exception as e:
        print(f"    Failed: {e}")

    # 7. CommonsenseQA — commonsense reasoning
    print("  Loading CommonsenseQA...")
    try:
        ds = load_dataset("tau/commonsense_qa", split="validation", trust_remote_code=True)
        ds = ds.shuffle(seed=42).select(range(min(n, len(ds))))
        prompts["commonsenseqa"] = [row["question"] for row in ds]
        print(f"    Loaded {len(prompts['commonsenseqa'])} prompts")
    except Exception as e:
        print(f"    Failed: {e}")

    # 8. PIQA — physical intuition
    print("  Loading PIQA...")
    try:
        ds = load_dataset("ybisk/piqa", split="validation", trust_remote_code=True)
        ds = ds.shuffle(seed=42).select(range(min(n, len(ds))))
        prompts["piqa"] = [row["goal"] for row in ds]
        print(f"    Loaded {len(prompts['piqa'])} prompts")
    except Exception as e:
        print(f"    Failed: {e}")

    total = sum(len(v) for v in prompts.values())
    print(f"\n  Total: {total} prompts across {len(prompts)} benchmarks")

    if total == 0:
        print("  WARNING: No benchmarks loaded! Falling back to builtin prompts.")
        prompts = _fallback_prompts()

    return prompts


def _fallback_prompts() -> Dict[str, List[str]]:
    """Minimal fallback if HuggingFace datasets fail to load."""
    return {
        "fallback_math": [
            "If a train travels at 60 mph for 3 hours, the total distance is",
            "What is 15 + 27?",
            "Solve for x: 2x + 5 = 17",
            "A farmer has 3 fields producing 100, 120, and 110 tons. What is the total?",
            "What is the square root of 144?",
        ],
        "fallback_knowledge": [
            "Albert Einstein is famous for developing the theory of",
            "The mitochondria is often called the powerhouse of",
            "Photosynthesis converts sunlight into",
            "The French Revolution began in",
            "DNA stands for deoxyribonucleic",
        ],
        "fallback_reasoning": [
            "The reason the sky appears blue is because",
            "If all cats are animals and all animals breathe, then all cats",
            "Mercury is both a planet and a",
            "Bank can refer to a financial institution or the side of a",
            "When you mix red and blue paint, you get",
        ],
    }


# Global: loaded once, used by all tests
TEST_PROMPTS: Dict[str, List[str]] = {}


# ── Embedding enrichment strategies ──

class EmbeddingEnricher:
    """
    Enriches token embeddings by blending them with the model's
    internal knowledge (nearest neighbors in the embedding matrix).
    """

    def __init__(self, model, device="cuda:0"):
        self.model = model
        self.device = device

        # Extract the embedding matrix W_E
        self.W_E = model.get_input_embeddings().weight.detach().float()  # [vocab_size, d_model]
        self.vocab_size, self.d_model = self.W_E.shape

        # Precompute normalized embeddings for fast KNN
        self.W_E_normed = F.normalize(self.W_E, dim=-1)  # [vocab_size, d_model]

        print(f"[Enricher] Embedding matrix: {self.W_E.shape}")
        print(f"[Enricher] Ready.")

    @torch.no_grad()
    def find_knn(self, token_embeddings: torch.Tensor, k: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Find K nearest neighbors in W_E for each token embedding.
        
        Args:
            token_embeddings: [batch, seq_len, d_model]
            k: number of neighbors
            
        Returns:
            neighbor_embeddings: [batch, seq_len, k, d_model]
            similarities: [batch, seq_len, k]
        """
        B, S, D = token_embeddings.shape
        emb_flat = token_embeddings.reshape(-1, D).float()  # [B*S, D]
        emb_normed = F.normalize(emb_flat, dim=-1)

        # Cosine similarity with all vocabulary embeddings
        sims = emb_normed @ self.W_E_normed.T  # [B*S, vocab_size]

        # Top-K (exclude the token itself by taking k+1 and dropping the first)
        topk_sims, topk_indices = sims.topk(k + 1, dim=-1)

        # Often the token itself is the top match — shift if needed
        # We keep k+1 and take the last k to be safe
        topk_sims = topk_sims[:, 1:k+1]      # [B*S, k]
        topk_indices = topk_indices[:, 1:k+1]  # [B*S, k]

        # Gather neighbor embeddings
        neighbor_emb = self.W_E[topk_indices]  # [B*S, k, d_model]

        # Reshape back
        neighbor_emb = neighbor_emb.reshape(B, S, k, D)
        topk_sims = topk_sims.reshape(B, S, k)

        return neighbor_emb, topk_sims

    def enrich_weighted_average(
        self,
        token_embeddings: torch.Tensor,
        k: int = 10,
        alpha: float = 0.1,
    ) -> torch.Tensor:
        """
        Strategy 1: Weighted average blending.
        E' = (1 - alpha) * E + alpha * weighted_mean(neighbors)
        
        Simple, differentiable, preserves most of the original signal.
        """
        neighbor_emb, sims = self.find_knn(token_embeddings, k)
        # Weight neighbors by their similarity
        weights = F.softmax(sims, dim=-1)  # [B, S, k]
        weighted_neighbors = (neighbor_emb * weights.unsqueeze(-1)).sum(dim=2)  # [B, S, D]

        enriched = (1 - alpha) * token_embeddings.float() + alpha * weighted_neighbors
        return enriched.to(token_embeddings.dtype)

    def enrich_residual_gate(
        self,
        token_embeddings: torch.Tensor,
        k: int = 10,
        gate_temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Strategy 2: Learned-style gate (simulated with similarity-based gating).
        For each token, the gate opens proportionally to how much
        the neighbors are "relevant" (high similarity = the model already
        knows about this concept → enrich more).
        
        gate = mean_similarity(token, neighbors)
        E' = E + gate * (mean_neighbors - E)
        """
        neighbor_emb, sims = self.find_knn(token_embeddings, k)
        
        # Gate: how much does the model "know" about this token?
        # High mean similarity = model has rich representations nearby
        gate = sims.mean(dim=-1, keepdim=True)  # [B, S, 1]
        gate = torch.sigmoid((gate - gate.mean()) / (gate.std() + 1e-6) * gate_temperature)
        
        # Mean neighbor
        mean_neighbor = neighbor_emb.mean(dim=2)  # [B, S, D]
        
        # Enrich: move toward the centroid of the knowledge cluster
        enriched = token_embeddings.float() + gate * (mean_neighbor - token_embeddings.float())
        return enriched.to(token_embeddings.dtype)

    def enrich_subspace_projection(
        self,
        token_embeddings: torch.Tensor,
        k: int = 20,
        n_components: int = 5,
    ) -> torch.Tensor:
        """
        Strategy 3: Project onto the principal subspace of neighbors.
        For each token, compute PCA of its K nearest neighbors,
        then project the token onto this subspace.
        
        This "cleans" the embedding by removing noise dimensions
        and keeping only the directions that the model's vocabulary
        considers important for this semantic region.
        """
        neighbor_emb, sims = self.find_knn(token_embeddings, k)
        B, S, K, D = neighbor_emb.shape
        
        enriched_list = []
        for b in range(B):
            seq_enriched = []
            for s in range(S):
                neighbors = neighbor_emb[b, s]  # [K, D]
                # Center
                mean = neighbors.mean(dim=0, keepdim=True)
                centered = neighbors - mean
                # PCA via SVD
                try:
                    U, S_vals, Vt = torch.linalg.svd(centered, full_matrices=False)
                    # Keep top n_components directions
                    V_sub = Vt[:n_components].T  # [D, n_components]
                    # Project original token onto this subspace
                    token = token_embeddings[b, s].float()  # [D]
                    projected = V_sub @ (V_sub.T @ (token - mean.squeeze()))
                    # Blend: keep original + add subspace-aligned component
                    enriched_token = token + 0.1 * projected
                    seq_enriched.append(enriched_token)
                except Exception:
                    seq_enriched.append(token_embeddings[b, s].float())
            enriched_list.append(torch.stack(seq_enriched))
        
        enriched = torch.stack(enriched_list)
        return enriched.to(token_embeddings.dtype)


# ── Evaluation ──

@torch.no_grad()
def compute_perplexity_with_embeddings(
    model,
    input_ids: torch.Tensor,
    custom_embeddings: Optional[torch.Tensor] = None,
) -> float:
    """
    Compute perplexity using either standard or custom embeddings.
    
    If custom_embeddings is provided, we bypass the model's embedding layer
    and feed the custom embeddings directly.
    """
    if custom_embeddings is not None:
        # Use inputs_embeds instead of input_ids
        outputs = model(inputs_embeds=custom_embeddings, labels=input_ids)
    else:
        outputs = model(input_ids=input_ids, labels=input_ids)

    return outputs.loss.item()


@torch.no_grad()
def compute_logit_entropy(
    model,
    input_ids: torch.Tensor,
    custom_embeddings: Optional[torch.Tensor] = None,
) -> float:
    """
    Compute mean entropy of output logit distribution.
    Lower entropy = model is more confident = better understanding.
    """
    if custom_embeddings is not None:
        outputs = model(inputs_embeds=custom_embeddings)
    else:
        outputs = model(input_ids=input_ids)

    logits = outputs.logits  # [B, S, vocab]
    probs = F.softmax(logits, dim=-1)
    entropy = -(probs * (probs + 1e-10).log()).sum(dim=-1)  # [B, S]
    return entropy.mean().item()


@torch.no_grad()
def compute_layer_similarity_drop(
    model,
    input_ids: torch.Tensor,
    custom_embeddings: Optional[torch.Tensor] = None,
) -> List[float]:
    """
    Measure how much each layer changes the representation.
    If enrichment is working, early layers should change less
    (they don't need to "parse" as much).
    
    Returns cosine similarity between input and output for each layer.
    """
    if custom_embeddings is not None:
        outputs = model(inputs_embeds=custom_embeddings, output_hidden_states=True)
    else:
        outputs = model(input_ids=input_ids, output_hidden_states=True)

    hidden_states = outputs.hidden_states  # tuple of [B, S, D]
    
    similarities = []
    for i in range(1, len(hidden_states)):
        prev = hidden_states[i - 1].float().mean(dim=1)  # [B, D]
        curr = hidden_states[i].float().mean(dim=1)
        sim = F.cosine_similarity(prev, curr, dim=-1).mean().item()
        similarities.append(sim)

    return similarities


# ── Main test runner ──

def run_kill_test(model, tokenizer, enricher, device="cuda:0"):
    """Run the complete kill test battery."""
    
    results = {
        "model": model.config._name_or_path if hasattr(model.config, '_name_or_path') else "unknown",
        "tests": {},
    }

    all_prompts = []
    all_categories = []
    for cat, prompts in TEST_PROMPTS.items():
        all_prompts.extend(prompts)
        all_categories.extend([cat] * len(prompts))

    # ── Test 1: Perplexity comparison ──
    print(f"\n{'=' * 70}")
    print("TEST 1 — Perplexity Comparison")
    print("=" * 70)

    strategies = {
        "baseline": None,
        "knn_alpha0.05_k5": lambda e: enricher.enrich_weighted_average(e, k=5, alpha=0.05),
        "knn_alpha0.1_k10": lambda e: enricher.enrich_weighted_average(e, k=10, alpha=0.1),
        "knn_alpha0.2_k10": lambda e: enricher.enrich_weighted_average(e, k=10, alpha=0.2),
        "knn_alpha0.3_k20": lambda e: enricher.enrich_weighted_average(e, k=20, alpha=0.3),
        "gate_k10": lambda e: enricher.enrich_residual_gate(e, k=10),
        "subspace_k20_c5": lambda e: enricher.enrich_subspace_projection(e, k=20, n_components=5),
    }

    ppl_results = {}
    for strat_name, enrich_fn in strategies.items():
        losses = []
        for prompt in all_prompts:
            encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            input_ids = encoded["input_ids"].to(device)

            if input_ids.shape[1] < 2:
                continue

            if enrich_fn is not None:
                # Get standard embeddings
                std_emb = model.get_input_embeddings()(input_ids)
                custom_emb = enrich_fn(std_emb)
                loss = compute_perplexity_with_embeddings(model, input_ids, custom_emb)
            else:
                loss = compute_perplexity_with_embeddings(model, input_ids)

            losses.append(loss)

        mean_loss = np.mean(losses)
        ppl = float(np.exp(mean_loss))
        ppl_results[strat_name] = {"mean_loss": float(mean_loss), "perplexity": ppl}

    # Print results
    baseline_ppl = ppl_results["baseline"]["perplexity"]
    print(f"\n  {'Strategy':<30s} {'Perplexity':>12s} {'vs Baseline':>12s}")
    print(f"  {'-'*54}")
    for name, res in ppl_results.items():
        diff = (res["perplexity"] - baseline_ppl) / baseline_ppl * 100
        marker = "***" if diff < -1 else ("!!" if diff > 10 else "")
        print(f"  {name:<30s} {res['perplexity']:>12.2f} {diff:>+11.1f}% {marker}")

    results["tests"]["perplexity"] = ppl_results

    # ── Test 2: Per-category analysis ──
    print(f"\n{'=' * 70}")
    print("TEST 2 — Per-Category Analysis (best enrichment vs baseline)")
    print("=" * 70)

    # Find best strategy from Test 1
    best_strat = min(
        [(k, v) for k, v in ppl_results.items() if k != "baseline"],
        key=lambda x: x[1]["perplexity"]
    )
    best_name, _ = best_strat
    best_fn = strategies[best_name]
    print(f"  Best strategy: {best_name}")

    cat_results = {}
    for cat, prompts in TEST_PROMPTS.items():
        baseline_losses = []
        enriched_losses = []

        for prompt in prompts:
            encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            input_ids = encoded["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue

            # Baseline
            bl = compute_perplexity_with_embeddings(model, input_ids)
            baseline_losses.append(bl)

            # Enriched
            std_emb = model.get_input_embeddings()(input_ids)
            custom_emb = best_fn(std_emb)
            el = compute_perplexity_with_embeddings(model, input_ids, custom_emb)
            enriched_losses.append(el)

        bl_ppl = float(np.exp(np.mean(baseline_losses)))
        en_ppl = float(np.exp(np.mean(enriched_losses)))
        diff = (en_ppl - bl_ppl) / bl_ppl * 100

        cat_results[cat] = {"baseline_ppl": bl_ppl, "enriched_ppl": en_ppl, "diff_pct": diff}
        marker = "BETTER" if diff < -1 else ("WORSE" if diff > 5 else "NEUTRAL")
        print(f"  {cat:<20s}  baseline={bl_ppl:>8.2f}  enriched={en_ppl:>8.2f}  ({diff:>+.1f}%) [{marker}]")

    results["tests"]["per_category"] = cat_results

    # ── Test 3: Confidence (entropy) analysis ──
    print(f"\n{'=' * 70}")
    print("TEST 3 — Output Confidence (Entropy)")
    print("=" * 70)

    entropy_results = {}
    for strat_name in ["baseline", best_name]:
        enrich_fn = strategies[strat_name]
        entropies = []
        for prompt in all_prompts[:15]:  # subset for speed
            encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            input_ids = encoded["input_ids"].to(device)

            if enrich_fn is not None:
                std_emb = model.get_input_embeddings()(input_ids)
                custom_emb = enrich_fn(std_emb)
                ent = compute_logit_entropy(model, input_ids, custom_emb)
            else:
                ent = compute_logit_entropy(model, input_ids)

            entropies.append(ent)

        mean_ent = float(np.mean(entropies))
        entropy_results[strat_name] = mean_ent
        print(f"  {strat_name:<30s}  mean_entropy={mean_ent:.4f}")

    if entropy_results[best_name] < entropy_results["baseline"]:
        print(f"  → Enrichment INCREASES confidence (lower entropy). Good signal.")
    else:
        print(f"  → Enrichment DECREASES confidence (higher entropy). Bad signal.")

    results["tests"]["entropy"] = entropy_results

    # ── Test 4: Layer activity analysis ──
    print(f"\n{'=' * 70}")
    print("TEST 4 — Layer Activity (does enrichment make early layers redundant?)")
    print("=" * 70)

    prompt = "The theory of general relativity describes gravity as the curvature of"
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
    input_ids = encoded["input_ids"].to(device)

    # Baseline layer similarities
    baseline_sims = compute_layer_similarity_drop(model, input_ids)

    # Enriched
    std_emb = model.get_input_embeddings()(input_ids)
    custom_emb = best_fn(std_emb)
    enriched_sims = compute_layer_similarity_drop(model, input_ids, custom_emb)

    print(f"\n  {'Layer':<10s} {'Baseline cos_sim':>18s} {'Enriched cos_sim':>18s} {'Diff':>8s}")
    print(f"  {'-'*56}")

    early_diff_sum = 0
    late_diff_sum = 0
    n_layers = len(baseline_sims)

    for i, (bs, es) in enumerate(zip(baseline_sims, enriched_sims)):
        diff = es - bs
        marker = "← more redundant" if diff > 0.005 else ""
        print(f"  Layer {i:<4d} {bs:>18.4f} {es:>18.4f} {diff:>+8.4f} {marker}")
        if i < n_layers // 3:
            early_diff_sum += diff
        else:
            late_diff_sum += diff

    results["tests"]["layer_activity"] = {
        "baseline_sims": baseline_sims,
        "enriched_sims": enriched_sims,
        "early_layers_more_redundant": early_diff_sum > 0,
        "early_diff_sum": float(early_diff_sum),
        "late_diff_sum": float(late_diff_sum),
    }

    if early_diff_sum > 0:
        print(f"\n  → Early layers become MORE redundant with enrichment (diff_sum={early_diff_sum:.4f})")
        print(f"    This means enrichment does part of the early layers' work. GOOD.")
    else:
        print(f"\n  → Early layers are NOT more redundant (diff_sum={early_diff_sum:.4f})")
        print(f"    Enrichment doesn't substitute for early layer computation.")

    # ── Test 5: Alpha sweep ──
    print(f"\n{'=' * 70}")
    print("TEST 5 — Alpha Sweep (finding optimal blend strength)")
    print("=" * 70)

    alphas = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
    alpha_results = {}

    for alpha in alphas:
        losses = []
        for prompt in all_prompts[:15]:  # subset
            encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            input_ids = encoded["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue

            if alpha == 0.0:
                loss = compute_perplexity_with_embeddings(model, input_ids)
            else:
                std_emb = model.get_input_embeddings()(input_ids)
                custom_emb = enricher.enrich_weighted_average(std_emb, k=10, alpha=alpha)
                loss = compute_perplexity_with_embeddings(model, input_ids, custom_emb)
            losses.append(loss)

        ppl = float(np.exp(np.mean(losses)))
        diff = (ppl - ppl_results["baseline"]["perplexity"]) / ppl_results["baseline"]["perplexity"] * 100
        alpha_results[alpha] = {"perplexity": ppl, "diff_pct": diff}
        bar = "█" * max(0, int(50 - diff))
        print(f"  alpha={alpha:<5.2f}  ppl={ppl:>8.2f}  ({diff:>+6.1f}%)  {bar}")

    results["tests"]["alpha_sweep"] = {str(k): v for k, v in alpha_results.items()}

    # Find optimal alpha
    best_alpha = min(alpha_results.items(), key=lambda x: x[1]["perplexity"])
    print(f"\n  Optimal alpha: {best_alpha[0]} (ppl={best_alpha[1]['perplexity']:.2f})")

    return results


def print_verdict(results: dict):
    """Print final GO/KILL verdict."""
    print(f"\n{'=' * 70}")
    print("FINAL VERDICT")
    print("=" * 70)

    ppl = results["tests"]["perplexity"]
    baseline_ppl = ppl["baseline"]["perplexity"]

    # Find best non-baseline
    best = min(
        [(k, v) for k, v in ppl.items() if k != "baseline"],
        key=lambda x: x[1]["perplexity"]
    )
    best_name, best_res = best
    diff = (best_res["perplexity"] - baseline_ppl) / baseline_ppl * 100

    entropy = results["tests"].get("entropy", {})
    layers = results["tests"].get("layer_activity", {})

    print(f"\n  Best enrichment strategy: {best_name}")
    print(f"  Perplexity: {baseline_ppl:.2f} → {best_res['perplexity']:.2f} ({diff:+.1f}%)")

    signals = []
    if diff < -1:
        signals.append(("perplexity", "POSITIVE", f"Enrichment improves perplexity by {abs(diff):.1f}%"))
    elif diff > 10:
        signals.append(("perplexity", "NEGATIVE", f"Enrichment degrades perplexity by {diff:.1f}%"))
    else:
        signals.append(("perplexity", "NEUTRAL", f"Enrichment has minimal effect ({diff:+.1f}%)"))

    if entropy:
        bl_ent = entropy.get("baseline", 0)
        en_ent = entropy.get(best_name, bl_ent)
        if en_ent < bl_ent * 0.95:
            signals.append(("entropy", "POSITIVE", "Model is more confident with enrichment"))
        elif en_ent > bl_ent * 1.05:
            signals.append(("entropy", "NEGATIVE", "Model is less confident with enrichment"))

    if layers:
        if layers.get("early_layers_more_redundant", False):
            signals.append(("layers", "POSITIVE", "Early layers become more redundant (enrichment substitutes parsing)"))
        else:
            signals.append(("layers", "NEUTRAL", "Layer activity pattern unchanged"))

    print(f"\n  Signals:")
    n_positive = 0
    n_negative = 0
    for name, signal, desc in signals:
        icon = "✓" if signal == "POSITIVE" else ("✗" if signal == "NEGATIVE" else "~")
        print(f"    {icon} [{name}] {desc}")
        if signal == "POSITIVE":
            n_positive += 1
        elif signal == "NEGATIVE":
            n_negative += 1

    print(f"\n  Score: {n_positive} positive, {n_negative} negative")

    if n_positive >= 2 and n_negative == 0:
        print(f"\n  VERDICT: STRONG GO")
        print(f"  Multiple signals confirm enrichment helps. Build the full system.")
    elif n_positive >= 1 and n_negative == 0:
        print(f"\n  VERDICT: GO (with refinement)")
        print(f"  Promising signal. Try more sophisticated fusion (cross-attention, learned gate).")
    elif diff < -0.5:
        print(f"\n  VERDICT: WEAK GO")
        print(f"  Small improvement. Worth exploring with better fusion strategies.")
    elif diff > 10:
        print(f"\n  VERDICT: KILL")
        print(f"  Enrichment destroys information. The naive approach doesn't work.")
        print(f"  Consider: learned projection, or enrichment only in specific layers.")
    else:
        print(f"\n  VERDICT: INCONCLUSIVE")
        print(f"  Need more sophisticated enrichment (cross-attention, learned projector).")
        print(f"  The concept isn't dead but naive blending isn't enough.")


def main():
    parser = argparse.ArgumentParser(description="PromptCompiler Kill Test")
    parser.add_argument("--model", default="microsoft/Phi-4-mini-instruct")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="prompt_compiler_results.json")
    parser.add_argument("--n_per_category", type=int, default=50,
                        help="Number of prompts per benchmark category")
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    args = parser.parse_args()

    print("=" * 70)
    print("PromptCompiler — Kill Test")
    print("=" * 70)
    print(f"  Model: {args.model}")
    print(f"  Device: {args.device}")
    print(f"  Prompts per category: {args.n_per_category}")
    print()

    # Load benchmark prompts from HuggingFace
    global TEST_PROMPTS
    print("[1/4] Loading benchmark prompts from HuggingFace...")
    TEST_PROMPTS = load_benchmark_prompts(n_per_category=args.n_per_category)

    # Load model
    print("[2/4] Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=args.trust_remote_code,
    ).to(args.device).eval()

    # Setup enricher
    print("[3/4] Setting up embedding enricher...")
    enricher = EmbeddingEnricher(model, device=args.device)

    # Run tests
    print("[4/4] Running kill test battery...")
    results = run_kill_test(model, tokenizer, enricher, device=args.device)

    # Save
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {args.output}")

    # Verdict
    print_verdict(results)

    # Cleanup
    del model, tokenizer, enricher
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
