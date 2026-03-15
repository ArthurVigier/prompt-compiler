# PromptCompiler

**Knowledge-Aware Embedding Enrichment for LLMs — A Negative Result**

> *Can we improve LLM performance at inference time by enriching token embeddings with KNN neighbors from the model's own vocabulary matrix W_E, without any training?*
>
> **Short answer: no.** The approach produces a small perplexity improvement on smaller models (8B) but degrades internal geometry. On larger models (14B), the effect vanishes entirely. This repository documents the full experimental trajectory, including the kill tests that led to this conclusion.

---

## The Idea

PromptCompiler proposed a zero-training embedding enrichment pipeline:

1. For each input token, find its K nearest neighbors in the model's embedding matrix W_E (cosine similarity)
2. Blend the token's embedding with a weighted average of its neighbors: `E' = (1-α)E + α·Σ(w_i · e_i)`
3. Feed the enriched embeddings into the model instead of the originals

The hypothesis was that this would inject the model's internal knowledge at the embedding level, improving performance on reasoning tasks by providing richer initial representations — essentially letting the model "see" semantically related concepts from the start.

Three fusion strategies were tested:
- **Weighted average**: `E' = (1-α)E + α·weighted_mean(KNN)`
- **Residual gate**: learned gate based on mean similarity
- **Subspace projection**: PCA of KNN neighbors → project onto principal subspace

## What We Found

### Phase 1: Surface Metrics (Tests 1–5)

| Metric | Hermes-3 8B (α=0.3, k=20) | Hermes-4 14B (α=0.1, k=10) |
|---|---|---|
| Best strategy | knn_alpha0.3_k20 | subspace_k20_c5 |
| Perplexity Δ | **-1.3%** | -0.1% (flat) |
| Alpha sweep best | α=0.3 (-30.5% on subset) | α=0.0 (baseline wins) |
| ARC-Challenge | **-14.5%** | -0.1% |
| HellaSwag | +9.2% (worse) | -0.2% |
| Entropy | ✗ increases | ✓ decreases |

**Initial interpretation**: enrichment helps reasoning (ARC, CommonsenseQA) but hurts fluency (HellaSwag) on smaller models. Larger models already internalize the neighborhood — the enrichment is redundant.

### Phase 2: Passive Latent Analysis (Test 6, JEPA-style)

On Hermes-4 14B, despite flat perplexity:
- CKA cross-layer ≈ 1.0 → enrichment is additive, not destructive
- Isotropy improved +0.013 at layers 10–20
- Representations converge in late layers

This suggested the enrichment might improve internal geometry even when surface metrics don't move. We designed deeper tests to verify.

### Phase 3: Deep JEPA Analysis (Tests 7a–7h) — The Kill

| Test | Hermes-3 8B | Hermes-4 14B |
|---|---|---|
| **7a Latent Predictability** | ✗ ΔR² = -0.14 | ~ ΔR² = -0.002 |
| 7b Energy Landscape | ✓ flatter (early layers) | ~ neutral |
| 7c Manifold Curvature | ~ neutral | ~ slightly smoother |
| 7d Information Bottleneck | ~ same compression point | ~ same |
| **7e Â Direction Projection** | ✗ diffuse (no structure) | ✗ diffuse |
| 7f Interpolation Smoothness | ✓ +0.05 | ✓ +0.02 |
| 7g Per-Token Impact | common tokens affected more | ~ uniform |
| **7h Contrastive Quality** | ✗ worse separation | ~ neutral |

**The critical finding (Test 7a)**: A linear probe trained on baseline hidden states to predict layer L+4 from layer L achieves R²=1.0 on baseline data. When applied to enriched data, R² drops to 0.55–0.93 on 8B and 0.994–0.999 on 14B. However, a probe trained *on* enriched data also achieves R²=1.0 (R²_en(self)). This means:

- The enriched representations are **internally structured** (self-consistent)
- But they lie on a **different manifold** than what the model learned during pretraining
- The enrichment is a **systematic OOD shift**, not noise

**Test 7e confirmed**: the enrichment delta is diffuse across all principal components of W_E — there is no concentrated directional structure. This rules out any connection to representation geometry frameworks (R̂/Â directions).

## Why It Fails

The fundamental issue: **W_E neighbors provide pre-contextual information that the model already computes better during its forward pass.**

For small models (8B), the embedding space has gaps that KNN blending partially fills — hence the -14.5% on ARC-Challenge. But this comes at the cost of shifting representations out of the distribution the transformer layers expect, degrading HellaSwag (+9.2%) and reducing predictability across layers.

For larger models (14B), the embedding space is already well-populated. The KNN enrichment adds nothing the model doesn't already know, producing a near-zero effect on every metric.

The alpha sweep tells the whole story: on 8B, there's a sweet spot at α=0.3 before quality collapses at α=0.5. On 14B, the optimal α is 0.0 — the baseline.

## Repository Structure

```
prompt_compiler/
├── kill_test_prompt_compiler.py   # Tests 1-5: perplexity, entropy, layers, alpha sweep
├── kill_test_latent_analysis.py   # Test 6: passive JEPA-style (CKA, isotropy, rank)
├── kill_test_jepa_deep.py         # Tests 7a-7h: deep JEPA (probes, curvature, Â, contrastive)
├── prompt_compiler_results.json   # Raw results (Tests 1-5)
├── latent_analysis_results.json   # Raw results (Test 6)
├── jepa_deep_results.json         # Raw results (Tests 7a-7h)
└── README.md
```

## Reproducing

```bash
pip install torch transformers datasets scikit-learn --break-system-packages

# Tests 1-5 (perplexity, ~30min on A100)
python kill_test_prompt_compiler.py --model NousResearch/Hermes-3-Llama-3.1-8B --n_per_category 50

# Test 6 (passive latent, ~20min)
python kill_test_latent_analysis.py --model NousResearch/Hermes-3-Llama-3.1-8B --n_per_category 30

# Tests 7a-7h (deep JEPA, ~40min)
python kill_test_jepa_deep.py --model NousResearch/Hermes-3-Llama-3.1-8B --alpha 0.3 --k 20

# Cross-validate on larger model
python kill_test_jepa_deep.py --model NousResearch/Hermes-4-14B --alpha 0.1 --k 10
```

Tested on RunPod A100 80GB with CUDA 12.x, transformers 4.41+.

## What Might Work Instead

Directions we identified but did not pursue, since they require training (losing the zero-shot appeal):

1. **Selective enrichment**: only enrich rare/content tokens, skip function words. Addresses the HellaSwag degradation but doesn't solve the OOD shift.
2. **LM-Steer projection** ([Han et al., ACL 2024](https://aclanthology.org/2024.acl-long.864/)): learn a low-rank matrix that projects KNN enrichment into the model's expected distribution. Essentially becomes soft prompt tuning with extra steps.
3. **Cross-attention over neighbors**: replace the naive weighted average with a small attention module (query=token, keys/values=KNN). More expressive but again requires training.
4. **Enrichment in Q/K/V space**: target the first attention layer's projections rather than the raw embeddings. Untested, potentially novel.

## Lessons Learned

- **Falsify before investing.** This entire trajectory — from idea to kill — took ~8 hours of GPU time. The kill test protocol (surface → passive latent → deep JEPA) caught the failure mode that surface metrics missed.
- **Perplexity is necessary but not sufficient.** The -1.3% on 8B looked promising. The JEPA probes revealed it was an artifact of OOD shift, not genuine improvement.
- **Negative results have structure.** The failure mode here (OOD manifold shift detectable by linear probes) is a reusable diagnostic for any inference-time embedding manipulation scheme.

## Related Work

- **xRAG** ([Cheng et al., NeurIPS 2024](https://openreview.net/forum?id=6pTlXqrO0p)): compresses retrieved documents into the LLM's representation space via a trained modality bridge. Succeeds because the bridge is trained to stay on-distribution.
- **LM-Steer** ([Han et al., ACL 2024](https://aclanthology.org/2024.acl-long.864/)): linear transforms of W_E for style steering. Succeeds because the transform is learned, not heuristic.
- **Token Distillation** ([Dobler et al., 2025](https://arxiv.org/abs/2505.20133)): distills multi-subtoken semantics into single embeddings via hidden state matching. Succeeds because it optimizes against the model's own forward pass.
- **Activation Engineering** ([Turner et al., 2024](https://arxiv.org/abs/2308.10248)): steers LLM behavior by adding vectors to hidden states. Succeeds because steering vectors are extracted from the model's own activations, not from W_E neighbors.

The common thread: **successful embedding/activation interventions align with the model's learned distribution.** Heuristic KNN blending does not.

## Citation

If this negative result is useful to your work:

```
@misc{promptcompiler2025,
  title={PromptCompiler: Knowledge-Aware Embedding Enrichment — A Negative Result},
  author={Arthur},
  year={2025},
  url={https://github.com/[your-handle]/prompt-compiler}
}
```

## License

MIT
