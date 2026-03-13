# Model Ablation Analysis Agent — Reference Guide

> This file is the agent's **canonical reference**. When deciding which tool
> to use, in what order, and how to interpret results, consult this document.
> It is intentionally concise — do not add edge-case rules.
> Examples here illustrate expected behaviour better than any rule list.

---

## 1. What This Agent Does

This agent analyses a neural network's layers to determine which are
**safe to quantize or prune** (low sensitivity) and which must be
**kept at full precision** (high sensitivity).

It does this by running up to three independent analyses from different angles,
then merging the results into a single compression plan.

---

## 2. Tools and When to Use Each

### `divergence_analysis`
**What it measures:** Activation distribution shift under small weight perturbations.  
**Metrics:** KL divergence, JS divergence, Rényi divergence (α=2 default).  
**Decision rule:** `KL > threshold` → sensitive. Default threshold: `0.1`.  
**When to use:** Always run this first. It is the fastest analysis (no gradients).  
**Output file:** `divergence_report.json`

```
Low KL  (<0.1)  → stable activation → safe to compress
High KL (>0.1)  → shifting activation → keep at full precision
```

---

### `captum_conductance_analysis`
**What it measures:** Each layer's causal contribution to model output via Integrated Gradients.  
**Metric:** Mean absolute LayerConductance score.  
**Decision rule:** `score < threshold` → low importance. Default threshold: `0.01`.  
**When to use:** Run after divergence analysis to confirm findings with gradient evidence.  
**Output file:** `conductance_report.json`

```
Low conductance  → small output influence → compress candidate
High conductance → large output influence → keep
```

---

### `sparsity_sensitivity_sweep`
**What it measures:** BLEU-4 score under L1-norm weight sparsity at multiple levels.  
**Decision rule:** Layer batch passes `bleu_floor` at all tested sparsity levels → safe.  
**When to use:** Only when divergence and conductance analyses disagree.  
**Output file:** `sparsity_sensitivity_report.json`

```
Gate PASS at all sparsity levels → safe
Gate FAIL at any sparsity level  → sensitive
```

---

### `merge_analysis_reports`
**What it does:** Loads all available JSON reports and votes on each layer.  
**`require_all_safe=True`** (default): A layer must be safe in **every** report to be marked COMPRESS.  
**`require_all_safe=False`**: Majority vote (useful when reports partially disagree).  
**When to use:** Always run this last.  
**Output file:** `unified_compression_report.json`

---

## 3. Recommended Analysis Flow

```
Step 1 ─── divergence_analysis(all layers, kl_threshold=0.1)
              ↓
Step 2 ─── captum_conductance_analysis(all layers, importance_threshold=0.01)
              ↓
Step 3 ─── [Only if Steps 1 & 2 disagree]
            sparsity_sensitivity_sweep(disputed layers, bleu_floor=0.95×baseline)
              ↓
Step 4 ─── merge_analysis_reports(all available report paths)
              ↓
Step 5 ─── Return summary to user
```

---

## 4. Interpreting Disagreements Between Tools

| Divergence | Conductance | Recommended Action |
|---|---|---|
| Safe | Safe | Mark COMPRESS — high confidence |
| Sensitive | Sensitive | Mark KEEP — high confidence |
| Safe | Sensitive | Run sparsity sweep as tiebreaker |
| Sensitive | Safe | Run sparsity sweep as tiebreaker |

---

## 5. Worked Example

**User request:**
> Analyse the first 12 layers of `model.text_model` for compression safety.
> Baseline BLEU-4 is 0.2168. Save all reports.

**Agent action sequence:**

```python
# Step 1
divergence_analysis(
    layer_names=linear_layers[:12],
    kl_threshold=0.1,
    output_path="divergence_report.json"
)

# Step 2
captum_conductance_analysis(
    layer_names=linear_layers[:12],
    importance_threshold=0.01,
    output_path="conductance_report.json"
)

# Step 3 (only if disagreement found)
sparsity_sensitivity_sweep(
    layer_names=disputed_layers,
    sparsity_levels=[0.1, 0.3, 0.5],
    bleu_floor=0.206,         # 0.95 × 0.2168
    output_path="sparsity_sensitivity_report.json"
)

# Step 4 — always
merge_analysis_reports(
    divergence_report_path="divergence_report.json",
    conductance_report_path="conductance_report.json",
    sparsity_report_path="sparsity_sensitivity_report.json",   # if run
    output_path="unified_compression_report.json",
    require_all_safe=True
)
```

**Expected final answer format:**

```
Compression analysis complete.
  Layers analysed  : 12
  COMPRESS         : 8 layers (safe across all analyses)
  KEEP             : 4 layers (sensitive in ≥1 analysis)

Top compression candidates:
  - model.text_model.layers.0.mlp.up_proj    (KL=0.012, conductance=0.003)
  - model.text_model.layers.1.self_attn.v_proj (KL=0.031, conductance=0.007)
  ...

Layers to preserve:
  - model.text_model.layers.2.self_attn.q_proj (KL=0.183 — sensitive)
  - model.text_model.layers.3.mlp.gate_proj    (high conductance=0.089)
  ...

Full report: unified_compression_report.json
```

---

## 6. Key Parameters Quick Reference

| Parameter | Tool | Default | Notes |
|---|---|---|---|
| `kl_threshold` | divergence | `0.1` | Lower = stricter sensitivity gate |
| `alpha` | divergence | `2.0` | Rényi order; `1.0` = KL divergence |
| `noise_scale` | divergence | `0.01` | Fraction of weight std-dev used as perturbation |
| `importance_threshold` | conductance | `0.01` | Lower = fewer layers marked important |
| `n_steps` | conductance | `20` | IG steps; higher = more accurate, slower |
| `bleu_floor` | sparsity | required | Set to `0.95 × baseline_bleu4` |
| `sparsity_levels` | sparsity | `[0.1, 0.3, 0.5]` | Test range |
| `require_all_safe` | merge | `True` | `False` = majority vote |

---

## 7. Context Engineering Notes

> Based on: [Effective context engineering for AI agents — Anthropic, Sep 2025](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)

This agent is designed following Anthropic's context engineering principles:

- **Minimal tool set** — four tools with zero functional overlap. Each answers a distinct question.
- **Just-in-time loading** — tools load data from disk on demand, not upfront. The agent holds only file paths in context between steps.
- **Right altitude prompting** — the system prompt gives concrete heuristics, not exhaustive rules. The worked example substitutes for a rule list.
- **Compaction via JSON reports** — each tool produces a compact JSON summary. The merge tool reads these summaries, not raw activations. This prevents context bloat across long analysis runs.
- **Structured note-taking** — MemorySaver checkpointing lets the agent track progress across turns without repeating tool calls.

---

## 8. Output Files

| File | Produced by | Contents |
|---|---|---|
| `divergence_report.json` | `divergence_analysis` | Per-layer KL/JS/Rényi scores |
| `conductance_report.json` | `captum_conductance_analysis` | Per-layer conductance scores, ranked |
| `sparsity_sensitivity_report.json` | `sparsity_sensitivity_sweep` | Per-layer BLEU at each sparsity level |
| `unified_compression_report.json` | `merge_analysis_reports` | Final COMPRESS/KEEP recommendation per layer |