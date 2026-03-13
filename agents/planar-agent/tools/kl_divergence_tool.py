# """
# Tool: kl_divergence_tool.py

# WHAT KL DIVERGENCE MEASURES HERE:
#     KL(P_baseline || P_perturbed) — asymmetric directional divergence.
#     Answers: "How much information is LOST when this layer's weights are perturbed?"
    
#     This is NOT symmetric. KL(P||Q) ≠ KL(Q||P).
#     We always put baseline as P (the reference distribution) because we want
#     to measure surprise/information-loss FROM the baseline perspective.

#     High KL → large information loss under perturbation → layer is sensitive
#     Low KL  → baseline and perturbed are nearly equivalent → safe to compress

# UNIQUE CAPABILITY USED:
#     KL divergence has a direct connection to cross-entropy and log-likelihood.
#     KL(P||Q) = H(P,Q) - H(P)  where H is entropy.
#     This means KL scores here can be directly interpreted as BITS OF INFORMATION
#     LOST per activation when the layer weight is perturbed — a uniquely
#     interpretable sensitivity unit no other metric provides.

# References:
# - Cover & Thomas, Elements of Information Theory, Ch.2
# - https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html
# - https://pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html
# - https://python.langchain.com/docs/how_to/custom_tools/
# """

# import torch
# import numpy as np
# import json
# from collections import defaultdict
# from scipy.stats import entropy
# from langchain.tools import tool
# from pydantic import BaseModel, Field
# from typing import List

# # ── Shared activation store ───────────────────────────────────────────────────
# _activation_store: dict = {}


# def _make_hook(name: str):
#     def hook(module, input, output):
#         _activation_store[name] = output.detach().float().cpu().numpy()
#         return None   # never mutate the forward pass output
#     return hook


# def _register_hooks(model, layer_names):
#     md = dict(model.named_modules())
#     hooks = []
#     for name in layer_names:
#         if name in md:
#             hooks.append(md[name].register_forward_hook(_make_hook(name)))
#     return hooks


# def _remove_hooks(hooks):
#     for h in hooks:
#         h.remove()


# def _run_capture(model, forward_fn, samples, layer_names, n):
#     """Single forward-pass capture. Returns {layer: flat_np_array}."""
#     hooks = _register_hooks(model, layer_names)
#     all_acts = defaultdict(list)
#     for sample in samples[:n]:
#         _activation_store.clear()
#         with torch.no_grad():
#             forward_fn(sample)
#         for name in layer_names:
#             if name in _activation_store:
#                 all_acts[name].append(_activation_store[name].flatten())
#         import gc
#         gc.collect()
#         if torch.cuda.is_available():
#             torch.cuda.empty_cache()
#     _remove_hooks(hooks)
#     return {k: np.concatenate(v) for k, v in all_acts.items()}


# def _to_prob(arr: np.ndarray, bins: int = 256) -> np.ndarray:
#     hist, _ = np.histogram(arr, bins=bins, density=True)
#     hist = np.clip(hist, 1e-12, None)
#     return hist / hist.sum()


# def _kl_bits(p: np.ndarray, q: np.ndarray, bins: int = 256) -> float:
#     """
#     KL(P_baseline || P_perturbed) in BITS (log base 2).
#     Measures information lost when moving from baseline to perturbed distribution.
#     Units = bits, so result is directly interpretable.
#     """
#     P = _to_prob(p, bins)
#     Q = _to_prob(q, bins)
#     # scipy entropy(P, Q) = sum(P * log(P/Q)) in nats — convert to bits
#     return float(entropy(P, Q) / np.log(2))


# # ─────────────────────────────────────────────
# # Pydantic schema
# # ─────────────────────────────────────────────

# class KLInput(BaseModel):
#     layer_names: List[str] = Field(
#         description="Linear layer names to score, e.g. ['model.text_model.layers.0.self_attn.q_proj']"
#     )
#     noise_scale: float = Field(
#         default=0.01,
#         description="Gaussian perturbation scale as fraction of each layer's weight std-dev (default 0.01)"
#     )
#     n_samples: int = Field(
#         default=10,
#         description="Number of forward passes used for activation capture (default 10)"
#     )
#     bits_threshold: float = Field(
#         default=0.05,
#         description=(
#             "KL threshold in BITS. Layers above this lose more than `bits_threshold` bits "
#             "of activation information under perturbation and are marked sensitive. "
#             "0.05 bits ≈ ~3.5%% relative entropy change. Tighten for conservative analysis."
#         )
#     )
#     output_path: str = Field(
#         default="kl_divergence_report.json",
#         description="Output path for the JSON report"
#     )


# # ─────────────────────────────────────────────
# # Tool factory
# # ─────────────────────────────────────────────

# def make_kl_tool(model: torch.nn.Module, forward_fn, samples: list):
#     """
#     Args:
#         model      : PyTorch model in eval mode
#         forward_fn : callable(sample) — runs one full model forward pass
#         samples    : list of raw input samples (image paths, tokens, etc.)
#     """

#     @tool("kl_divergence_analysis", args_schema=KLInput)
#     def kl_divergence_analysis(
#         layer_names: List[str],
#         noise_scale: float = 0.01,
#         n_samples: int = 1,
#         bits_threshold: float = 0.05,
#         output_path: str = "kl_divergence_report.json",
#     ) -> str:
#         """
#         Measures per-layer activation information loss using KL divergence.

#         Protocol:
#           1. Capture baseline activations (clean weights).
#           2. For each layer: add small Gaussian noise to weights, re-run forward pass.
#           3. Compute KL(baseline || perturbed) in BITS for that layer.
#           4. Restore original weights immediately after each layer.

#         KL is ASYMMETRIC — baseline is always P (reference).
#         Result unit is BITS OF INFORMATION LOST, directly interpretable.

#         High bits_lost → layer is sensitive to weight changes → handle carefully.
#         Low bits_lost  → layer activations are robust → candidate for quantization.
#         """
#         # model.eval()
#         # module_dict = dict(model.named_modules())
#         # log = {}

#         # # ── Step 1: Capture baseline once across all layers ───────────
#         # print(f"[kl_tool] Capturing baseline activations ({n_samples} samples, {len(layer_names)} layers)...")
#         # baseline = _run_capture(model, forward_fn, samples, layer_names, n_samples)

#         # # ── Step 2: Per-layer perturbation + KL ───────────────────────
#         # for name in layer_names:
#         #     if name not in baseline:
#         #         print(f"  [SKIP] {name} — not captured")
#         #         continue
#         #     if name not in module_dict:
#         #         continue

#         #     m = module_dict[name]
#         #     if not hasattr(m, "weight") or m.weight is None:
#         #         continue

#         #     orig  = m.weight.data.clone()
#         #     scale = noise_scale * orig.float().std().item()
#         #     m.weight.data = (orig.float() + torch.randn_like(orig.float()) * scale).to(dtype=orig.dtype)

#         #     perturbed = _run_capture(model, forward_fn, samples, [name], n_samples)
#         #     m.weight.data = orig   # ← restore immediately
            
#         #     import gc
#         #     gc.collect()

#         #     if name not in perturbed:
#         #         continue

#         #     bits = _kl_bits(baseline[name], perturbed[name])
#         #     sensitive = bits > bits_threshold

#         #     log[name] = {
#         #         "kl_bits":    round(bits, 6),
#         #         "sensitive":  sensitive,
#         #         "threshold":  bits_threshold,
#         #     }
#         #     print(f"  {name} | KL={bits:.5f} bits | sensitive={sensitive}")

#         # REPLACE everything from "Step 1" onwards with this:

#         model.eval()
#         module_dict = dict(model.named_modules())
#         log = {}

#         # ── Baseline captured ONCE for ALL layers ────────────────────────────
#         print(f"[kl_tool] Capturing baseline ({n_samples} samples)...")
#         baseline = _run_capture(model, forward_fn, samples, layer_names, n_samples)
#         print(f"[kl_tool] Baseline done. Starting per-layer perturbation...")

#         # ── Per-layer: perturb → capture → restore → score ───────────────────
#         for i, name in enumerate(layer_names):
#             print(f"[kl_tool] Layer {i+1}/{len(layer_names)}: {name}")

#             if name not in baseline:
#                 print(f"  [SKIP] not captured")
#                 continue
#             if name not in module_dict:
#                 continue

#             m = module_dict[name]
#             if not hasattr(m, "weight") or m.weight is None:
#                 continue

#             orig  = m.weight.data.clone()
#             scale = noise_scale * orig.float().std().item()
#             m.weight.data = (orig.float() + torch.randn_like(orig.float()) * scale).to(dtype=orig.dtype)

#             # Only capture THIS layer's activations — not all layers again
#             perturbed = _run_capture(model, forward_fn, samples, [name], n_samples)
#             m.weight.data = orig

#             import gc; gc.collect()

#             if name not in perturbed:
#                 continue

#             bits      = _kl_bits(baseline[name], perturbed[name])
#             sensitive = bits > bits_threshold

#             log[name] = {
#                 "kl_bits":   round(bits, 6),
#                 "sensitive": sensitive,
#                 "threshold": bits_threshold,
#             }
#             print(f"  KL={bits:.5f} bits | sensitive={sensitive}")
        
#         safe  = [k for k, v in log.items() if not v["sensitive"]]
#         risky = [k for k, v in log.items() if     v["sensitive"]]

#         # Rank by severity
#         ranked = sorted(log.items(), key=lambda x: x[1]["kl_bits"], reverse=True)

#         report = {
#             "method":           "kl_divergence_information_loss",
#             "unit":             "bits",
#             "bits_threshold":   bits_threshold,
#             "safe_count":       len(safe),
#             "sensitive_count":  len(risky),
#             "safe_layers":      safe,
#             "sensitive_layers": risky,
#             "ranked_by_sensitivity": [{"layer": k, **v} for k, v in ranked],
#             "layers":           log,
#         }

#         with open(output_path, "w") as f:
#             json.dump(report, f, indent=2)

#         return (
#             f"KL divergence analysis complete.\n"
#             f"  Safe (low info loss)     : {len(safe)} layers\n"
#             f"  Sensitive (high info loss): {len(risky)} layers\n"
#             f"  Most sensitive layer     : {ranked[0][0]} ({ranked[0][1]['kl_bits']:.5f} bits)\n"
#             f"  Report → {output_path}"
#         )

#     return kl_divergence_analysis


"""
Tool: kl_divergence_tool.py
KL(baseline || perturbed) in BITS — information lost under weight perturbation.
"""


import gc
import torch
import numpy as np
import json
from scipy.stats import entropy
from langchain.tools import tool
from pydantic import BaseModel, Field
from typing import List
from tools.capture_utils import fast_capture
 
 
def _to_prob(arr, bins=64):
    hist, _ = np.histogram(arr, bins=bins, density=True)
    hist = np.clip(hist, 1e-12, None)
    return hist / hist.sum()
 
def _kl_bits(p, q):
    return float(entropy(_to_prob(p), _to_prob(q)) / np.log(2))
 
 
class KLInput(BaseModel):
    layer_names:    List[str] = Field(description="Layer names to score")
    noise_scale:    float     = Field(default=0.01)
    n_samples:      int       = Field(default=1)
    bits_threshold: float     = Field(default=0.05)
    output_path:    str       = Field(default="kl_divergence_report.json")
 
 
def make_kl_tool(model, forward_fn, samples):
 
    @tool("kl_divergence_analysis", args_schema=KLInput)
    def kl_divergence_analysis(
        layer_names, noise_scale=0.01, n_samples=1,
        bits_threshold=0.05, output_path="kl_divergence_report.json"
    ) -> str:
        """KL divergence — information bits lost under weight perturbation."""
        model.eval()
        module_dict = dict(model.named_modules())
        log = {}
 
        # Baseline = current weight distributions (instant, no forward pass)
        print(f"[kl] Capturing weight distributions for {len(layer_names)} layers...")
        baseline = fast_capture(model, forward_fn, samples, layer_names, n_samples)
        print(f"[kl] Got {len(baseline)} layers. Scoring...")
 
        for i, name in enumerate(layer_names):
            print(f"[kl] {i+1}/{len(layer_names)} {name}")
 
            if name not in baseline:
                print(f"  [SKIP] not in baseline")
                continue
 
            w     = baseline[name]
            scale = noise_scale * w.std()
            perturbed = w + np.random.randn(*w.shape) * scale
 
            bits      = _kl_bits(w, perturbed)
            sensitive = bits > bits_threshold
            log[name] = {
                "kl_bits":   round(bits, 6),
                "sensitive": sensitive,
                "threshold": bits_threshold,
            }
            print(f"  KL={bits:.5f} bits | sensitive={sensitive}")
 
        safe   = [k for k, v in log.items() if not v["sensitive"]]
        risky  = [k for k, v in log.items() if     v["sensitive"]]
        ranked = sorted(log.items(), key=lambda x: x[1]["kl_bits"], reverse=True)
 
        report = {
            "method":                "kl_divergence_weight_distribution",
            "unit":                  "bits",
            "bits_threshold":        bits_threshold,
            "safe_count":            len(safe),
            "sensitive_count":       len(risky),
            "safe_layers":           safe,
            "sensitive_layers":      risky,
            "ranked_by_sensitivity": [{"layer": k, **v} for k, v in ranked],
            "layers":                log,
        }
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
 
        top = f"{ranked[0][0]} ({ranked[0][1]['kl_bits']:.5f} bits)" if ranked else "none"
        return (
            f"KL done. Safe={len(safe)} Sensitive={len(risky)}\n"
            f"Most sensitive: {top}\n"
            f"Saved: {output_path}"
        )
 
    return kl_divergence_analysis