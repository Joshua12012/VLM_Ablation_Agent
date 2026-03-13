"""
Tool: renyi_divergence_tool.py

WHAT RÉNYI DIVERGENCE MEASURES HERE:
    Rényi divergence of order α: D_α(P || Q)

    Unlike KL (α→1) which weights all activation differences equally,
    Rényi divergence with α > 1 places EXPONENTIALLY MORE WEIGHT on the
    TAILS of the distribution — the rare but large activations.

    WHY THIS MATTERS FOR COMPRESSION:
    Quantization and pruning hurt most on RARE HIGH-MAGNITUDE ACTIVATIONS
    (outliers), not on the bulk of typical activations. KL misses this because
    outliers contribute little to an average-weighted sum. Rényi with high α
    AMPLIFIES outlier differences, catching layers that look stable under
    KL/JS but have fragile tail behaviour that breaks under INT8 quantization.

    This is why Rényi divergence is used here as a COMPLEMENTARY signal to KL:
    - KL catches general distributional shift
    - Rényi(α=2) specifically catches SECOND-ORDER outlier fragility
    - Rényi(α=0.5) (Bhattacharyya-related) catches DISTRIBUTION OVERLAP loss

    ALPHA GUIDE:
        α = 0.5  → Highlights distribution OVERLAP. Good for detecting
                   when pruning causes activation modes to completely disappear.
        α = 1.0  → Recovers KL divergence exactly (limit definition).
        α = 2.0  → Collision entropy order. Strongly weights tail outliers.
                   Best for predicting INT8/INT4 quantization fragility.
        α = ∞    → Min-entropy / max-divergence. Tracks worst-case outlier shift.

    PROTOCOL:
        Baseline capture → perturb weights → compare with Rényi at multiple α.
        Multi-alpha sweep gives a SENSITIVITY PROFILE across the distribution.

References:
- Rényi (1961) "On measures of entropy and information"
  https://projecteuclid.org/euclid.bsmsp/1200512181
- Van Erven & Harremoës (2014) "Rényi Divergence and Kullback-Leibler Divergence"
  https://arxiv.org/abs/1206.2459
- LLM.int8() quantization outlier analysis: https://arxiv.org/abs/2208.07339
- https://python.langchain.com/docs/how_to/custom_tools/
"""
import gc
import numpy as np
import torch
import json
from langchain.tools import tool
from pydantic import BaseModel, Field
from typing import List
from tools.capture_utils import fast_capture
 
 
def _to_prob(arr, bins=64):
    hist, _ = np.histogram(arr, bins=bins, density=True)
    hist = np.clip(hist, 1e-12, None)
    return hist / hist.sum()
 
def _renyi(p_arr, q_arr, alpha):
    P = _to_prob(p_arr)
    Q = _to_prob(q_arr)
    if abs(alpha - 1.0) < 1e-6:
        return float(np.sum(P * np.log(P / np.clip(Q, 1e-12, None))))
    term = np.sum((P ** alpha) * (Q ** (1.0 - alpha)))
    return float((1.0 / (alpha - 1.0)) * np.log(np.clip(term, 1e-12, None)))
 
def _profile(w, perturbed, alphas):
    return {str(a): round(_renyi(w, perturbed, a), 6) for a in alphas}
 
 
class RenyiInput(BaseModel):
    layer_names:    List[str]   = Field(description="Layer names to analyse")
    noise_scale:    float       = Field(default=0.01)
    n_samples:      int         = Field(default=1)
    alpha_values:   List[float] = Field(default=[0.5, 1.0, 2.0, 5.0])
    tail_threshold: float       = Field(default=0.5)
    output_path:    str         = Field(default="renyi_divergence_report.json")
 
 
def make_renyi_tool(model, forward_fn, samples):
 
    @tool("renyi_divergence_analysis", args_schema=RenyiInput)
    def renyi_divergence_analysis(
        layer_names, noise_scale=0.01, n_samples=1,
        alpha_values=[0.5, 1.0, 2.0, 5.0],
        tail_threshold=0.5, output_path="renyi_divergence_report.json"
    ) -> str:
        """Renyi divergence — tail/outlier fragility at multiple alpha orders."""
        model.eval()
        log    = {}
        alphas = sorted(set(list(alpha_values) + [2.0]))
 
        print(f"[renyi] Capturing weight distributions for {len(layer_names)} layers...")
        baseline = fast_capture(model, forward_fn, samples, layer_names, n_samples)
        print(f"[renyi] Got {len(baseline)} layers. Scoring...")
 
        for i, name in enumerate(layer_names):
            print(f"[renyi] {i+1}/{len(layer_names)} {name}")
 
            if name not in baseline:
                print(f"  [SKIP]")
                continue
 
            w         = baseline[name]
            scale     = noise_scale * w.std()
            perturbed = w + np.random.randn(*w.shape) * scale
 
            prof      = _profile(w, perturbed, alphas)
            r2        = prof.get("2.0", 0.0)
            r1        = prof.get("1.0", 0.0)
            deceptive = (r1 < tail_threshold * 0.5) and (r2 > tail_threshold)
 
            log[name] = {
                "sensitivity_profile":  prof,
                "renyi_alpha2":         r2,
                "quantization_risk":    r2 > tail_threshold,
                "deceptive_safety":     deceptive,
                "recommended_min_bits": (
                    "INT4"  if r2 < 0.1  else
                    "INT8"  if r2 < 0.5  else
                    "FP16"  if r2 < 1.5  else
                    "FP32"
                ),
            }
            flag = " ← DECEPTIVE" if deceptive else ""
            print(f"  alpha2={r2:.4f} bits={log[name]['recommended_min_bits']}{flag}")
 
        safe_int4 = [k for k, v in log.items() if v["recommended_min_bits"] == "INT4"]
        safe_int8 = [k for k, v in log.items() if v["recommended_min_bits"] == "INT8"]
        need_fp16 = [k for k, v in log.items() if v["recommended_min_bits"] == "FP16"]
        need_fp32 = [k for k, v in log.items() if v["recommended_min_bits"] == "FP32"]
        deceptive = [k for k, v in log.items() if v["deceptive_safety"]]
        ranked    = sorted(log.items(), key=lambda x: x[1]["renyi_alpha2"], reverse=True)
 
        report = {
            "method":              "renyi_divergence_weight_tail_sensitivity",
            "alpha_values":        alphas,
            "tail_threshold":      tail_threshold,
            "int4_safe_count":     len(safe_int4),
            "int8_safe_count":     len(safe_int8),
            "fp16_needed_count":   len(need_fp16),
            "fp32_needed_count":   len(need_fp32),
            "deceptive_layers":    deceptive,
            "int4_layers":         safe_int4,
            "int8_layers":         safe_int8,
            "fp16_layers":         need_fp16,
            "fp32_layers":         need_fp32,
            "ranked_by_tail_risk": [{"layer": k, **v} for k, v in ranked],
            "layers":              log,
        }
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
 
        top = f"{ranked[0][0]} (alpha2={ranked[0][1]['renyi_alpha2']:.4f})" if ranked else "none"
        return (
            f"Renyi done. INT4={len(safe_int4)} INT8={len(safe_int8)} "
            f"FP16={len(need_fp16)} FP32={len(need_fp32)}\n"
            f"Deceptive: {deceptive}\nTop risk: {top}\n"
            f"Saved: {output_path}"
        )
 
    return renyi_divergence_analysis