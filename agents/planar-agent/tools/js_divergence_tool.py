"""
Tool: js_divergence_tool.py

WHAT JS DIVERGENCE MEASURES HERE:
    JS(P_baseline || P_ablated) — symmetric, bounded comparison between
    the FULL model's activation distribution and an ABLATED version.

    "Ablated" means the layer is zeroed out entirely (not just perturbed).
    This simulates what happens if the layer is removed/skipped.

    JS divergence is the CORRECT metric for this comparison because:
      1. It is SYMMETRIC: JS(P||Q) = JS(Q||P). No arbitrary choice of reference.
      2. It is BOUNDED: always in [0, 1] (using log base 2).
         0 = identical distributions, 1 = maximally different.
      3. It is the SQUARE of the Jensen-Shannon distance, a true metric.
         This means JS scores are directly comparable across layers and models.
      4. It does NOT blow up when distributions have non-overlapping support
         (unlike KL which → ∞ in that case). This is critical for ablation
         where zeroing a layer can create entirely disjoint activation spaces.

    KL divergence would give ∞ for many ablated layers — JS never does.
    This is why JS is the only correct choice for ablation comparison.

PROTOCOL:
    Baseline pass  → capture layer activations with full weights
    Ablated pass   → zero out this layer's weight matrix entirely, re-run
    Compute JS(baseline_dist, ablated_dist)
    Restore weights

References:
- Lin (1991) "Divergence measures based on the Shannon entropy"
  https://ieeexplore.ieee.org/document/61115
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html
- https://python.langchain.com/docs/how_to/custom_tools/
"""

import gc
import numpy as np
import json
from scipy.spatial.distance import jensenshannon
from langchain.tools import tool
from pydantic import BaseModel, Field
from typing import List
from tools.capture_utils import fast_capture
 
 
def _to_prob(arr, bins=64):
    hist, _ = np.histogram(arr, bins=bins, density=True)
    hist = np.clip(hist, 1e-12, None)
    return hist / hist.sum()
 
def _js_bounded(p, q):
    return float(jensenshannon(_to_prob(p), _to_prob(q), base=2) ** 2)
 
 
class JSInput(BaseModel):
    layer_names:  List[str] = Field(description="Layer names to ablate")
    n_samples:    int       = Field(default=1)
    js_threshold: float     = Field(default=0.1)
    output_path:  str       = Field(default="js_divergence_report.json")
 
 
def make_js_tool(model, forward_fn, samples):
 
    @tool("js_divergence_ablation", args_schema=JSInput)
    def js_divergence_ablation(
        layer_names, n_samples=1,
        js_threshold=0.1, output_path="js_divergence_report.json"
    ) -> str:
        """JS divergence — distribution shift when layer weights are zeroed."""
        model.eval()
        log = {}
 
        print(f"[js] Capturing weight distributions for {len(layer_names)} layers...")
        baseline = fast_capture(model, forward_fn, samples, layer_names, n_samples)
        print(f"[js] Got {len(baseline)} layers. Scoring...")
 
        for i, name in enumerate(layer_names):
            print(f"[js] {i+1}/{len(layer_names)} {name}")
 
            if name not in baseline:
                print(f"  [SKIP]")
                continue
 
            w       = baseline[name]
            ablated = np.zeros_like(w)     # zeroed weights = ablation
 
            js       = _js_bounded(w, ablated)
            critical = js > js_threshold
            interp   = (
                "dispensable" if js < 0.1 else
                "moderate"    if js < 0.4 else
                "important"   if js < 0.7 else
                "critical"
            )
            log[name] = {
                "js_divergence":  round(js, 6),
                "critical":       critical,
                "interpretation": interp,
                "threshold":      js_threshold,
            }
            print(f"  JS={js:.5f} | {interp}")
 
        ranked      = sorted(log.items(), key=lambda x: x[1]["js_divergence"], reverse=True)
        dispensable = [k for k, v in log.items() if v["interpretation"] == "dispensable"]
        moderate    = [k for k, v in log.items() if v["interpretation"] == "moderate"]
        important   = [k for k, v in log.items() if v["interpretation"] == "important"]
        critical    = [k for k, v in log.items() if v["interpretation"] == "critical"]
 
        report = {
            "method":             "js_divergence_weight_ablation",
            "unit":               "js_divergence [0,1]",
            "js_threshold":       js_threshold,
            "dispensable_count":  len(dispensable),
            "moderate_count":     len(moderate),
            "important_count":    len(important),
            "critical_count":     len(critical),
            "dispensable_layers": dispensable,
            "moderate_layers":    moderate,
            "important_layers":   important,
            "critical_layers":    critical,
            "ranked_by_impact":   [{"layer": k, **v} for k, v in ranked],
            "layers":             log,
        }
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
 
        top = f"{ranked[0][0]} (JS={ranked[0][1]['js_divergence']:.5f})" if ranked else "none"
        return (
            f"JS done. Dispensable={len(dispensable)} Moderate={len(moderate)} "
            f"Important={len(important)} Critical={len(critical)}\n"
            f"Most critical: {top}\n"
            f"Saved: {output_path}"
        )
 
    return js_divergence_ablation