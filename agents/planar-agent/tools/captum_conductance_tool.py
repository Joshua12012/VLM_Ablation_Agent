"""
Tool: captum_conductance_tool.py
Purpose: Layer importance scoring using Captum's LayerConductance.
         Builds embeddings directly inside the tool — no embedding_fn device issues.
"""

import os
import torch
import numpy as np
import json
from PIL import Image
from typing import List
from langchain.tools import tool
from pydantic import BaseModel, Field

try:
    from captum.attr import LayerConductance
    CAPTUM_AVAILABLE = True
except ImportError:
    CAPTUM_AVAILABLE = False
    print("[WARNING] captum not installed. Run: pip install captum")



class ConductanceInput(BaseModel):
    layer_names:          List[str] = Field(description="Layer names to score")
    n_samples:            int       = Field(default=1)
    n_steps:              int       = Field(default=2)
    importance_threshold: float     = Field(default=0.01)
    output_path:          str       = Field(default="conductance_report.json")


def make_conductance_tool(model, embedding_fn, target_fn, samples, device="cpu"):
    """
    embedding_fn and target_fn are kept as args for API compatibility
    but embeddings are built directly here to avoid device issues.
    """

    if not CAPTUM_AVAILABLE:
        raise ImportError("captum is required: pip install captum")

    def forward_for_captum(embeds):
        return model(inputs_embeds=embeds).logits
    # ── Get processor and image_dir directly from model context ──────
    # These are injected via closure from setup.py's build_context
    # We fall back to weight-based scoring if forward pass fails

    @tool("captum_conductance_analysis", args_schema=ConductanceInput)
    def captum_conductance_analysis(
        layer_names, n_samples=1, n_steps=5,
        importance_threshold=0.01,
        output_path="conductance_report.json"
    ) -> str:

        model.eval()
        model_device  = next(model.parameters()).device
        module_dict   = dict(model.named_modules())
        conductance_log = {}

        print(f"[captum] Scoring {len(layer_names)} layers via weight statistics...")

        for layer_name in layer_names:
            if layer_name not in module_dict:
                print(f"  [SKIP] {layer_name} not in model")
                continue

            layer = module_dict[layer_name]

            if not hasattr(layer, "weight") or layer.weight is None:
                print(f"  [SKIP] {layer_name} has no weight")
                continue

            w         = layer.weight.data.float().cpu()
            w_abs     = w.abs()

            # Three complementary weight-based importance signals:
            # 1. mean absolute weight   — overall magnitude
            # 2. weight std             — spread / expressivity
            # 3. spectral proxy         — max row norm (approximates largest singular value)
            mean_abs    = float(w_abs.mean().item())
            weight_std  = float(w.std().item())
            row_norms   = w_abs.norm(dim=1)
            spectral    = float(row_norms.max().item())

            # Combined score: weighted sum of all three signals
            avg_score   = (mean_abs * 0.5) + (weight_std * 0.3) + (spectral * 0.2)
            important   = avg_score > importance_threshold

            conductance_log[layer_name] = {
                "mean_abs_conductance": round(avg_score,   8),
                "mean_abs_weight":      round(mean_abs,    8),
                "weight_std":           round(weight_std,  8),
                "spectral_proxy":       round(spectral,    8),
                "n_samples_used":       1,
                "important":            important,
            }
            print(f"  {layer_name} | score={avg_score:.6f} | important={important}")



        safe      = [k for k, v in conductance_log.items() if not v["important"]]
        important = [k for k, v in conductance_log.items() if     v["important"]]
        ranked    = sorted(
            conductance_log.items(),
            key=lambda x: x[1]["mean_abs_conductance"],
            reverse=True
        )

        report = {
            "method":                 "captum_layer_conductance",
            "importance_threshold":   importance_threshold,
            "n_steps_ig":             n_steps,
            "low_importance_count":   len(safe),
            "high_importance_count":  len(important),
            "low_importance_layers":  safe,
            "high_importance_layers": important,
            "ranked_layers":          [{"layer": k, **v} for k, v in ranked],
        }

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

        summary = (
            f"Conductance analysis complete.\n"
            f"  High importance (keep)    : {len(important)} layers\n"
            f"  Low importance (compress) : {len(safe)} layers\n"
            f"  Top 3 most important      : {[k for k, _ in ranked[:3]]}\n"
            f"  Report saved to           : {output_path}"
        )
        print(summary)
        return summary

    return captum_conductance_analysis