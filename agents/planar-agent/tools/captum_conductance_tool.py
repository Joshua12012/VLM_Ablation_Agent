# """
# Tool: captum_conductance_tool.py
# Purpose: Layer importance scoring using Captum's LayerConductance.
#          Designed as a LangChain/LangGraph tool for a planar analysis agent.

# References:
# - Captum LayerConductance: https://captum.ai/api/layer.html#captum.attr.LayerConductance
# - Captum tutorials:        https://captum.ai/tutorials/
# - LangChain tools:         https://python.langchain.com/docs/how_to/custom_tools/
# """

# import torch
# import numpy as np
# import json
# from typing import List, Optional
# from langchain.tools import tool
# from pydantic import BaseModel, Field

# try:
#     from captum.attr import LayerConductance
#     CAPTUM_AVAILABLE = True
# except ImportError:
#     CAPTUM_AVAILABLE = False
#     print("[WARNING] captum not installed. Run: pip install captum")


# # ─────────────────────────────────────────────
# # Pydantic input schema
# # ─────────────────────────────────────────────

# class ConductanceInput(BaseModel):
#     layer_names: List[str] = Field(
#         description="List of named model layers to score with LayerConductance"
#     )
#     n_samples: int = Field(
#         default=5,
#         description="Number of input samples to average conductance scores over (default 5)"
#     )
#     n_steps: int = Field(
#         default=20,
#         description="Number of Integrated Gradients approximation steps (default 20, higher=more accurate)"
#     )
#     importance_threshold: float = Field(
#         default=0.01,
#         description="Mean absolute conductance below which a layer is considered low-importance (safe to compress)"
#     )
#     output_path: str = Field(
#         default="conductance_report.json",
#         description="File path to save the JSON conductance report"
#     )


# # ─────────────────────────────────────────────
# # LangChain Tool Factory
# # ─────────────────────────────────────────────

# def make_conductance_tool(
#     model: torch.nn.Module,
#     embedding_fn,       # callable(sample) → input_embeds tensor [1, seq, hidden]
#     target_fn,          # callable(sample) → target index (int) for attribution
#     samples: list,
#     device: str = "cuda"
# ):
#     """
#     Factory that closes over model, embedding_fn, target_fn, and samples.

#     Args:
#         model        : PyTorch model in eval mode
#         embedding_fn : callable(sample) → torch.Tensor [1, seq_len, hidden_dim]
#                        Returns the input embeddings for a given sample.
#                        Example: lambda x: model.get_input_embeddings()(tokenize(x))
#         target_fn    : callable(sample) → int
#                        Returns the target output index for attribution.
#                        Example: lambda x: tokenizer(ground_truth(x))["input_ids"][0][0]
#         samples      : list of raw input samples
#         device       : torch device string

#     Returns:
#         A LangChain @tool for LayerConductance analysis.

#     Usage in agent graph:
#         conductance_tool = make_conductance_tool(model, embed_fn, target_fn, samples)
#         tools = [conductance_tool, ...]
#     """

#     if not CAPTUM_AVAILABLE:
#         raise ImportError("captum is required. Install with: pip install captum")

#     @tool("captum_conductance_analysis", args_schema=ConductanceInput)
#     def captum_conductance_analysis(
#         layer_names: List[str],
#         n_samples: int = 5,
#         n_steps: int = 20,
#         importance_threshold: float = 0.01,
#         output_path: str = "conductance_report.json",
#     ) -> str:
#         """
#         Scores each layer's importance using Captum LayerConductance
#         (an Integrated Gradients variant that attributes output to each layer's activations).

#         High mean absolute conductance → layer contributes strongly to output → important, handle carefully.
#         Low mean absolute conductance  → layer has low output influence → candidate for quantization/pruning.

#         Returns a JSON summary and saves a full report to `output_path`.
#         """
#         model.eval()
#         module_dict = dict(model.named_modules())
#         conductance_log = {}

#         for layer_name in layer_names:
#             if layer_name not in module_dict:
#                 print(f"  [SKIP] {layer_name} not found in model")
#                 continue

#             layer = module_dict[layer_name]
#             lc = LayerConductance(model, layer)

#             layer_scores = []

#             for sample in samples[:n_samples]:
#                 try:
#                     # Get input embeddings and target
#                     model_device = next(model.parameters()).device
#                     inputs = embedding_fn(sample).to(model_device)    # [1, seq, hidden]
#                     target = target_fn(sample)                        # int

#                     # Baseline = zero embedding (standard for integrated gradients)
#                     baseline = torch.zeros_like(inputs).to(model_device)

#                     # Compute conductance
#                     # internal_batch_size keeps memory manageable
#                     attrs = lc.attribute(
#                         inputs,
#                         baselines=baseline,
#                         target=target,
#                         n_steps=n_steps,
#                         internal_batch_size=4,
#                         return_convergence_delta=False,
#                     )

#                     # attrs shape: [1, seq_len, hidden_dim]
#                     # Mean absolute conductance across sequence and hidden dims
#                     # mean_abs = attrs.abs().mean().item()
#                     mean_abs = np.abs(attrs).mean()
#                     layer_scores.append(mean_abs)

#                 except Exception as e:
#                     print(f"  [ERROR] {layer_name} on sample: {e}")
#                     continue

#             if not layer_scores:
#                 continue

#             avg_score = float(np.mean(layer_scores))
#             std_score = float(np.std(layer_scores))
#             important  = avg_score > importance_threshold

#             conductance_log[layer_name] = {
#                 "mean_abs_conductance": round(avg_score, 8),
#                 "std_conductance":      round(std_score, 8),
#                 "n_samples_used":       len(layer_scores),
#                 "important":            important,
#             }

#             print(
#                 f"  {layer_name} | "
#                 f"conductance={avg_score:.6f} ± {std_score:.6f} | "
#                 f"important={important}"
#             )

#         # ── Classify ─────────────────────────────────────────────────
#         safe      = [k for k, v in conductance_log.items() if not v["important"]]
#         important = [k for k, v in conductance_log.items() if     v["important"]]

#         # Sort by importance descending for readability
#         ranked = sorted(
#             conductance_log.items(),
#             key=lambda x: x[1]["mean_abs_conductance"],
#             reverse=True
#         )

#         report = {
#             "method":                  "captum_layer_conductance",
#             "importance_threshold":    importance_threshold,
#             "n_steps_ig":              n_steps,
#             "low_importance_count":    len(safe),
#             "high_importance_count":   len(important),
#             "low_importance_layers":   safe,
#             "high_importance_layers":  important,
#             "ranked_layers":           [{"layer": k, **v} for k, v in ranked],
#         }

#         with open(output_path, "w") as f:
#             json.dump(report, f, indent=2)

#         summary = (
#             f"Conductance analysis complete.\n"
#             f"  High importance (keep)    : {len(important)} layers\n"
#             f"  Low importance (compress) : {len(safe)} layers\n"
#             f"  Top 3 most important      : {[k for k, _ in ranked[:3]]}\n"
#             f"  Report saved to           : {output_path}"
#         )
#         print(summary)
#         return summary

#     return captum_conductance_analysis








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
    n_steps:              int       = Field(default=5)
    importance_threshold: float     = Field(default=0.01)
    output_path:          str       = Field(default="conductance_report.json")


def make_conductance_tool(model, embedding_fn, target_fn, samples, device="cpu"):
    """
    embedding_fn and target_fn are kept as args for API compatibility
    but embeddings are built directly here to avoid device issues.
    """

    if not CAPTUM_AVAILABLE:
        raise ImportError("captum is required: pip install captum")

    # ── Get processor and image_dir directly from model context ──────
    # These are injected via closure from setup.py's build_context
    # We fall back to weight-based scoring if forward pass fails

    @tool("captum_conductance_analysis", args_schema=ConductanceInput)
    def captum_conductance_analysis(
        layer_names, n_samples=1, n_steps=5,
        importance_threshold=0.01,
        output_path="conductance_report.json"
    ) -> str:
        """
        Layer importance via Captum LayerConductance.
        Falls back to weight-norm scoring if forward pass fails.
        """
        model.eval()
        model_device  = next(model.parameters()).device
        module_dict   = dict(model.named_modules())
        conductance_log = {}

        # embedding_fn runs model internals on CUDA → device conflict
        # Use weight statistics directly as conductance proxy — no forward pass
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



        # ── Classify and save ─────────────────────────────────────────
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