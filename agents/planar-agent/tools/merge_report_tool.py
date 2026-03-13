"""
Tool: merge_reports_tool.py
Purpose: Merges KL, JS, Rényi, conductance, and sparsity JSON reports into a
         single unified compression recommendation. Designed as a LangChain tool.

References:
- LangChain tools: https://python.langchain.com/docs/how_to/custom_tools/
"""

import json
import os
from typing import Optional
from langchain.tools import tool
from pydantic import BaseModel, Field


class MergeInput(BaseModel):
    kl_report_path: Optional[str] = Field(
        default=None,
        description="Path to kl_divergence_report.json"
    )
    js_report_path: Optional[str] = Field(
        default=None,
        description="Path to js_divergence_report.json"
    )
    renyi_report_path: Optional[str] = Field(
        default=None,
        description="Path to renyi_divergence_report.json"
    )
    conductance_report_path: Optional[str] = Field(
        default=None,
        description="Path to conductance_report.json"
    )
    sparsity_report_path: Optional[str] = Field(
        default=None,
        description="Path to sparsity_sensitivity_report.json"
    )
    output_path: str = Field(
        default="unified_compression_report.json",
        description="Output path for the merged report"
    )
    require_all_safe: bool = Field(
        default=True,
        description=(
            "True = layer must be safe in ALL reports to get COMPRESS. "
            "False = majority vote across available reports."
        )
    )


@tool("merge_analysis_reports", args_schema=MergeInput)
def merge_analysis_reports(
    kl_report_path: Optional[str] = None,
    js_report_path: Optional[str] = None,
    renyi_report_path: Optional[str] = None,
    conductance_report_path: Optional[str] = None,
    sparsity_report_path: Optional[str] = None,
    output_path: str = "unified_compression_report.json",
    require_all_safe: bool = True,
) -> str:
    """
    Merges all available divergence/ablation reports into one unified plan.
    Each report contributes one vote per layer:
      KL report      → safe if not sensitive (low info loss)
      JS report      → safe if dispensable (low ablation impact)
      Rényi report   → safe if quantization_risk=False (stable tails)
      Conductance    → safe if not important (low output contribution)
      Sparsity       → safe if gate passed at all sparsity levels

    Final decision:
      require_all_safe=True  → COMPRESS only if safe in every report
      require_all_safe=False → COMPRESS if majority of reports vote safe

    Also extracts per-layer bit-width recommendation from Rényi report.
    """
    loaded = {}

    path_map = {
        "kl":          kl_report_path,
        "js":          js_report_path,
        "renyi":       renyi_report_path,
        "conductance": conductance_report_path,
        "sparsity":    sparsity_report_path,
    }

    for label, path in path_map.items():
        if path and os.path.exists(path):
            with open(path) as f:
                loaded[label] = json.load(f)
            print(f"  [LOADED] {label} report from {path}")
        elif path:
            print(f"  [WARN] {label} report not found at {path}")

    if not loaded:
        return "No reports found. Run at least one analysis tool first."

    # ── Collect all layer names ───────────────────────────────────────
    all_layers = set()

    if "kl" in loaded:
        all_layers.update(loaded["kl"].get("layers", {}).keys())
    if "js" in loaded:
        all_layers.update(loaded["js"].get("layers", {}).keys())
    if "renyi" in loaded:
        all_layers.update(loaded["renyi"].get("layers", {}).keys())
    if "conductance" in loaded:
        all_layers.update(
            r["layer"] for r in loaded["conductance"].get("ranked_layers", [])
        )
    if "sparsity" in loaded:
        for e in loaded["sparsity"].get("safe_layers", []):
            all_layers.add(e["layer"])
        for e in loaded["sparsity"].get("unsafe_layers", []):
            all_layers.add(e["layer"])

    # ── Per-layer voting ──────────────────────────────────────────────
    layer_details = {}

    for layer in sorted(all_layers):
        votes_safe = []
        details    = {}
        bit_width  = None

        # KL vote: safe = not sensitive
        if "kl" in loaded:
            d = loaded["kl"]["layers"].get(layer)
            if d:
                is_safe = not d["sensitive"]
                votes_safe.append(is_safe)
                details["kl"] = {
                    "kl_bits": d["kl_bits"],
                    "vote":    "safe" if is_safe else "sensitive",
                }

        # JS vote: safe = dispensable or moderate
        if "js" in loaded:
            d = loaded["js"]["layers"].get(layer)
            if d:
                is_safe = d["interpretation"] in ("dispensable", "moderate")
                votes_safe.append(is_safe)
                details["js"] = {
                    "js_divergence":  d["js_divergence"],
                    "interpretation": d["interpretation"],
                    "vote":           "safe" if is_safe else "critical",
                }

        # Rényi vote: safe = quantization_risk False
        if "renyi" in loaded:
            d = loaded["renyi"]["layers"].get(layer)
            if d:
                is_safe   = not d["quantization_risk"]
                bit_width = d.get("recommended_min_bits", "unknown")
                votes_safe.append(is_safe)
                details["renyi"] = {
                    "renyi_alpha2":        d["renyi_alpha2"],
                    "deceptive_safety":    d["deceptive_safety"],
                    "recommended_min_bits": bit_width,
                    "vote":                "safe" if is_safe else "risky_tails",
                }

        # Conductance vote: safe = not important
        if "conductance" in loaded:
            ranked = {
                r["layer"]: r
                for r in loaded["conductance"].get("ranked_layers", [])
            }
            c = ranked.get(layer)
            if c:
                is_safe = not c["important"]
                votes_safe.append(is_safe)
                details["conductance"] = {
                    "mean_abs_conductance": c["mean_abs_conductance"],
                    "vote": "safe" if is_safe else "important",
                }

        # Sparsity vote
        if "sparsity" in loaded:
            safe_names   = {e["layer"] for e in loaded["sparsity"].get("safe_layers", [])}
            unsafe_names = {e["layer"] for e in loaded["sparsity"].get("unsafe_layers", [])}
            if layer in safe_names or layer in unsafe_names:
                is_safe = layer in safe_names
                votes_safe.append(is_safe)
                details["sparsity"] = {"vote": "safe" if is_safe else "sensitive"}

        if not votes_safe:
            continue

        if require_all_safe:
            recommend = all(votes_safe)
        else:
            recommend = sum(votes_safe) > len(votes_safe) / 2

        # Deceptive safety flag from Rényi
        deceptive = (
            loaded.get("renyi", {}).get("layers", {}).get(layer, {}).get("deceptive_safety", False)
        )

        layer_details[layer] = {
            "recommendation":    "COMPRESS" if recommend else "KEEP",
            "recommended_min_bits": bit_width,
            "votes_safe":        sum(votes_safe),
            "total_votes":       len(votes_safe),
            "deceptive_safety":  deceptive,
            "analyses":          details,
        }

    compress = [k for k, v in layer_details.items() if v["recommendation"] == "COMPRESS"]
    keep     = [k for k, v in layer_details.items() if v["recommendation"] == "KEEP"]
    deceptive_list = [k for k, v in layer_details.items() if v.get("deceptive_safety")]

    report = {
        "method":              "unified_multi_analysis",
        "reports_used":        list(loaded.keys()),
        "require_all_safe":    require_all_safe,
        "total_layers_scored": len(layer_details),
        "compress_count":      len(compress),
        "keep_count":          len(keep),
        "deceptive_layers":    deceptive_list,
        "compress_layers":     compress,
        "keep_layers":         keep,
        "layer_details":       layer_details,
    }

    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    deceptive_warn = (
        f"\n  ⚠  Deceptively safe (KL ok, tails risky): {deceptive_list}"
        if deceptive_list else ""
    )

    return (
        f"Unified report complete.\n"
        f"  Reports merged   : {list(loaded.keys())}\n"
        f"  Layers analysed  : {len(layer_details)}\n"
        f"  COMPRESS         : {len(compress)} layers\n"
        f"  KEEP             : {len(keep)} layers"
        f"{deceptive_warn}\n"
        f"  Report saved to  : {output_path}"
    )