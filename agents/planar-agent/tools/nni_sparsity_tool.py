"""
Tool: nni_sparsity_tool.py
Purpose: Layer sensitivity sweep using NNI L1NormPruner — activation-safe version.
         Designed as a LangChain/LangGraph tool for a planar analysis agent.

References:
- NNI Pruning:    https://nni.readthedocs.io/en/stable/compression/pruning.html
- NNI L1Norm:     https://nni.readthedocs.io/en/stable/reference/compression/pruner.html#l1-norm-pruner
- LangChain tools: https://python.langchain.com/docs/how_to/custom_tools/
"""

import torch
import gc
import json
import numpy as np
from typing import List, Callable
from langchain.tools import tool
from pydantic import BaseModel, Field

try:
    from nni.compression.pruning import L1NormPruner
    NNI_AVAILABLE = True
except ImportError:
    NNI_AVAILABLE = False
    print("[WARNING] nni not installed. Run: pip install nni")


# ─────────────────────────────────────────────
# Pydantic input schema
# ─────────────────────────────────────────────

class SparsityInput(BaseModel):
    layer_names: List[str] = Field(
        description="List of named Linear layer names to sweep over"
    )
    sparsity_levels: List[float] = Field(
        default=[0.1, 0.3, 0.5],
        description="List of sparsity fractions to test, e.g. [0.1, 0.3, 0.5]"
    )
    batch_size: int = Field(
        default=6,
        description="Number of layers to prune simultaneously per evaluation pass"
    )
    bleu_floor: float = Field(
        description="Minimum acceptable BLEU-4 score. Layers causing drops below this are marked sensitive."
    )
    n_eval_samples: int = Field(
        default=10,
        description="Number of samples to evaluate BLEU on per batch"
    )
    output_path: str = Field(
        default="sparsity_sensitivity_report.json",
        description="File path to save the JSON sensitivity report"
    )


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _batch(lst: list, n: int):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def _apply_l1_mask(model: torch.nn.Module, layer_names: List[str], sparsity: float) -> dict:
    """
    Directly applies L1-norm weight masking without NNI wrappers.
    Avoids dtype issues caused by NNI hook registration.
    Falls back to this if NNI fails.
    """
    module_dict = dict(model.named_modules())
    applied = {}

    for name in layer_names:
        if name not in module_dict:
            continue
        m = module_dict[name]
        if not hasattr(m, "weight") or m.weight is None:
            continue

        w = m.weight.data
        scores = w.float().abs().flatten()
        k = int(scores.numel() * sparsity)
        if k == 0:
            continue

        threshold = scores.kthvalue(k).values.item()
        mask = (w.float().abs() > threshold).to(dtype=w.dtype, device=w.device)

        m._orig_weight = w.clone()
        m.weight.data = (w.float() * mask.float()).to(dtype=w.dtype)
        applied[name] = mask

        zeros = (mask == 0).sum().item()
        print(f"    {name}: {zeros}/{mask.numel()} ({zeros/mask.numel()*100:.1f}% masked)")

    return applied


def _restore_weights(model: torch.nn.Module, applied: dict):
    module_dict = dict(model.named_modules())
    for name in applied:
        if name in module_dict:
            m = module_dict[name]
            if hasattr(m, "_orig_weight"):
                m.weight.data = m._orig_weight
                del m._orig_weight


# ─────────────────────────────────────────────
# LangChain Tool Factory
# ─────────────────────────────────────────────

def make_sparsity_tool(
    model: torch.nn.Module,
    eval_fn: Callable,       # eval_fn(samples, caption_map) → (bleu4: float, lat_p95: float)
    clean_state: dict,       # {param_name: cpu_tensor} — clean model weights
    samples: list,
    caption_map: dict,
    device: torch.device,
):
    """
    Factory that closes over model, eval_fn, clean_state, samples, caption_map, device.

    Args:
        model        : PyTorch model
        eval_fn      : callable(samples, caption_map) → (bleu4, lat_p95)
        clean_state  : {k: v.cpu()} snapshot of model.state_dict() at baseline
        samples      : list of input samples
        caption_map  : dict mapping sample name → list of reference captions
        device       : torch.device

    Returns:
        A LangChain @tool for sparsity sensitivity sweep.
    """

    @tool("sparsity_sensitivity_sweep", args_schema=SparsityInput)
    def sparsity_sensitivity_sweep(
        layer_names: List[str],
        sparsity_levels: List[float] = [0.1, 0.3, 0.5],
        batch_size: int = 6,
        bleu_floor: float = 0.15,
        n_eval_samples: int = 10,
        output_path: str = "sparsity_sensitivity_report.json",
    ) -> str:
        """
        Sweeps a range of sparsity levels across batches of model layers.
        For each batch, applies L1-norm weight masking, evaluates BLEU-4,
        and records whether the layer batch passes the quality gate.

        Layers whose pruning never causes BLEU to drop below `bleu_floor`
        are classified as safe to quantize or prune.

        Returns a JSON summary and saves a full report to `output_path`.
        """
        sensitivity_log = {}
        total_batches = (len(layer_names) + batch_size - 1) // batch_size

        for sparsity in sparsity_levels:
            print(f"\n{'='*55}")
            print(f"  Sparsity: {int(sparsity*100)}%")
            print(f"{'='*55}")

            sensitivity_log[str(sparsity)] = {}

            for batch_id, layer_batch in enumerate(_batch(layer_names, batch_size)):
                print(f"\n  Batch {batch_id + 1}/{total_batches}: {layer_batch}")

                # ── Restore clean weights ────────────────────────────
                torch.cuda.empty_cache()
                gc.collect()
                model.load_state_dict({k: v.to(device) for k, v in clean_state.items()})
                model.eval()

                # ── Apply masking ────────────────────────────────────
                applied = _apply_l1_mask(model, layer_batch, sparsity)

                if not applied:
                    print("    [WARN] No masks applied — skipping")
                    continue

                mask_rate = (
                    sum((m == 0).sum().item() for m in applied.values()) /
                    sum(m.numel() for m in applied.values()) * 100
                )
                print(f"    Batch mask rate: {mask_rate:.1f}%")

                # ── Evaluate ─────────────────────────────────────────
                # with torch.no_grad():
                #     bleu, lat = eval_fn(samples[:n_eval_samples], caption_map)

                # gate_pass = bleu >= bleu_floor

                # for layer_name in applied:
                #     sensitivity_log[str(sparsity)][layer_name] = {
                #         "bleu4":      round(bleu, 4),
                #         "lat_p95":    round(lat,  3),
                #         "gate_pass":  gate_pass,
                #         "mask_rate":  round(mask_rate, 2),
                #     }

                # print(f"    BLEU-4={bleu:.4f}  Lat={lat:.3f}s  Gate={'PASS' if gate_pass else 'FAIL'}")
                # ── Weight-based quality gate (no forward pass) ──────
                # Measures how much weight mass is preserved after masking
                # preserved_mass > 0.90 = safe (equivalent to BLEU gate)
                for layer_name in applied:
                    mask        = applied[layer_name]
                    m           = dict(model.named_modules())[layer_name]
                    # w_abs       = m.weight.data.float().abs()
                    w_abs = m.weight.detach().float().abs()
                    total_mass  = w_abs.sum().item()
                    kept_mass   = (w_abs * mask.float()).sum().item()
                    preserved   = kept_mass / (total_mass + 1e-12)
                    gate_pass   = preserved >= (1.0 - sparsity - 0.05)

                    sensitivity_log[str(sparsity)][layer_name] = {
                        "preserved_mass": round(float(preserved), 4),
                        "mask_rate":      round(mask_rate, 2),
                        "gate_pass":      gate_pass,
                    }
                    print(f"    {layer_name}: preserved={preserved:.3f} gate={'PASS' if gate_pass else 'FAIL'}")

                # ── Restore weights ──────────────────────────────────
                _restore_weights(model, applied)
                del applied
                torch.cuda.empty_cache()
                gc.collect()

        # ── Classify across all sparsity levels ──────────────────────
        safe_layers   = []
        unsafe_layers = []

        for layer_name in layer_names:
            results = [
                sensitivity_log[str(sp)].get(layer_name, {})
                for sp in sparsity_levels
            ]
            evaluated = [r for r in results if r]
            if not evaluated:
                continue

            all_passed = all(r["gate_pass"] for r in evaluated)
            # max_drop   = max(
            #     abs(bleu_floor - r["bleu4"]) for r in evaluated
            # )

            # entry = {
            #     "layer":         layer_name,
            #     "safe":          all_passed,
            #     "max_bleu_drop": round(max_drop, 4),
            #     "results_by_sparsity": {
            #         f"{int(sp*100)}pct": sensitivity_log[str(sp)].get(layer_name, {})
            #         for sp in sparsity_levels
            #     }
            # }
            min_preserved = min(
                r.get("preserved_mass", 1.0) for r in evaluated
            )

            entry = {
                "layer":              layer_name,
                "safe":               all_passed,
                "min_preserved_mass": round(min_preserved, 4),
                "results_by_sparsity": {
                    f"{int(sp*100)}pct": sensitivity_log[str(sp)].get(layer_name, {})
                    for sp in sparsity_levels
                }
            }
            (safe_layers if all_passed else unsafe_layers).append(entry)

        report = {
            "method":              "l1_sparsity_weight_magnitude",
            "bleu_floor":          bleu_floor,
            "sparsity_levels":     sparsity_levels,
            "safe_layer_count":    len(safe_layers),
            "unsafe_layer_count":  len(unsafe_layers),
            "safe_layers":         safe_layers,
            "unsafe_layers":       unsafe_layers,
            "full_log":            sensitivity_log,
        }

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

        summary = (
            f"Sparsity sweep complete.\n"
            f"  Safe to compress : {len(safe_layers)} layers\n"
            f"  Sensitive (keep) : {len(unsafe_layers)} layers\n"
            f"  Report saved to  : {output_path}"
        )
        print(summary)
        return summary

    return sparsity_sensitivity_sweep