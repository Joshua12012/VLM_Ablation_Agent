"""
Tool: nni_sparsity_tool.py

WHAT THIS MEASURES:
    For each layer at each sparsity level:
        1. Apply L1 mask (zero out smallest weights)
        2. Run image through model → get output probabilities
        3. Restore weights
        4. Compare output probabilities: baseline vs pruned
        5. JS distance tells us how much the output changed

    High JS after pruning = layer is sensitive, pruning hurts output.
    Low JS after pruning  = layer is safe to prune at that sparsity.
"""

import torch
import torch.nn.functional as F
import gc
import json
import numpy as np
from typing import List
from scipy.spatial.distance import jensenshannon
from langchain.tools import tool
from pydantic import BaseModel, Field



def _js(P, Q):
    """JS distance between two probability distributions. Range [0, 1]."""
    eps = 1e-12
    P   = np.clip(P, eps, 1)
    Q   = np.clip(Q, eps, 1)
    return float(jensenshannon(P, Q, base=2))


def _get_output_probs(model, inputs):
    """One forward pass → output probability distribution [vocab_size]."""
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits                 # [1, seq_len, vocab]
    probs  = F.softmax(logits, dim=-1)      # → probabilities
    probs  = probs.mean(dim=1).squeeze(0)   # avg over seq → [vocab]
    return probs.cpu().float().numpy()




def _apply_l1_mask(model, layer_names, sparsity):
    """Zero out the smallest `sparsity` fraction of weights by L1 norm."""
    module_dict = dict(model.named_modules())
    applied     = {}

    for name in layer_names:
        if name not in module_dict:
            continue
        m = module_dict[name]
        if not hasattr(m, "weight") or m.weight is None:
            continue

        w      = m.weight.data
        scores = w.float().abs().flatten()
        k      = int(scores.numel() * sparsity)
        if k == 0:
            continue

        threshold        = scores.kthvalue(k).values.item()
        mask             = (w.float().abs() > threshold).to(dtype=w.dtype)
        m._orig_weight   = w.clone()
        m.weight.data    = (w.float() * mask.float()).to(dtype=w.dtype)
        applied[name]    = mask

        zeros = int((mask == 0).sum().item())
        print(f"    {name}: {zeros}/{mask.numel()} ({zeros/mask.numel()*100:.1f}% masked)")

    return applied


def _restore_weights(model, applied):
    """Restore weights that were masked."""
    module_dict = dict(model.named_modules())
    for name in applied:
        m = module_dict.get(name)
        if m and hasattr(m, "_orig_weight"):
            m.weight.data = m._orig_weight
            del m._orig_weight



class SparsityInput(BaseModel):
    layer_names:     List[str]   = Field(description="Layer names to sweep")
    sparsity_levels: List[float] = Field(default=[0.1, 0.3, 0.5])
    n_samples:       int         = Field(default=1)
    js_threshold:    float       = Field(default=0.1, description="JS distance above which pruning is considered harmful")
    bleu_floor:      float       = Field(default=0.8)
    n_eval_samples:  int         = Field(default=1)
    output_path:     str         = Field(default="sparsity_sensitivity_report.json")



def make_sparsity_tool(model, processor, images, image_dir, clean_state, device):
    def _build_inputs(image_name):
        from PIL import Image as PILImage
        import os

        model_device = next(model.parameters()).device
        target_dtype = model.model.text_model.layers[0].self_attn.q_proj.weight.dtype

        image  = PILImage.open(os.path.join(image_dir, image_name)).convert("RGB")
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": "Describe this image in one small sentence."}
            ]}],
            add_generation_prompt=True
        )
        inputs = processor(text=prompt, images=[image], return_tensors="pt")
        return {
            k: v.to(device=model_device, dtype=target_dtype) if v.is_floating_point()
               else v.to(model_device)
            for k, v in inputs.items()
        }

    @tool("sparsity_sensitivity_sweep", args_schema=SparsityInput)
    def sparsity_sensitivity_sweep(
        layer_names,
        sparsity_levels = [0.1, 0.3, 0.5],
        n_samples       = 1,
        js_threshold    = 0.1,
        bleu_floor      = 0.8,
        n_eval_samples  = 1,
        output_path     = "sparsity_sensitivity_report.json",
    ) -> str:

        model.eval()
        log         = {}
        eval_images = images[:n_samples]

        # ── Build inputs ONCE — reused for every layer + sparsity ─────
        print(f"[sparsity] Building inputs for {len(eval_images)} image(s)...")
        all_inputs = [_build_inputs(img) for img in eval_images]

        # ── Baseline probs — clean model ──────────────────────────────
        print(f"[sparsity] Getting baseline probs...")
        baseline_probs = [_get_output_probs(model, inp) for inp in all_inputs]
        print(f"[sparsity] Baseline ready. Scoring {len(layer_names)} layers x {len(sparsity_levels)} sparsity levels...")

        for i, name in enumerate(layer_names):
            print(f"\n[sparsity] Layer {i+1}/{len(layer_names)}: {name}")
            log[name] = {}

            for sparsity in sparsity_levels:
                # ── Apply L1 mask to this layer ───────────────────────
                applied = _apply_l1_mask(model, [name], sparsity)

                if not applied:
                    print(f"  sp={sparsity:.0%} [SKIP] mask not applied")
                    continue

                # ── Pruned probs — same inputs, pruned layer ──────────
                pruned_probs = [_get_output_probs(model, inp) for inp in all_inputs]

                # ── Restore immediately ───────────────────────────────
                _restore_weights(model, applied)
                gc.collect()

                # ── JS between baseline and pruned output ─────────────
                js       = float(np.mean([
                    _js(p, q)
                    for p, q in zip(baseline_probs, pruned_probs)
                ]))
                safe     = js < js_threshold

                log[name][str(sparsity)] = {
                    "js_distance": round(js, 6),
                    "safe":        safe,
                }
                print(f"  sp={sparsity:.0%} JS={js:.5f} | {'SAFE' if safe else 'SENSITIVE'}")

        # ── Classify: safe up to which sparsity level? ────────────────
        results     = []
        safe_layers = []
        keep_layers = []

        for name in layer_names:
            if name not in log:
                continue

            scores        = log[name]
            safe_up_to    = 0.0
            for sp in sorted(sparsity_levels):
                entry = scores.get(str(sp), {})
                if entry.get("safe", False):
                    safe_up_to = sp
                else:
                    break   # stop at first failure

            recommendation = (
                "COMPRESS" if safe_up_to >= 0.3 else
                "CAUTION"  if safe_up_to >= 0.1 else
                "KEEP"
            )

            entry = {
                "layer":           name,
                "safe_up_to":      safe_up_to,
                "recommendation":  recommendation,
                "scores":          scores,
            }
            results.append(entry)
            (safe_layers if recommendation != "KEEP" else keep_layers).append(name)
            print(f"  → {name}: safe_up_to={safe_up_to:.0%} | {recommendation}")

        report = {
            "method":          "sparsity_output_js_sensitivity",
            "js_threshold":    js_threshold,
            "sparsity_levels": sparsity_levels,
            "compress_count":  len(safe_layers),
            "keep_count":      len(keep_layers),
            "compress_layers": safe_layers,
            "keep_layers":     keep_layers,
            "ranked":          sorted(results, key=lambda x: x["safe_up_to"], reverse=True),
            "layers":          log,
        }
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

        top = max(results, key=lambda x: x["safe_up_to"]) if results else None
        return (
            f"Sparsity done. Compress={len(safe_layers)} Keep={len(keep_layers)}\n"
            f"Most compressible: {top['layer']} (safe up to {top['safe_up_to']:.0%})\n"
            f"Saved: {output_path}"
        ) if top else f"Sparsity done. No results. Saved: {output_path}"

    return sparsity_sensitivity_sweep