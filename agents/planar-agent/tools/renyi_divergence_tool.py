"""
Tool: renyi_divergence_tool.py

WHAT RÉNYI DIVERGENCE MEASURES HERE:
    D_α(P || Q) over output probability distributions.

    P = softmax(logits) with original weights        ← baseline
    Q = softmax(logits) with perturbed weights       ← after noise

    High α amplifies tail differences — catches outlier fragility
    that KL misses. Best signal for INT8/INT4 quantization risk.

    ALPHA GUIDE:
        α = 0.5  → Distribution overlap (Bhattacharyya-related)
        α = 1.0  → Recovers KL divergence exactly
        α = 2.0  → Tail/outlier fragility — best for quantization risk
        α = 5.0  → Extreme tail sensitivity
"""

import numpy as np
import torch
import torch.nn.functional as F
import json
from langchain.tools import tool
from pydantic import BaseModel, Field
from typing import List


# 
def _renyi(P, Q, alpha):
    eps = 1e-12
    P   = np.clip(P, eps, 1)
    Q   = np.clip(Q, eps, 1)
    if abs(alpha - 1.0) < 1e-6:                              # limit → KL
        return float(np.sum(P * np.log(P / Q)))
    term = np.sum((P ** alpha) * (Q ** (1.0 - alpha)))
    return float((1.0 / (alpha - 1.0)) * np.log(max(term, eps)))


def _get_output_probs(model, inputs):
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits                 # [1, seq_len, vocab]
    probs  = F.softmax(logits, dim=-1)      # → probabilities
    probs  = probs.mean(dim=1).squeeze(0)   # avg over seq → [vocab]
    return probs.cpu().float().numpy()



class RenyiInput(BaseModel):
    layer_names:    List[str]   = Field(description="Layer names to analyse")
    noise_scale:    float       = Field(default=0.01)
    n_samples:      int         = Field(default=1)
    alpha_values:   List[float] = Field(default=[0.5, 1.0, 2.0, 5.0])
    tail_threshold: float       = Field(default=0.5)
    output_path:    str         = Field(default="renyi_divergence_report.json")



def make_renyi_tool(model, processor, images, image_dir):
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

    @tool("renyi_divergence_analysis", args_schema=RenyiInput)
    def renyi_divergence_analysis(
        layer_names,
        noise_scale    = 0.01,
        n_samples      = 1,
        alpha_values   = [0.5, 1.0, 2.0, 5.0],
        tail_threshold = 0.5,
        output_path    = "renyi_divergence_report.json"
    ) -> str:
        """Rényi divergence over output distributions — tail/outlier fragility."""

        model.eval()
        module_dict = dict(model.named_modules())
        log         = {}
        alphas      = sorted(set(list(alpha_values) + [2.0]))
        eval_images = images[:n_samples]

        #Build inputs ONCE — reused for every layer
        print(f"[renyi] Building inputs for {len(eval_images)} image(s)...")
        all_inputs = [_build_inputs(img) for img in eval_images]
        print(f"[renyi] Inputs ready. Scoring {len(layer_names)} layers...")

        #Baseline probs — original weights
        baseline_probs = [_get_output_probs(model, inp) for inp in all_inputs]
        for i, name in enumerate(layer_names):
            print(f"[renyi] {i+1}/{len(layer_names)} {name}")

            if name not in module_dict:
                print(f"  [SKIP] not in model")
                continue

            m = module_dict[name]
            if not hasattr(m, "weight") or m.weight is None:
                print(f"  [SKIP] no weight")
                continue

            #Perturb this layer's weights
            original = m.weight.data.clone()
            noise    = torch.randn_like(m.weight) * noise_scale * m.weight.float().std()
            m.weight.data.add_(noise.to(dtype=m.weight.dtype))

            #Perturbed probs — same inputs, perturbed layer
            perturbed_probs = [_get_output_probs(model, inp) for inp in all_inputs]

            #Restore immediately
            m.weight.data.copy_(original)

            #Rényi at each alpha, averaged over samples
            prof = {
                str(a): round(float(np.mean([
                    _renyi(p, q, a)
                    for p, q in zip(baseline_probs, perturbed_probs)
                ])), 6)
                for a in alphas
            }

            r2        = prof.get("2.0", 0.0)
            r1        = prof.get("1.0", 0.0)
            deceptive = (r1 < tail_threshold * 0.5) and (r2 > tail_threshold)

            log[name] = {
                "sensitivity_profile":  prof,
                "renyi_alpha2":         r2,
                "quantization_risk":    bool(r2 > tail_threshold),
                "deceptive_safety":     deceptive,
                "recommended_min_bits": (
                    "INT4" if r2 < 0.1 else
                    "INT8" if r2 < 0.5 else
                    "FP16" if r2 < 1.5 else
                    "FP32"
                ),
            }
            flag = " ← DECEPTIVE" if deceptive else ""
            print(f"  alpha2={r2:.4f} | {log[name]['recommended_min_bits']}{flag}")

        # classify and save
        safe_int4 = [k for k, v in log.items() if v["recommended_min_bits"] == "INT4"]
        safe_int8 = [k for k, v in log.items() if v["recommended_min_bits"] == "INT8"]
        need_fp16 = [k for k, v in log.items() if v["recommended_min_bits"] == "FP16"]
        need_fp32 = [k for k, v in log.items() if v["recommended_min_bits"] == "FP32"]
        deceptive = [k for k, v in log.items() if v["deceptive_safety"]]
        ranked    = sorted(log.items(), key=lambda x: x[1]["renyi_alpha2"], reverse=True)

        report = {
            "method":              "renyi_divergence_output_distribution",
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