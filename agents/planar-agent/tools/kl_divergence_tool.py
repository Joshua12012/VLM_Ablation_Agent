"""
Tool: kl_divergence_tool.py

WHAT KL DIVERGENCE MEASURES HERE:
    D_KL(P || Q) where:
        P = output probability distribution with original weights  (baseline)
        Q = output probability distribution with perturbed weights (after noise)

    KL measures average information lost when P is approximated by Q.
    Asymmetric — P is always the reference (baseline).
    Units = bits (when using log base 2).

    High KL = layer is sensitive, output changes a lot under perturbation.
    Low KL  = layer is safe to compress.
"""

import numpy as np
import torch
import torch.nn.functional as F
import json
from langchain.tools import tool
from pydantic import BaseModel, Field
from typing import List



# clamps the P&Q is returning the
def _kl_bits(P, Q):
    eps = 1e-12
    P   = np.clip(P, eps, 1)
    Q   = np.clip(Q, eps, 1)
    return float(np.sum(P * np.log2(P / Q)))


def _get_output_probs(model, inputs):
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits                 # [1, seq_len, vocab]
    probs  = F.softmax(logits, dim=-1)      # → probabilities
    probs  = probs.mean(dim=1).squeeze(0)   # avg over seq → [vocab]
    return probs.cpu().float().numpy()


class KLInput(BaseModel):
    layer_names:    List[str] = Field(description="Layer names to score")
    noise_scale:    float     = Field(default=0.01)
    n_samples:      int       = Field(default=1)
    bits_threshold: float     = Field(default=0.05)
    output_path:    str       = Field(default="kl_divergence_report.json")


def make_kl_tool(model, processor, images, image_dir):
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

    @tool("kl_divergence_analysis", args_schema=KLInput)
    def kl_divergence_analysis(
        layer_names,
        noise_scale    = 0.01,
        n_samples      = 1,
        bits_threshold = 0.05,
        output_path    = "kl_divergence_report.json") -> str:

        model.eval()
        module_dict = dict(model.named_modules())
        log         = {}
        eval_images = images[:n_samples]

        #Build inputs ONCE — reused for every layer
        print(f"[kl] Building inputs for {len(eval_images)} image(s)...")
        all_inputs = [_build_inputs(img) for img in eval_images]
        print(f"[kl] Inputs ready. Scoring {len(layer_names)} layers...")

        for i, name in enumerate(layer_names):
            print(f"[kl] {i+1}/{len(layer_names)} {name}")

            if name not in module_dict:
                print(f"  [SKIP] not in model")
                continue

            m = module_dict[name]
            if not hasattr(m, "weight") or m.weight is None:
                print(f"  [SKIP] no weight")
                continue

            #Baseline probs-original weights
            baseline_probs = [_get_output_probs(model, inp) for inp in all_inputs]

            #Perturb this layer's weights
            original = m.weight.data.clone()
            noise    = torch.randn_like(m.weight) * noise_scale * m.weight.float().std()
            m.weight.data.add_(noise.to(dtype=m.weight.dtype))

            #Perturbed probs—same inputs, perturbed layer
            perturbed_probs = [_get_output_probs(model, inp) for inp in all_inputs]

            #Restore immediately
            m.weight.data.copy_(original)

            #KL averaged over samples
            bits = float(np.mean([
                _kl_bits(p, q)
                for p, q in zip(baseline_probs, perturbed_probs)
            ]))
            sensitive = bits > bits_threshold

            log[name] = {
                "kl_bits":   round(bits, 6),
                "sensitive": sensitive,
                "threshold": bits_threshold,
            }
            print(f"  KL={bits:.5f} bits | sensitive={sensitive}")

        #Classify and save
        safe   = [k for k, v in log.items() if not v["sensitive"]]
        risky  = [k for k, v in log.items() if     v["sensitive"]]
        ranked = sorted(log.items(), key=lambda x: x[1]["kl_bits"], reverse=True)

        report = {
            "method":                "kl_divergence_output_distribution",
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