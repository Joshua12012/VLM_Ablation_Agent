"""
Tool: js_divergence_tool.py

WHAT JS DIVERGENCE MEASURES HERE:
    JS(P || Q) where:
        P = output probability distribution with original weights   (baseline)
        Q = output probability distribution with layer ZEROED OUT   (ablated)

    JS is symmetric and bounded [0, 1].
    Ablation (zeroing the layer) is the correct test for JS because:
    - KL diverges to infinity when Q has zeros — JS never does
    - Zeroing = most extreme possible change to a layer
    - JS measures how much the output distribution collapses when layer is removed

    High JS = layer is critical, removing it destroys the output.
    Low JS  = layer is dispensable, output survives without it.
"""

import numpy as np
import torch
import torch.nn.functional as F
import json
from scipy.spatial.distance import jensenshannon
from langchain.tools import tool
from pydantic import BaseModel, Field
from typing import List



# if p=q then JS=0, if p and q are vert different then js =1
def _js(P, Q):
    eps = 1e-12
    P   = np.clip(P, eps, 1)
    Q   = np.clip(Q, eps, 1)
    return float(jensenshannon(P, Q, base=2))   # already in [0,1], no squaring needed

# reduces the (1, seq_len, vocab_size) -> (mean of vocab)
def _get_output_probs(model, inputs):
    """One forward pass → output probability distribution over vocab [vocab_size]."""
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits                 # [1, seq_len, vocab]
    probs  = F.softmax(logits, dim=-1)      # → probabilities
    probs  = probs.mean(dim=1).squeeze(0)   # avg over seq → [vocab]
    return probs.cpu().float().numpy()



class JSInput(BaseModel):
    layer_names:  List[str] = Field(description="Layer names to ablate")
    n_samples:    int       = Field(default=1)
    js_threshold: float     = Field(default=0.1)
    output_path:  str       = Field(default="js_divergence_report.json")



def make_js_tool(model, processor, images, image_dir):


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

    @tool("js_divergence_ablation", args_schema=JSInput)
    def js_divergence_ablation(
        layer_names,
        n_samples    = 1,
        js_threshold = 0.1,
        output_path  = "js_divergence_report.json"
    ) -> str:
    

        model.eval()
        module_dict = dict(model.named_modules())
        log         = {}
        eval_images = images[:n_samples]

        print(f"[js] Building inputs for {len(eval_images)} image(s)...")
        all_inputs = [_build_inputs(img) for img in eval_images]
        print(f"[js] Inputs ready. Scoring {len(layer_names)} layers...")

        for i, name in enumerate(layer_names):
            print(f"[js] {i+1}/{len(layer_names)} {name}")

            if name not in module_dict:
                print(f"  [SKIP] not in model")
                continue

            m = module_dict[name]
            if not hasattr(m, "weight") or m.weight is None:
                print(f"  [SKIP] no weight")
                continue

            # baseline probabilities
            baseline_probs = [_get_output_probs(model, inp) for inp in all_inputs]

            # zero out the weights
            original = m.weight.data.clone()
            m.weight.data.zero_()

            # ablated probs
            ablated_probs = [_get_output_probs(model, inp) for inp in all_inputs]

            # restore the weights after capturing ablated probs
            m.weight.data.copy_(original)

            # avg js over all samples
            js= float(np.mean([
                _js(p, q)
                for p, q in zip(baseline_probs, ablated_probs) # used to pair both the probs lists
            ]))

            critical = js > js_threshold
            
            interp   = (
                "dispensable" if js < 0.3 else
                "moderate"    if js < 0.6 else
                "important"   if js < 0.8 else
                "critical"
            )

            log[name] = {
                "js_divergence":  round(js, 6),
                "critical":       critical,
                "interpretation": interp,
                "threshold":      js_threshold,
            }
            print(f"  JS={js:.5f} | {interp}")

        # ── Classify and save ─────────────────────────────────────────
        dispensable = [k for k, v in log.items() if v["interpretation"] == "dispensable"]
        moderate    = [k for k, v in log.items() if v["interpretation"] == "moderate"]
        important   = [k for k, v in log.items() if v["interpretation"] == "important"]
        critical    = [k for k, v in log.items() if v["interpretation"] == "critical"]
        ranked      = sorted(log.items(), key=lambda x: x[1]["js_divergence"], reverse=True)

        report = {
            "method":             "js_divergence_output_ablation",
            "unit":               "js_distance [0,1]",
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