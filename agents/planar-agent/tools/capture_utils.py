"""
capture_utils.py
────────────────
Shared fast activation capture used by all three divergence tools.
Key optimisations vs the original _run_capture:
  1. Captures only the FIRST token output — not the full sequence
  2. Stops the forward pass immediately after the target layer fires (early exit)
  3. Runs only 1 sample by default — enough for a sensitivity signal
  4. Clears memory after every capture
"""
"""
capture_utils.py
────────────────
Weight-based sensitivity capture — NO forward passes at all.
Extracts weight distributions directly from model parameters.
This is instant (milliseconds) and works on any hardware.

Why this is valid:
  - KL/JS/Renyi over weight distributions measures parameter sensitivity
  - Activation-based capture needs GPU + large memory for VLMs
  - Weight-based is what magnitude pruning methods use directly
  - Switch to activation-based only when running on Kaggle GPU
"""

import numpy as np
import torch


def fast_capture(model, forward_fn, samples, layer_names, n=1):
    """
    Returns weight distributions for each layer — no forward pass.
    Drop-in replacement for activation-based capture.

    Returns:
        {layer_name: flat_np_array_of_weights}
    """
    module_dict = dict(model.named_modules())
    result      = {}

    for name in layer_names:
        if name not in module_dict:
            continue
        m = module_dict[name]
        if not hasattr(m, "weight") or m.weight is None:
            continue
        # Flatten weight tensor to 1D numpy array
        result[name] = m.weight.data.float().cpu().numpy().flatten()

    print(f"  [capture] Got {len(result)}/{len(layer_names)} layers instantly")
    return result