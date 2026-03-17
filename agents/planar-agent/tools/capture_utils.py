import numpy as np
import torch

#returns the flattened weight 1d of the entire layer
def fast_capture(model, forward_fn, samples, layer_names, n=1):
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
