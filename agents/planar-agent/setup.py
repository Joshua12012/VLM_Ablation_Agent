"""
setup.py
────────
Direct transplant of your Kaggle notebook cells — nothing rewritten.
Wraps everything in build_context() so run.py can call it in one line.
"""

import os
import json
import time
import torch
import pandas as pd
from PIL import Image
from dataclasses import dataclass
from typing import List, Dict, Callable, Tuple
from transformers import AutoProcessor, AutoModelForImageTextToText
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


# ── Your exact Kaggle paths — only edit these ─────────────────────────────────
MODEL_ID      = r"HuggingFaceTB/SmolVLM-Instruct"
BASELINE_PATH = r"data/baseline.json"
IMAGE_DIR     = r"data/flickr30k_images_dataset/flickr30k_images"
CAPTIONS_CSV  = r"data/flickr30k_images_dataset/results.csv"
EVAL_LIMIT    = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class AgentContext:
    model:         torch.nn.Module
    processor:     object
    device:        str
    images:        List[str]
    caption_map:   Dict[str, List[str]]
    linear_layers: List[str]
    baseline:      Dict
    clean_state:   Dict
    forward_fn:    Callable
    embedding_fn:  Callable
    target_fn:     Callable
    eval_fn:       Callable
    BLEU_FLOOR:    float
    LAT_CEIL:      float


def build_context() -> AgentContext:

    # ── Cell 1: model loading (your exact code) ───────────────────────
# ── Cell 1: save on first run, load from disk every time after ────
    LOCAL_MODEL_DIR = "./smolvlm_local"   # ← stored here on your PC

    if os.path.isdir(LOCAL_MODEL_DIR) and os.listdir(LOCAL_MODEL_DIR):
        # Already on disk — load directly, no internet needed
        print(f"[setup] Loading from local dir: {LOCAL_MODEL_DIR}")
        processor = AutoProcessor.from_pretrained(LOCAL_MODEL_DIR)
        model = AutoModelForImageTextToText.from_pretrained(
            LOCAL_MODEL_DIR,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,   # loads one layer at a time → less RAM spike
        )
    else:
        # First run only — download and save to disk
        print(f"[setup] First run: downloading {MODEL_ID} ...")
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        print(f"[setup] Saving to {LOCAL_MODEL_DIR} ...")
        model.save_pretrained(LOCAL_MODEL_DIR)
        processor.save_pretrained(LOCAL_MODEL_DIR)
        print(f"[setup] Saved.")

    model.eval()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"[setup] Model ready | dtype: {next(model.parameters()).dtype}")

    # ── Cell 2: baseline loading (your exact code) ────────────────────
    with open(BASELINE_PATH,'r') as f:
        baseline = json.load(f)
    BLEU_FLOOR = baseline["bleu4_floor"]
    LAT_CEIL   = baseline["lat_ceiling"]

    # ── Cell 3: dataset loading (your exact code) ─────────────────────
    df = pd.read_csv(CAPTIONS_CSV, sep="|", header=0)
    df.columns       = [c.strip() for c in df.columns]
    df["image_name"] = df["image_name"].str.strip()
    df["comment"]    = df["comment"].astype(str).str.strip()
    caption_map = df.groupby("image_name")["comment"].apply(list).to_dict()
    images = [
        name for name in sorted(caption_map)
        if os.path.isfile(os.path.join(IMAGE_DIR, name))
    ][:EVAL_LIMIT]
    print(f"Images loaded: {len(images)}")

    # ── Cell 4: get_caption (your exact code) ─────────────────────────
    def get_caption(image_path: str) -> Tuple[str, float]:
        image = Image.open(image_path).convert("RGB")
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": "Describe this image in one small sentence."}
            ]}],
            add_generation_prompt=True
        )
        inputs = processor(text=prompt, images=[image], return_tensors="pt")
        # target_dtype = model.model.text_model.layers[0].self_attn.q_proj.weight.dtype
        target_dtype = model.model.text_model.layers[0].self_attn.q_proj.weight.dtype
        # ADD these two lines right after it:
        model_device = next(model.parameters()).device   # ← get actual model device
        inputs = {
            k: v.to(device=model_device, dtype=target_dtype) if v.is_floating_point()
            else v.to(model_device)                         # ← use model_device not DEVICE
            for k, v in inputs.items()
        }
        # inputs = {
        #     k: v.to(device=DEVICE, dtype=target_dtype) if v.is_floating_point()
        #        else v.to(DEVICE)
        #     for k, v in inputs.items()
        # }
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=64,
                                 do_sample=False, use_cache=False)
        latency = time.time() - t0
        caption = processor.decode(
            out[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()
        return caption, latency

    # ── Cell 5: eval_bleu (your exact code) ──────────────────────────
    def eval_bleu(images: List[str], caption_map: Dict) -> Tuple[float, float]:
        smoother = SmoothingFunction().method1
        scores, latencies = [], []
        for name in images:
            caption, latency = get_caption(os.path.join(IMAGE_DIR, name))
            hyp = caption.lower().split()
            ref = [r.lower().split() for r in caption_map[name]]
            scores.append(sentence_bleu(ref, hyp, weights=(.25, .25, .25, .25),
                                        smoothing_function=smoother))
            latencies.append(latency)
        bleu4   = sum(scores) / len(scores)
        lat_p95 = sorted(latencies)[int(len(latencies) * 0.95)]
        return bleu4, lat_p95

    # ── Cell 6: linear_layers (your exact code) ───────────────────────
    linear_layers = [
        "model.text_model." + name
        for name, module in model.model.text_model.named_modules()
        if isinstance(module, torch.nn.Linear) and "lm_head" not in name
    ]
    print(f"Total decoder linear layers: {len(linear_layers)}")

    # ── Extra: 3 new bridge functions the agent tools need ────────────
    # These are thin wrappers — they just adapt your existing functions
    # to the signatures the tools expect. No logic changes.

    clean_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    def forward_fn(image_name: str):
        """Runs one forward pass. Tools call this per sample."""
        get_caption(os.path.join(IMAGE_DIR, image_name))

    def embedding_fn(image_name: str) -> torch.Tensor:
        """Returns input embeddings. Only used by Captum tool."""
        image = Image.open(os.path.join(IMAGE_DIR, image_name)).convert("RGB")
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": "Describe this image in one small sentence."}
            ]}],
            add_generation_prompt=True
        )
        inputs = processor(text=prompt, images=[image], return_tensors="pt")
        target_dtype = model.model.text_model.layers[0].self_attn.q_proj.weight.dtype
        inputs = {
            k: v.to(device=DEVICE, dtype=target_dtype) if v.is_floating_point()
               else v.to(DEVICE)
            for k, v in inputs.items()
        }
        with torch.no_grad():
            embeds = model.model.get_input_embeddings()(inputs["input_ids"])
        return embeds  # [1, seq_len, hidden_dim]

    def target_fn(image_name: str) -> int:
        """Returns first token of first reference caption. Used by Captum."""
        tokens = processor.tokenizer(caption_map[image_name][0], return_tensors="pt")
        return int(tokens["input_ids"][0][0].item())

    def eval_fn(image_names: List[str], cap_map: Dict) -> Tuple[float, float]:
        """Direct wrapper around your eval_bleu."""
        return eval_bleu(image_names, cap_map)

    return AgentContext(
        model=model, processor=processor, device=DEVICE,
        images=images, caption_map=caption_map,
        linear_layers=linear_layers, baseline=baseline,
        clean_state=clean_state,
        forward_fn=forward_fn, embedding_fn=embedding_fn,
        target_fn=target_fn, eval_fn=eval_fn,
        BLEU_FLOOR=BLEU_FLOOR, LAT_CEIL=LAT_CEIL,
    )