# """
# run.py
# ──────
# The only file you execute. Does 4 things:
#   1. Loads everything from setup.py
#   2. Builds the tools and agent
#   3. Sends the analysis request
#   4. Streams steps live so you can see what the agent is doing

# Run with:
#     export GROQ_API_KEY="gsk_..."
#     export LANGCHAIN_API_KEY="ls_..."   # for LangSmith tracing (free)
#     python run.py
# """

# import os
# import json
# from setup import build_context
# from planner import build_tools, create_ablation_agent

# # ── 1. Load everything ────────────────────────────────────────────────────────
# ctx = build_context()

# # ── 2. Pick layers to analyse (change slice as needed) ───────────────────────
# target_layers = ctx.linear_layers[:12]

# # ── 3. Build tools + agent ───────────────────────────────────────────────────
# tools = build_tools(
#     model        = ctx.model,
#     forward_fn   = ctx.forward_fn,
#     embedding_fn = ctx.embedding_fn,
#     target_fn    = ctx.target_fn,
#     eval_fn      = ctx.eval_fn,
#     clean_state  = ctx.clean_state,
#     samples      = ctx.images,
#     caption_map  = ctx.caption_map,
#     device       = ctx.device,
# )
# agent = create_ablation_agent(tools)

# # ── 4. Run and stream steps ───────────────────────────────────────────────────
# config = {"configurable": {"thread_id": "run-1"}}

# message = f"""
# Run full sensitivity analysis on: {target_layers}
# KL threshold: 0.05 bits
# JS threshold: 0.1
# Rényi tail threshold: 0.5
# Baseline BLEU-4: {ctx.baseline['bleu4_floor']}
# Save all reports to current directory.
# """

# print("\n── AGENT RUNNING ────────────────────────────────────────────────")

# for step in agent.stream(
#     {"messages": [("user", message)]},
#     config=config,
#     stream_mode="values",
# ):
#     last = step.get("messages", [])[-1] if step.get("messages") else None
#     if last is None:
#         continue

#     # Tool call — agent chose a tool
#     if hasattr(last, "tool_calls") and last.tool_calls:
#         for tc in last.tool_calls:
#             print(f"\n TOOL CALL : {tc['name']}")
#             args = {k: v for k, v in tc["args"].items() if k != "layer_names"}
#             print(f"  args      : {args}")
#             layers = tc["args"].get("layer_names", [])
#             print(f"  layers    : {layers[:2]}{'...' if len(layers) > 2 else ''}")

#     # Tool result — what came back
#     elif hasattr(last, "name") and last.name:
#         print(f"\n TOOL RESULT : {last.name}")
#         print(f"  {str(last.content)[:300]}")

#     # Final answer
#     elif hasattr(last, "content") and isinstance(last.content, str) and last.content.strip():
#         if not hasattr(last, "tool_calls"):
#             print(f"\n── FINAL ANSWER ─────────────────────────────────────────────")
#             print(last.content)

# # ── 5. Print saved report summaries ──────────────────────────────────────────
# print("\n── SAVED REPORTS ────────────────────────────────────────────────")
# for fname in ["kl_divergence_report.json", "js_divergence_report.json",
#               "renyi_divergence_report.json", "unified_compression_report.json"]:
#     if os.path.exists(fname):
#         with open(fname) as f:
#             d = json.load(f)
#         print(f"\n{fname}")
#         for k, v in d.items():
#             if not isinstance(v, (dict, list)):
#                 print(f"  {k}: {v}")



# new run.py file
"""
run.py
──────
Fixed pipeline: tools run sequentially and FINISH before agent synthesizes.

Run:
    set GROQ_API_KEY=gsk_...
    set LANGCHAIN_API_KEY=ls_...
    python run.py
"""

import os
import json
from setup import build_context
from planner import build_tools, create_ablation_agent

# ── Direct tool imports — called in guaranteed order, not by agent ────────────
from tools.kl_divergence_tool     import make_kl_tool
from tools.js_divergence_tool     import make_js_tool
from tools.renyi_divergence_tool  import make_renyi_tool
from tools.captum_conductance_tool import make_conductance_tool
from tools.nni_sparsity_tool      import make_sparsity_tool
from tools.merge_report_tool     import merge_analysis_reports


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

N_LAYERS        = 24
KL_THRESHOLD    = 0.05
JS_THRESHOLD    = 0.1
RENYI_THRESHOLD = 0.5
SAVE_DIR        = "."

KL_PATH          = os.path.join(SAVE_DIR, "kl_divergence_report.json")
JS_PATH          = os.path.join(SAVE_DIR, "js_divergence_report.json")
RENYI_PATH       = os.path.join(SAVE_DIR, "renyi_divergence_report.json")
CONDUCTANCE_PATH = os.path.join(SAVE_DIR, "conductance_report.json")
SPARSITY_PATH    = os.path.join(SAVE_DIR, "sparsity_sensitivity_report.json")
MERGED_PATH      = os.path.join(SAVE_DIR, "unified_compression_report.json")


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Setup
# ─────────────────────────────────────────────────────────────────────────────
# ADD this right after ctx = build_context()
import psutil
ram = psutil.virtual_memory()
print(f"Available RAM: {ram.available / 1e9:.1f} GB / {ram.total / 1e9:.1f} GB total")
print(f"RAM used by process so far: {ram.used / 1e9:.1f} GB")


print("=" * 60)
print("  ABLATION AGENT — STARTUP")
print("=" * 60)

ctx           = build_context()
target_layers = ctx.linear_layers[:N_LAYERS]

print(f"\nAnalysing {len(target_layers)} layers:")
for l in target_layers:
    print(f"  {l}")


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: PHASE 1 — Measurement tools run sequentially, each blocks until done
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  PHASE 1 — MEASUREMENT (sequential, each tool blocks until done)")
print("=" * 60)

# ── Tool 1: KL divergence ─────────────────────────────────────────────────────
print("\n[1/5] KL Divergence — information bits lost under perturbation...")
kl_tool   = make_kl_tool(ctx.model, ctx.forward_fn, ctx.images)
kl_result = kl_tool.invoke({
    "layer_names":    target_layers,
    "noise_scale":    0.01,
    "n_samples":      len(ctx.images),
    "bits_threshold": KL_THRESHOLD,
    "output_path":    KL_PATH,
})
print(kl_result)
assert os.path.exists(KL_PATH), "KL report not written — aborting"
print(f"  ✓ Saved: {KL_PATH}")

# ── Tool 2: JS divergence ─────────────────────────────────────────────────────
print("\n[2/5] JS Divergence — ablation impact (layer zeroed out)...")
js_tool   = make_js_tool(ctx.model, ctx.forward_fn, ctx.images)
js_result = js_tool.invoke({
    "layer_names":  target_layers,
    "n_samples":    len(ctx.images),
    "js_threshold": JS_THRESHOLD,
    "output_path":  JS_PATH,
})
print(js_result)
assert os.path.exists(JS_PATH), "JS report not written — aborting"
print(f"  ✓ Saved: {JS_PATH}")

# ── Tool 3: Rényi divergence ──────────────────────────────────────────────────
print("\n[3/5] Rényi Divergence — tail and outlier fragility profile...")
renyi_tool   = make_renyi_tool(ctx.model, ctx.forward_fn, ctx.images)
renyi_result = renyi_tool.invoke({
    "layer_names":    target_layers,
    "noise_scale":    0.01,
    "n_samples":      len(ctx.images),
    "alpha_values":   [0.5, 1.0, 2.0, 5.0],
    "tail_threshold": RENYI_THRESHOLD,
    "output_path":    RENYI_PATH,
})
print(renyi_result)
assert os.path.exists(RENYI_PATH), "Rényi report not written — aborting"
print(f"  ✓ Saved: {RENYI_PATH}")

# ── Tool 4: Captum conductance ────────────────────────────────────────────────
print("\n[4/5] Captum Conductance — gradient-based output contribution...")
conductance_tool   = make_conductance_tool(
    ctx.model, ctx.embedding_fn, ctx.target_fn,
    ctx.images, device=ctx.device
)
conductance_result = conductance_tool.invoke({
    "layer_names":          target_layers,
    "n_samples":            len(ctx.images),
    "n_steps":              20,
    "importance_threshold": 0.01,
    "output_path":          CONDUCTANCE_PATH,
})
print(conductance_result)
assert os.path.exists(CONDUCTANCE_PATH), "Conductance report not written — aborting"
print(f"  ✓ Saved: {CONDUCTANCE_PATH}")

# ── Tool 5: NNI sparsity sweep ────────────────────────────────────────────────
print("\n[5/5] NNI Sparsity Sweep — BLEU-4 quality gate under L1 pruning...")
sparsity_tool   = make_sparsity_tool(
    ctx.model, ctx.eval_fn, ctx.clean_state,
    ctx.images, ctx.caption_map, ctx.device
)
sparsity_result = sparsity_tool.invoke({
    "layer_names":     target_layers,
    "sparsity_levels": [0.1, 0.3, 0.5],
    "batch_size":      6,
    "bleu_floor":      ctx.BLEU_FLOOR,
    "n_eval_samples":  len(ctx.images),
    "output_path":     SPARSITY_PATH,
})
print(sparsity_result)
assert os.path.exists(SPARSITY_PATH), "Sparsity report not written — aborting"
print(f"  ✓ Saved: {SPARSITY_PATH}")

# ── Merge: only runs after ALL 5 reports confirmed on disk ────────────────────
print("\nMerging all 5 reports...")
merge_result = merge_analysis_reports.invoke({
    "kl_report_path":          KL_PATH,
    "js_report_path":          JS_PATH,
    "renyi_report_path":       RENYI_PATH,
    "conductance_report_path": CONDUCTANCE_PATH,
    "sparsity_report_path":    SPARSITY_PATH,
    "output_path":             MERGED_PATH,
    "require_all_safe":        True,
})
print(merge_result)
assert os.path.exists(MERGED_PATH), "Merged report not written — aborting"
print(f"  ✓ Saved: {MERGED_PATH}")


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: PHASE 2 — Agent reads finished data and synthesizes
# Agent is used ONLY here — all JSON is already on disk, no race condition
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  PHASE 2 — AGENT SYNTHESIS (all data already on disk)")
print("=" * 60)

with open(MERGED_PATH) as f:
    merged = json.load(f)

tools = build_tools(
    model        = ctx.model,
    forward_fn   = ctx.forward_fn,
    embedding_fn = ctx.embedding_fn,
    target_fn    = ctx.target_fn,
    eval_fn      = ctx.eval_fn,
    clean_state  = ctx.clean_state,
    samples      = ctx.images,
    caption_map  = ctx.caption_map,
    device       = ctx.device,
)
agent = create_ablation_agent(tools)

# Pass finished results directly — agent reasons over data, not file paths
synthesis_message = f"""
All 5 measurement tools have finished. Here are the completed results:

COMPRESS layers ({merged['compress_count']} total):
{merged['compress_layers']}

KEEP layers ({merged['keep_count']} total):
{merged['keep_layers']}

Deceptively safe layers (stable on KL but fragile tails):
{merged.get('deceptive_layers', [])}

Reports used: {merged['reports_used']}

Full per-layer details:
{json.dumps(merged['layer_details'], indent=2)}

Based on these COMPLETED results, provide:
1. Final COMPRESS/KEEP recommendation per layer with reasoning
2. Recommended bit-width per COMPRESS layer (from Renyi profile)
3. Which KEEP layers are highest risk and why
4. Any deceptively safe layers needing special attention
5. Layers where conductance and divergence analyses disagreed
"""

config = {"configurable": {"thread_id": "synthesis-1"}}

for step in agent.stream(
    {"messages": [("user", synthesis_message)]},
    config=config,
    stream_mode="values",
):
    msgs = step.get("messages", [])
    if not msgs:
        continue
    last = msgs[-1]
    if hasattr(last, "content") and isinstance(last.content, str) and last.content.strip():
        if not (hasattr(last, "tool_calls") and last.tool_calls):
            print("\n── AGENT SYNTHESIS ──────────────────────────────────────────")
            print(last.content)


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Print all saved report summaries
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  SAVED REPORTS SUMMARY")
print("=" * 60)

for fpath, label in [
    (KL_PATH,          "KL Divergence"),
    (JS_PATH,          "JS Divergence"),
    (RENYI_PATH,       "Renyi Divergence"),
    (CONDUCTANCE_PATH, "Captum Conductance"),
    (SPARSITY_PATH,    "NNI Sparsity"),
    (MERGED_PATH,      "Unified Plan"),
]:
    if os.path.exists(fpath):
        with open(fpath) as f:
            d = json.load(f)
        print(f"\n── {label} ({fpath})")
        for k, v in d.items():
            if not isinstance(v, (dict, list)):
                print(f"   {k}: {v}")
            elif isinstance(v, list) and len(v) <= 6:
                print(f"   {k}: {v}")
    else:
        print(f"\n── {label} — NOT FOUND at {fpath}")