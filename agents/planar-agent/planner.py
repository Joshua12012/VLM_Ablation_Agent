"""
agent.py
Purpose: Planar LangGraph agent orchestrating separate divergence + ablation tools.
         Uses Groq compound-beta-mini as the backbone LLM (free tier).

References:
- Anthropic context engineering: https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- LangGraph ReAct agent:         https://langchain-ai.github.io/langgraph/how-tos/create-react-agent/
- Groq LangChain integration:    https://python.langchain.com/docs/integrations/chat/groq/
- LangSmith tracing:             https://docs.smith.langchain.com/
"""

import os
import torch
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# ── Separate tool factories — one per metric ──────────────────────────────────
from tools.kl_divergence_tool      import make_kl_tool
from tools.js_divergence_tool      import make_js_tool
from tools.renyi_divergence_tool   import make_renyi_tool
from tools.captum_conductance_tool import make_conductance_tool
from tools.nni_sparsity_tool       import make_sparsity_tool
from tools.merge_report_tool      import merge_analysis_reports


load_dotenv()
# ─────────────────────────────────────────────────────────────────────────────
# LangSmith tracing
# ─────────────────────────────────────────────────────────────────────────────

LANGCHAIN_TRACKING = os.getenv("LANGCHAIN_TRACING_V2")
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT")
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ─────────────────────────────────────────────────────────────────────────────
# Build tools
# ─────────────────────────────────────────────────────────────────────────────

def build_tools(
    model,
    forward_fn,       # callable(sample) → runs one forward pass (e.g. get_caption)
    embedding_fn,     # callable(sample) → input_embeds tensor [1, seq, hidden]
    target_fn,        # callable(sample) → target token index (int)
    eval_fn,          # callable(samples, caption_map) → (bleu4, lat_p95)
    clean_state,      # {param_name: cpu_tensor} snapshot before any modification
    samples,          # list of input samples
    caption_map,      # dict: sample_name → list of reference captions
    device,
):
    """
    Instantiates all 6 analysis tools as separate objects.
    Each tool is independent — the agent calls them individually.

    Tool  │ Metric          │ What it uniquely measures
    ──────┼─────────────────┼────────────────────────────────────────────────
    KL    │ KL divergence   │ Information BITS LOST under weight perturbation
    JS    │ JS divergence   │ Activation shift under full layer ABLATION
    Rényi │ Rényi D_α       │ TAIL / outlier fragility + per-layer bit-width
    Captum│ LayerConductance│ Gradient-based output CONTRIBUTION score
    NNI   │ Sparsity sweep  │ BLEU-4 quality gate under L1-norm pruning
    Merge │ —               │ Unifies all JSON reports into one plan
    """
    return [
        make_kl_tool(model, forward_fn, samples),
        make_js_tool(model, forward_fn, samples),
        make_renyi_tool(model, forward_fn, samples),
        make_conductance_tool(model, embedding_fn, target_fn, samples, device=str(device)),
        make_sparsity_tool(model, eval_fn, clean_state, samples, caption_map, device),
        merge_analysis_reports,    # stateless, no factory needed
    ]


# ─────────────────────────────────────────────────────────────────────────────
# System prompt
# Anthropic context engineering principles applied:
#   - Right altitude: concrete heuristics, not exhaustive rules
#   - Minimal viable instructions
#   - Each tool section explains WHEN and WHY, not just WHAT
#   - One worked example substitutes for a rule list
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
<background>
You are a neural network compression analysis agent.
Your goal is to determine which layers are safe to quantize or prune,
and which must be preserved at full precision.

You have 6 tools. Each measures a DIFFERENT property of layer sensitivity.
Do not treat them as interchangeable — each has a unique analytical purpose.
</background>

<tool_guide>
## kl_divergence_analysis
USE FOR: Measuring BITS OF INFORMATION LOST when a layer's weights are perturbed.
UNIQUE:  Asymmetric — baseline is always P (reference). Units = bits.
WHEN:    Run first. Fastest. General sensitivity signal.

## js_divergence_ablation
USE FOR: Comparing baseline vs FULLY ABLATED layer (weights zeroed out entirely).
UNIQUE:  Symmetric and bounded [0,1]. The only correct metric for ablation —
         KL diverges to infinity on zero-weight layers, JS never does.
WHEN:    Run second. Identifies truly dispensable layers.

## renyi_divergence_analysis
USE FOR: Detecting TAIL and OUTLIER fragility under weight perturbation.
UNIQUE:  Sweeps multiple α orders. High Rényi(α=2) with low KL = "deceptively safe"
         layer that looks stable to KL but breaks under INT8/INT4 quantization.
         Produces per-layer recommended minimum bit-width.
WHEN:    Run third. Essential before recommending INT8 or lower.

## captum_conductance_analysis
USE FOR: Gradient-based causal CONTRIBUTION score for each layer.
UNIQUE:  Independent of weight perturbation. Catches layers that are
         distributionally stable but causally critical to model output.
WHEN:    Run after KL/JS/Rényi. Confirms or disputes divergence findings.

## sparsity_sensitivity_sweep
USE FOR: Direct BLEU-4 quality gate under L1-norm sparsity levels.
UNIQUE:  Most direct ground-truth quality impact test.
WHEN:    Only when other tools disagree, or to validate final decisions.

## merge_analysis_reports
USE FOR: Combining all JSON reports into a single COMPRESS/KEEP plan.
WHEN:    Always run last, after at least kl + js + renyi.
</tool_guide>

<instructions>
1. KL → JS → Rényi → Conductance → Sparsity (if needed) → Merge
2. In synthesis phase you receive completed JSON — reason over it directly.
3. Final answer must include bit-width per layer and deceptively safe flags.
</instructions>

<example>
User: Analyse attention layers in text_model.layers.0 through layers.2.

Step 1 → kl_divergence_analysis(layer_names=[...], bits_threshold=0.05)
Step 2 → js_divergence_ablation(layer_names=[...], js_threshold=0.1)
Step 3 → renyi_divergence_analysis(layer_names=[...], alpha_values=[0.5,1.0,2.0,5.0])
Step 4 → merge_analysis_reports(...)
Step 5 → Return summary with per-layer bit-width recommendations.
</example>
"""


# ─────────────────────────────────────────────────────────────────────────────
# Create agent — Groq compound-beta-mini (free tier)
# ─────────────────────────────────────────────────────────────────────────────

def create_ablation_agent(tools: list):
    """
    Creates a LangGraph ReAct agent backed by Groq compound-beta-mini.
    Set GROQ_API_KEY in your environment — free at https://console.groq.com/
    """

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        max_tokens=4096,
        api_key=GROQ_API_KEY,
    )

    memory = MemorySaver()   # structured note-taking across turns

    agent = create_react_agent(
    model=llm,
    tools=tools,
    checkpointer=memory,
    prompt=SystemMessage(content=SYSTEM_PROMPT),   # ← state_modifier renamed to prompt in newer LangGraph
    )

    return agent


# ─────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # 1. Load model — see model_loader.py
    # from model_loader import load_model
    # model, processor = load_model()

    # 2. Define callables
    # forward_fn   = lambda sample: get_caption(sample)
    # embedding_fn = lambda sample: model.get_input_embeddings()(tokenize(sample))
    # target_fn    = lambda sample: tokenizer(ground_truth(sample))["input_ids"][0][0]
    # eval_fn      = eval_bleu

    # 3. Snapshot clean weights once
    # clean_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    # device      = next(model.parameters()).device

    # 4. Build + run
    # tools  = build_tools(model, forward_fn, embedding_fn, target_fn,
    #                      eval_fn, clean_state, images, caption_map, device)
    # agent  = create_ablation_agent(tools)
    # config = {"configurable": {"thread_id": "run-1"}}
    # result = agent.invoke(
    #     {"messages": [("user",
    #         f"Run full sensitivity analysis on: {linear_layers[:12]}. "
    #         f"KL threshold 0.05, JS threshold 0.1, Rényi tail threshold 0.5."
    #     )]},
    #     config=config,
    # )
    # print(result["messages"][-1].content)

    print("Agent ready. Uncomment the run block and plug in your model objects.")