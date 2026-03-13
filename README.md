# VLM Ablation Agent

## Overview

VLM Ablation Agent is an agentic framework designed to automate the analysis and optimization of Vision-Language Models (VLMs) for efficient edge deployment. The system performs structured ablation analysis on model components to determine which layers are sensitive to compression techniques such as pruning and quantization.

The framework integrates multiple analytical tools to measure layer sensitivity using statistical divergence metrics, attribution-based analysis, and sparsity testing. Based on these measurements, the agent generates reports identifying layers that can be safely compressed while maintaining acceptable performance.

This approach enables systematic model optimization for deployment on resource-constrained environments such as edge devices.

---

## Features

* Automated ablation analysis of Vision-Language Models
* Layer sensitivity measurement using divergence metrics
* Sparsity and pruning analysis
* Structured reporting for compression decisions
* Modular agentic architecture for extending analysis tools
* Designed for GPU-enabled experimentation environments

---

## Project Structure

```
VLM_Ablation_Agent/
│
├── agents/
│   └── planar-agent/
│       ├── run.py
│       ├── planner.py
│       └── tools/
│           ├── kl_divergence_tool.py
│           ├── js_divergence_tool.py
│           ├── renyi_divergence_tool.py
│           ├── captum_conductance_tool.py
│           ├── nni_sparsity_tool.py
│           └── merge_report_tool.py
│
├── datasets/
├── models/
├── requirements.txt
└── README.md
```

---

## Requirements

The system requires Python 3.9 or higher and a CUDA-enabled GPU for efficient execution.

Primary dependencies include:

* PyTorch
* Transformers
* LangChain
* Captum
* NNI
* NumPy
* SciPy

---

## Setup Instructions

### 1. Clone the Repository

```
git clone https://github.com/your-repository/VLM_Ablation_Agent.git
cd VLM_Ablation_Agent
```

---

### 2. Create a Virtual Environment

```
python -m venv .venv
```

Activate the environment.

On Windows:

```
.venv\Scripts\activate
```

On Linux or macOS:

```
source .venv/bin/activate
```

---

### 3. Install Dependencies

Install all required packages using the requirements file.

```
pip install -r requirements.txt
```

---

### 4. Prepare Model and Dataset

Ensure that the Vision-Language model and evaluation samples are available in the expected directories.

Example structure:

```
models/
   smolvlm_local/

datasets/
   images/
   captions.json
```

The model will automatically load from the specified directory if available locally.

---

### 5. Configure Environment Variables

If using external APIs or logging tools such as Groq or LangSmith, configure the required environment variables before running the system.

Example:

```
export GROQ_API_KEY=your_key
export LANGCHAIN_API_KEY=your_key
```

---

### 6. Run the Ablation Agent

Start the analysis pipeline using:

```
python agents/planar-agent/run.py
```

The agent will sequentially execute the following analysis stages:

1. KL Divergence Analysis
2. Jensen-Shannon Divergence Analysis
3. Rényi Divergence Analysis
4. Captum Conductance Attribution
5. Sparsity Sensitivity Sweep

Each stage generates intermediate reports describing layer behavior under perturbations.

---

## Output

After execution, the system produces structured reports including:

* Layer sensitivity rankings
* Safe and risky layers for compression
* Sparsity tolerance analysis
* Combined ablation summaries

These reports can be used to guide quantization and pruning decisions for edge deployment.


---

## License

This project is intended for research and experimentation in model optimization and deployment.
