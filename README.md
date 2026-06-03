# RTL → SPEC Generation and Evaluation Pipeline

This repository provides an end-to-end pipeline for **SPEC generation** and **evaluation** on both **RTLLM** and **VerilogEval** datasets, using **Qwen3-Coder 480B A35B** as the reference model.

---

## 🚀 Quick Start

Follow the steps below to reproduce the full workflow.

---

## 📦 Dataset Preparation

Unzip the required datasets:

```bash
unzip data.zip
```

Make sure the extracted directories are placed in the expected paths so that the scripts can locate them correctly.

---
### 🔧 Configure `config/paths.yaml`

Open the following file:

```text
config/paths.yaml
```

Update the fields below according to your local environment:

```yaml
# Absolute path to the project root directory
root: /absolute/path/to/your/project/root

# API key for LLM access (e.g., OpenRouter)
api_key: sk-xxxxxxxxxxxxxxxxxxxxxxxx
```

⚠️ **Important Notes**
- `root` must be an **absolute path**
- Make sure the API key has permission to access **Qwen3-Coder 480B A35B**
- Do **not** commit your API key to a public repository

---
## ⚙️ Environment Setup

Install dependencies and initialize the environment:

```bash
bash setup.sh
```

This script typically:
- Installs required Python packages
- Prepares preprocessing scripts
- Verifies the runtime environment

---

## 🧠 SPEC Generation (RTL → SPEC)

All experiments use the following reference model:

- **Model**: Qwen3-Coder 480B A35B

You can generate SPECs using reference code from either **RTLLM** or **VerilogEval**.

---

### Option A: Generate SPECs Using RTLLM Reference Code

Run the following script:

```bash
bash rtl2spec_r.sh
```

Generated SPECs will be stored under:

```text
data/RTLLM/generation/
```

---

### Option B: Generate SPECs Using VerilogEval Reference Code

Run the following script:

```bash
bash rtl2spec_v.sh
```

Generated SPECs will be stored under:

```text
data/VerilogEval/generation/
```

---

## 📊 Scoring and Evaluation

After SPEC generation, run the evaluation scripts to compute scores for all generated SPECs.(RR score and GPT score)

---

### 🔹 RTLLM Evaluation

This evaluates all SPECs located in `data/RTLLM/generation`.

```bash
bash run_RRscore.sh rtllm
```

---

### 🔹 VerilogEval Evaluation

This evaluates all SPECs located in `data/VerilogEval/generation`.



Then run:

```bash
bash run_RRscore.sh verilogeval
```
### Output position

The generated score files will be stored in 

```bash
root_dir/outputs/Score
```



---

## ✅ Workflow Summary

1. Unzip RTLLM and VerilogEval datasets  
2. Run environment setup  
3. Generate SPECs (RTLLM or VerilogEval reference)  
4. Run scoring and evaluation  

---

## 📌 Supported Datasets

- RTLLM  
- VerilogEval  

---

## 🧠 Reference Model

- **Qwen3-Coder 480B A35B**

---

This README describes the complete **RTL → SPEC → Evaluation** workflow.
