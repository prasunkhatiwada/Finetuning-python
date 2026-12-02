# QLoRA Fine-Tuning & Automated `pytest` Evaluation for Qwen2.5-Coder-1.5B

Fine-tuning [`Qwen/Qwen2.5-Coder-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) for Python code generation using **4-bit QLoRA** on a free **Google Colab T4 GPU (15 GB VRAM)**, paired with a **subprocess-isolated `pytest` benchmark** that evaluates the unadapted base model against the fine-tuned LoRA adapter side by side.

---

## Overview

- **Base Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct`
- **Dataset:** [`flytech/python-codes-25k`](https://huggingface.co/datasets/flytech/python-codes-25k) (3,000 shuffled instruction-response examples for fast T4 iteration)
- **Method:** 4-bit NF4 quantization (`bitsandbytes`) + LoRA (`peft`) + `SFTTrainer` (`trl`)
- **Hardware:** Google Colab Tesla T4 GPU (15 GB VRAM)
- **Evaluation:** Deterministic greedy decoding (`do_sample=False`) executed inside timeout-guarded `pytest` subprocesses (`Pass@1`)

---
