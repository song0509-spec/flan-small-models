"""Shared helpers for the FLAN follow-up experiments (Qwen2.5-1.5B-Instruct + LoRA).

Runs on Apple Silicon (MPS), CUDA, or CPU.
"""
import os, re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Override with the MODEL_NAME environment variable (e.g. Qwen/Qwen2.5-0.5B-Instruct for the scale check).
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")

# System prompt used for GSM8K training (with-instruction model) and for all GSM8K evaluation.
MATH_SYSTEM_PROMPT = (
    "You are a Harvard math professor. Solve the following math problem step by step. "
    "Show your reasoning and calculations clearly with numbers. "
    "At the end, strictly provide your final numerical answer in the format: \\boxed{answer}"
)


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(lora_path=None, padding_side="left"):
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    tok.padding_side = padding_side
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # bf16 where the GPU supports it (A100/L4/Apple), fp16 on older GPUs such as the T4
    if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        dtype = torch.float16
    else:
        dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype)
    model.to(device())
    if lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
        model = model.merge_and_unload()
    model.eval()
    return model, tok


# ---------- GSM8K answer extraction ----------

def extract_boxed(text):
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth, i = 1, start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start:i - 1] if depth == 0 else None


def gsm8k_gt(raw_answer):
    m = re.search(r"####\s*(.+)", raw_answer)
    return m.group(1).strip().replace(",", "") if m else raw_answer.strip()


def extract_model_answer(text):
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed.strip().replace(",", "")
    m = re.findall(r"[Aa]nswer\s*[:=]\s*\$?\\?\s*([\-\d][\d,]*)", text)
    if m:
        return m[-1].replace(",", "").strip()
    m = re.search(r"####\s*(.+)", text)
    if m:
        return m.group(1).strip().replace(",", "")
    nums = re.findall(r"[-]?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").strip() if nums else None


def answers_match(pred, gt):
    if pred is None or gt is None:
        return False
    try:
        return abs(float(pred.rstrip(".")) - float(gt)) < 1e-3
    except ValueError:
        return pred.strip() == gt.strip()
