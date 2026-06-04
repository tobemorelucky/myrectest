#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, os
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer
import sys
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))  # 获取tools/的绝对路径
sys.path.append(os.path.dirname(ROOT_DIR))             # 往上退一级，加入pom2.0/到搜索路径
# 你项目里这个类路径按实际改：
from llm.llama import LlamaRSEmb
from llm.lora_cls import PeftModelForCLS

def is_finite(x: torch.Tensor) -> bool:
    return torch.isfinite(x).all().item()

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--model_name_or_path", required=True)
    ap.add_argument("--peft_path", default="")
    ap.add_argument("--max_source_length", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pool_type", default="avg")  # 你的模型需要
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # 构建模型（LlamaRSEmb 需要 pool_type/tau 等 kwargs；tau 你模型内部已 Parameter 化）
    model = LlamaRSEmb.from_pretrained(
        args.model_name_or_path,
        pool_type=args.pool_type,
        tau=1.0,  # 只是占位，你类里会覆盖成 nn.Parameter([3])
        torch_dtype=torch.bfloat16 if device.type == "cuda" else None,
        device_map=None,
    ).to(device)

    if args.peft_path:
        print(f"Loading PEFT model from: {args.peft_path}")
        model = PeftModelForCLS.from_pretrained(model, args.peft_path, is_trainable=False).to(device)

    model.eval()

    # 读数据
    samples = []
    with open(args.in_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    print("Loaded:", len(samples))

    os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)

    bs = args.batch_size
    bad = 0
    with open(args.out_jsonl, "w", encoding="utf-8") as w:
        for i in tqdm(range(0, len(samples), bs)):
            batch = samples[i:i+bs]
            texts = [x["input"] for x in batch]
            item_ids = [int(x["item_id"]) for x in batch]

            enc = tok(
                texts,
                truncation=True,
                max_length=args.max_source_length,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}

            # 关键：labels=None 走 embedding-only inference 分支
            out = model(**enc, labels=None)
            emb = out.logits  # (bs, hidden)
            emb = emb.float().cpu().numpy()

            # 写出
            for item_id, vec in zip(item_ids, emb):
                if not np.isfinite(vec).all():
                    bad += 1
                    vec = np.zeros_like(vec, dtype=np.float32)  # 或者先记下来之后再补
                w.write(json.dumps({"item_id": item_id, "hidden_states": vec.tolist()}, ensure_ascii=False) + "\n")

    print(f"Done. non-finite replaced count={bad}")

if __name__ == "__main__":
    main()
