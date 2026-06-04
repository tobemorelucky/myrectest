import os
import json
import argparse
import numpy as np
import torch
from transformers import AutoTokenizer, AutoConfig
import sys
from peft import PeftModel  # NEW: 导入PeftModel用于加载LoRA权重

LLM_MODULE_PATH = "/root/autodl-tmp/pomrec/"  # 请手动修改这行！
sys.path.append(os.path.abspath(LLM_MODULE_PATH))

from llm.llama import LlamaRSEmb


def load_jsonlines(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", type=str, required=True, help="item_str.jsonline")
    parser.add_argument("--model_name_or_path", type=str, required=True, help="base llama path")
    parser.add_argument("--max_source_length", type=int, default=64)
    parser.add_argument("--pool_type", type=str, default="avg")
    parser.add_argument("--bad_ids", type=str, default="", help="comma separated item_ids e.g. 49,176,185")
    parser.add_argument("--do_forward", action="store_true", help="run model forward to check denom==0 and NaN")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--peft_path", type=str, default=None, help="Path to PEFT (LoRA) model")  # NEW: 添加peft_path参数
    args = parser.parse_args()

    data = load_jsonlines(args.jsonl)
    print("Loaded samples:", len(data))
    assert "input" in data[0] and "item_id" in data[0], "jsonl must contain input and item_id"

    # tokenizer
    tok = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tok.pad_token_id is None:
        # llama 常见情况 pad_token_id=None -> 设为 eos
        tok.pad_token = tok.eos_token

    # token length stats
    lengths = []
    id2sample = {}
    for obj in data:
        item_id = int(obj["item_id"])
        text = obj["input"]
        id2sample[item_id] = obj
        ids = tok.encode(text, add_special_tokens=False)
        # 和训练一致：截断 max_source_length-1，再加 eos
        ids = ids[: max(1, args.max_source_length - 1)]
        seq_len = len(ids) + 1
        lengths.append(seq_len)

    arr = np.array(lengths)
    def pct(p): return float(np.percentile(arr, p))
    print("token_len (after trunc+eos) stats:")
    print("min/mean/max:", int(arr.min()), float(arr.mean()), int(arr.max()))
    for p in [50, 80, 90, 95, 97, 99, 99.5]:
        print(f"p{p}:", pct(p))

    # 打印 bad ids 的 prompt + token_len
    bad_ids = []
    if args.bad_ids.strip():
        bad_ids = [int(x) for x in args.bad_ids.split(",") if x.strip()]
        print("\n==== Inspect bad item_ids ====")
        for bid in bad_ids:
            obj = id2sample.get(bid)
            if obj is None:
                print(f"[MISS] item_id={bid} not found in jsonl")
                continue
            text = obj["input"]
            ids = tok.encode(text, add_special_tokens=False)[: max(1, args.max_source_length - 1)]
            print(f"\n[item_id={bid}] token_len={len(ids)+1}")
            print(text[:800])  # 只打印前 800 字符避免刷屏

    # 可选：直接跑 forward，看 denom==0 / pooled_emb NaN
    if args.do_forward:
        print("\n==== Running forward check (may take a bit) ====")
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")

        config = AutoConfig.from_pretrained(args.model_name_or_path)
        model = LlamaRSEmb.from_pretrained(
            args.model_name_or_path,
            config=config,
            pool_type=args.pool_type,
            tau=1.0,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else None,
            device_map=None
        ).to(device)

        # NEW: 加载LoRA权重（如果指定了peft_path）
        if args.peft_path is not None:
            print(f"Loading PEFT model from: {args.peft_path}")
            model = PeftModel.from_pretrained(model, args.peft_path)
            # 可选：如果需要合并LoRA权重到基础模型，取消下面注释
            # model = model.merge_and_unload()

        model.eval()

        # 只检查 bad_ids；没提供就随机抽 64 条
        check_ids = bad_ids if bad_ids else [int(x["item_id"]) for x in data[:64]]

        nan_cnt = 0
        denom0_cnt = 0

        with torch.no_grad():
            for bid in check_ids:
                obj = id2sample.get(bid)
                if obj is None:
                    continue
                text = obj["input"]
                enc = tok(
                    text,
                    truncation=True,
                    max_length=args.max_source_length,
                    padding="max_length",
                    return_tensors="pt"
                )
                input_ids = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device).bool()

                # denom=0 检查（对应 avg pooling 的分母）
                denom = attn.sum(dim=1)
                if int((denom == 0).sum()) > 0:
                    denom0_cnt += 1
                    print(f"[DENOM0] item_id={bid} denom={denom.tolist()}")

                out = model(input_ids=input_ids, attention_mask=attn, output_hidden_states=False, return_dict=True)
                emb = out.logits  # pooled emb
                if not torch.isfinite(emb).all():
                    nan_cnt += 1
                    emb_cpu = emb.float().cpu().numpy().reshape(-1)
                    print(f"[NAN/INF] item_id={bid} finite={bool(torch.isfinite(emb).all())} "
                          f"nan={int(np.isnan(emb_cpu).sum())} inf={int(np.isinf(emb_cpu).sum())}")

        print("\nForward check done.")
        print("denom==0 count:", denom0_cnt)
        print("non-finite emb count:", nan_cnt)


if __name__ == "__main__":
    main()