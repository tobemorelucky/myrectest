import json
import numpy as np
from transformers import AutoTokenizer
import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))  # 获取tools/的绝对路径
sys.path.append(os.path.dirname(ROOT_DIR))             # 往上退一级，加入pom2.0/到搜索路径

# ===== 你需要改的两个路径 =====
MODEL_PATH = r"/root/autodl-tmp/LLMemb/llama-7b"   # 或你本地 llama-7b 路径
JSONLINE_PATH = r"data/toys/item_str.jsonline"     # 改成你的新数据集 item_str.jsonline

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True, trust_remote_code=True)

lens = []
ids = []
with open(JSONLINE_PATH, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        obj = json.loads(line)
        text = obj.get("input", "")
        if not text:
            continue
        # 不加 special tokens，贴近你训练时 encode(text=..., add_special_tokens=False) 的用法
        l = len(tokenizer.encode(text, add_special_tokens=False))
        lens.append(l)
        ids.append(obj.get("item_id", i))

lens = np.array(lens, dtype=np.int32)
print("num_samples:", len(lens))
print("min/mean/max:", int(lens.min()), float(lens.mean()), int(lens.max()))
for p in [50, 80, 90, 95, 97, 99, 99.5]:
    print(f"p{p}:", float(np.percentile(lens, p)))

# top-3 longest
topk = 5
idx = np.argsort(-lens)[:topk]
print(f"\nTop-{topk} longest lengths:")
for j in idx:
    print(int(lens[j]), ids[j])
