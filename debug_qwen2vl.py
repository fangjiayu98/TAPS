"""Quick debug: check Qwen2-VL output on 5 POPE samples."""
import sys, torch
sys.path.insert(0, ".")
from src.models.qwen2vl_taps_integration import Qwen2VLTAPSModel
from datasets import load_dataset

model = Qwen2VLTAPSModel("/root/autodl-tmp/models/qwen2-vl-7b", dtype=torch.bfloat16)
ds = load_dataset("lmms-lab/POPE", cache_dir="./data/pope")
samples = list(ds["test"])[:5]

for i, s in enumerate(samples):
    img = s["image"]
    if img.mode != "RGB":
        img = img.convert("RGB")
    answer = model.generate_baseline(img, s["question"], max_new_tokens=10)
    print(f'Sample {i}: Q="{s["question"][:60]}" GT={s["answer"]} Pred=[{answer}]', flush=True)
