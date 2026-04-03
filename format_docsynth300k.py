import io
import os
from pathlib import Path
import tqdm
import pandas as pd
from PIL import Image

# ======= 只改这里 =======
INPUT_DIR = "/data/raid5/docsynth300k-hf"          # snapshot_download 的 local_dir
OUTPUT_DIR = "/data/raid5/layout_data/docsynth300k" # 想把 images/labels/train/val 放在哪
ABS_PATHS = False                                  # train/val 是否写绝对路径
# ========================

input_dir = Path(INPUT_DIR)
save_path = Path(OUTPUT_DIR)
img_dir = save_path / "images"
lab_dir = save_path / "labels"

save_path.mkdir(parents=True, exist_ok=True)
img_dir.mkdir(parents=True, exist_ok=True)
lab_dir.mkdir(parents=True, exist_ok=True)

# 递归找所有 .parquet（兼容 datasets 的分片/子目录）
parquet_list = sorted(input_dir.rglob("*.parquet"))
if not parquet_list:
    raise FileNotFoundError(f"在 {input_dir} 下没有找到任何 .parquet 文件")

train_txt_path = save_path / "train300k.txt"
count = 0

with train_txt_path.open("w", encoding="utf-8") as train_txt:
    for pq in tqdm.tqdm(parquet_list, desc="Parquet files"):
        df = pd.read_parquet(pq)
        for _, row in df.iterrows():
            filename = row["filename"]
            image_data = row["image_data"]
            anno_string = row["anno_string"]

            # 保存图片
            image = Image.open(io.BytesIO(image_data)).convert("RGB")
            img_path = img_dir / filename
            image.save(img_path)

            # 保存标注
            label_name = Path(filename).with_suffix(".txt").name
            label_path = lab_dir / label_name

            # anno_string 既可能是 list[str] 也可能是单个 str
            if isinstance(anno_string, (list, tuple)):
                lines = [
                    s if s.endswith("\n") else (s + "\n")
                    for s in anno_string
                ]
                text = "".join(lines)
            else:
                text = anno_string if str(anno_string).endswith("\n") else str(anno_string) + "\n"

            with label_path.open("w", encoding="utf-8") as f:
                f.write(text)

            # 写训练清单
            if ABS_PATHS:
                train_txt.write(str(img_path.resolve()) + "\n")
            else:
                train_txt.write(str(Path("images") / filename) + "\n")

            count += 1

# 写一个简单的 val.txt（从 train 前 1000 行采样）
with train_txt_path.open("r", encoding="utf-8") as f:
    image_list = f.readlines()[:1000]
with (save_path / "val.txt").open("w", encoding="utf-8") as val:
    val.writelines(image_list)

print(f"完成：共写入 {count} 张图片。")
print(f"train: {train_txt_path}")
print(f"val:   {save_path / 'val.txt'}")
print(f"images 目录: {img_dir}")
print(f"labels 目录: {lab_dir}")
