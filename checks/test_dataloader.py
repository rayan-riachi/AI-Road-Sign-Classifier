# Check: RoadSignDataset + DataLoader work before training.
# Loads the dataset, looks at one sample, then loops over it in batches of 3.
# 118 images -> 39 batches of 3 and a last batch of 1.

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# road_sign_dataset.py is in src/, so add src/ to the import path
sys.path.append(str(PROJECT_ROOT / "src"))

from torch.utils.data import DataLoader
from road_sign_dataset import RoadSignDataset


data_dir = PROJECT_ROOT / "data" / "processed"

dataset = RoadSignDataset(data_dir)

print("Number of samples:", len(dataset))
print("Class names:", dataset.class_names)
print("Class to index:", dataset.class_to_idx)

image_tensor, label = dataset[0]

print("First image tensor shape:", image_tensor.shape)   # [3, 128, 128]
print("First label:", label)                             # 0 (stop)

# batch_size=3 so the printed output is easy to read (training uses 12)
dataloader = DataLoader(dataset, batch_size=3, shuffle=True)

for batch_images, batch_labels in dataloader:
    print("Batch image tensor shape:", batch_images.shape)   # [3, 3, 128, 128]
    print("Batch labels:", batch_labels)                     # e.g. tensor([1, 0, 0])
