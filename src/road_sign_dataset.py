# Step 2: Dataset class that turns the image folders into (image, label) pairs.
# data/processed/stop -> label 0, data/processed/traffic_light -> label 1
# dataset[i] -> (tensor [3, 128, 128] with values 0..1, int label)
# I wrote it by hand instead of using ImageFolder to see how labels come from folder names.

from pathlib import Path
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset


class RoadSignDataset(Dataset):

    def __init__(self, data_dir):
        # only the file paths are stored here, images are opened in __getitem__

        self.data_dir = Path(data_dir)

        # Resize: Kaggle images have different sizes, a batch needs one size.
        #   128x128 is big enough to see the sign and fast on CPU (aspect ratio not kept)
        # ToTensor: PIL (H, W, C) 0..255 -> tensor (C, H, W) 0.0..1.0
        self.transform = transforms.Compose([transforms.Resize((128, 128)),
                                             transforms.ToTensor()])

        # class names = sub-folder names
        self.class_names = []

        for class_folder in self.data_dir.iterdir():
            if class_folder.is_dir():
                self.class_names.append(class_folder.name)

        # sorted so the labels are always stop = 0, traffic_light = 1
        # (predict_one_image.py uses this order)
        self.class_names = sorted(self.class_names)

        # {"stop": 0, "traffic_light": 1}, CrossEntropyLoss needs int labels
        self.class_to_idx = {}
        label = 0
        for class_name in self.class_names:
            self.class_to_idx[class_name] = label
            label += 1

        # list of (path, label), e.g. (Path(".../stop/road185.png"), 0)
        self.samples = []

        # only image files, so a stray desktop.ini or .txt won't crash training
        valid_extensions = [".png", ".jpg", ".jpeg"]
        for class_folder in sorted(self.data_dir.iterdir()):
            if class_folder.is_dir():
                for image_path in sorted(class_folder.iterdir()):
                    if image_path.is_file() and image_path.suffix.lower() in valid_extensions:
                        self.samples.append((image_path, self.class_to_idx[class_folder.name]))

    # The DataLoader uses len(dataset) and dataset[i], which call these two methods
    def __len__(self):
        return len(self.samples)      # 118 with my data

    def __getitem__(self, index):
        image_path, label = self.samples[index]

        # the PNGs are RGBA (4 channels), the first conv layer wants 3
        image = Image.open(image_path).convert("RGB")

        image_tensor = self.transform(image)   # [3, 128, 128]

        return image_tensor, label
