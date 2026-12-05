# Check (after preparing the data): first simple version of the labelling logic
# that later went into road_sign_dataset.py. Prints the classes, the label of each
# class and every image with its label.
# Expected: ['stop', 'traffic_light'], {'stop': 0, 'traffic_light': 1}
# (unlike the Dataset class, this does not filter by file extension)

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
data_dir = PROJECT_ROOT / "data" / "processed"

# class names = sub-folder names
class_names = []

for class_folder in data_dir.iterdir():
    if class_folder.is_dir():
        class_names.append(class_folder.name)

class_names = sorted(class_names)   # stop = 0, traffic_light = 1 on every computer

class_to_idx = {}

label_number = 0

for class_name in class_names:
    class_to_idx[class_name] = label_number
    label_number += 1


samples = []   # (path, label)

for class_folder in data_dir.iterdir():
    if class_folder.is_dir():
        for image_path in class_folder.iterdir():
            if image_path.is_file():
                samples.append((image_path, class_to_idx[class_folder.name]))


print("Class names:", class_names)
print("Class to index:", class_to_idx)
print("Samples found:", len(samples))
print()

for image_path, label in samples:
    print("Image:", image_path.name)
    print("Label:", label)
    print()
