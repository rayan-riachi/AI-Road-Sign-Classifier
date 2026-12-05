# Check (before preparing the data): how many Kaggle images would I keep?
# Only reads the XML files, copies nothing.
# Output on the full Kaggle set: 65 pure stop, 53 pure trafficlight, 63 mixed
# -> only 118 of 877 images are usable, so the dataset is small.

from pathlib import Path
import xml.etree.ElementTree as ET


PROJECT_ROOT = Path(__file__).resolve().parent.parent
dataset_dir = PROJECT_ROOT / "data" / "raw" / "kaggle_road_sign"
annotations_dir = dataset_dir / "annotations"

# Kaggle spelling: "trafficlight"
pure_counts = {
    "stop": 0,
    "trafficlight": 0
}

mixed_count = 0   # stop or trafficlight + another sign

for xml_path in annotations_dir.iterdir():
    if xml_path.suffix.lower() == ".xml":
        tree = ET.parse(xml_path)
        root = tree.getroot()

        classes_in_this_image = set()

        for object_tag in root.findall("object"):
            name_tag = object_tag.find("name")

            if name_tag is not None:
                classes_in_this_image.add(name_tag.text)

        # same rule as prepare_kaggle_dataset.py
        if classes_in_this_image == {"stop"}:
            pure_counts["stop"] += 1

        elif classes_in_this_image == {"trafficlight"}:
            pure_counts["trafficlight"] += 1

        elif "stop" in classes_in_this_image or "trafficlight" in classes_in_this_image:
            mixed_count += 1

        # images with only speedlimit / crosswalk are not counted

print("Pure stop images:", pure_counts["stop"])
print("Pure trafficlight images:", pure_counts["trafficlight"])
print("Mixed images containing stop or trafficlight:", mixed_count)
