# Step 1: build the 2-class dataset from the Kaggle "Road Sign Detection" data.
# Reads every XML label file and copies the image to
#   data/processed/stop/           if it has ONLY stop signs
#   data/processed/traffic_light/  if it has ONLY traffic lights
# Mixed images (e.g. stop + speedlimit) are skipped since they can't get one label.
# Whole images are copied (no cropping with the boxes), so the model also sees background.
# Run: python src/prepare_kaggle_dataset.py   -> 65 stop, 53 traffic_light

from pathlib import Path
import shutil
import xml.etree.ElementTree as ET


# paths built from this file's location so it works from any folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

dataset_dir = PROJECT_ROOT / "data" / "raw" / "kaggle_road_sign"
annotations_dir = dataset_dir / "annotations"   # road0.xml ... road876.xml
images_dir = dataset_dir / "images"             # road0.png ... road876.png

output_dir = PROJECT_ROOT / "data" / "processed"
stop_output_dir = output_dir / "stop"
traffic_light_output_dir = output_dir / "traffic_light"

stop_output_dir.mkdir(parents=True, exist_ok=True)
traffic_light_output_dir.mkdir(parents=True, exist_ok=True)


# one loop per XML file (877)
for xml_path in annotations_dir.iterdir():

    if xml_path.suffix.lower() == ".xml":

        tree = ET.parse(xml_path)
        root = tree.getroot()

        # set -> each class only once even if the image has 2 stop signs
        classes_in_this_image = set()

        for object_tag in root.findall("object"):
            name_tag = object_tag.find("name")

            if name_tag is not None:
                classes_in_this_image.add(name_tag.text)
        # e.g. {"stop"} -> keep, {"trafficlight", "crosswalk"} -> skip

        filename_tag = root.find("filename")

        if filename_tag is None:
            continue

        image_filename = filename_tag.text
        image_path = images_dir / image_filename

        if not image_path.exists():
            continue

        # == on the whole set (not "in"), so mixed images are not accepted
        # note: Kaggle writes "trafficlight", my folder is "traffic_light"
        if classes_in_this_image == {"stop"}:
            destination_path = stop_output_dir / image_filename
            shutil.copy(image_path, destination_path)   # copy, the raw data is not changed

        elif classes_in_this_image == {"trafficlight"}:
            destination_path = traffic_light_output_dir / image_filename
            shutil.copy(image_path, destination_path)

# old files in data/processed are not deleted, empty it first if you re-run
print("Done copying pure images.")
