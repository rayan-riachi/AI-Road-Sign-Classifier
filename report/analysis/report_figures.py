# Makes the numbers and figures used in the report (not part of the classifier).
# Needs data/raw/kaggle_road_sign, data/processed and models/best_road_sign_model.pth
# Run from anywhere: python report/analysis/report_figures.py
# Prints the numbers and saves the PNGs in report/figures/

import sys
import collections
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")              # save figures without opening windows
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]       # report/analysis -> project folder
sys.path.append(str(ROOT / "src"))
from model_CNN import RoadSignModel

RAW = ROOT / "data" / "raw" / "kaggle_road_sign"
PROCESSED = ROOT / "data" / "processed"
MODEL = ROOT / "models" / "best_road_sign_model.pth"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

CLASSES = ["stop", "traffic_light"]
transform = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])   # same as training


def read_xml(image_name):
    # returns width, height and a list of (class, xmin, ymin, xmax, ymax)
    root = ET.parse(RAW / "annotations" / (Path(image_name).stem + ".xml")).getroot()
    w = int(root.find("size/width").text)
    h = int(root.find("size/height").text)
    objects = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        objects.append((obj.find("name").text, int(box.find("xmin").text), int(box.find("ymin").text),
                        int(box.find("xmax").text), int(box.find("ymax").text)))
    return w, h, objects


def box_percent(w, h, obj):
    # area of one box as a % of the whole image
    return 100 * (obj[3] - obj[1]) * (obj[4] - obj[2]) / (w * h)


def predict(model, image_path):
    # same steps as predict_one_image.py, returns the 2 softmax scores
    x = transform(Image.open(image_path).convert("RGB")).unsqueeze(0)    # [1, 3, 128, 128]
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)[0]                         # [2]


# ---------------------------------------------------------- 1) dataset counts
# every image name (road0.png, ...) and its XML info: {name: (width, height, objects)}
names = sorted(p.stem + ".png" for p in (RAW / "annotations").glob("*.xml"))
info = {n: read_xml(n) for n in names}

# Counter counts how often each class name appears:
# object_count counts every box, image_count counts a class once per image
object_count = collections.Counter(o[0] for w, h, objs in info.values() for o in objs)
image_count = collections.Counter(c for w, h, objs in info.values() for c in set(o[0] for o in objs))

pure = {"stop": [], "trafficlight": []}
mixed = []
for n, (w, h, objs) in info.items():
    classes = set(o[0] for o in objs)
    if classes == {"stop"}:
        pure["stop"].append(n)
    elif classes == {"trafficlight"}:
        pure["trafficlight"].append(n)
    elif "stop" in classes or "trafficlight" in classes:
        mixed.append(n)

print("images:", len(names), " objects:", sum(object_count.values()), dict(object_count))
print("images containing:", dict(image_count))
print("pure stop:", len(pure["stop"]), " pure trafficlight:", len(pure["trafficlight"]), " mixed:", len(mixed))
print("mixed images by set of classes:",
      collections.Counter(" + ".join(sorted(set(o[0] for o in info[n][2]))) for n in mixed).most_common())

stop_folder = set(p.name for p in (PROCESSED / "stop").iterdir())
print("pure stop images not in data/processed/stop:", sorted(set(pure["stop"]) - stop_folder))
print("files in data/processed/stop that are not pure Kaggle stop images:", sorted(stop_folder - set(pure["stop"])))

# size and colour mode of the 118 prepared images
sizes = collections.Counter()
modes = collections.Counter()
for cls in CLASSES:
    for p in (PROCESSED / cls).iterdir():
        img = Image.open(p)
        sizes[f"{img.size[0]}x{img.size[1]}"] += 1
        modes[img.mode] += 1
print("prepared images: modes", dict(modes), " most common sizes (w x h)", sizes.most_common(4))

neither = len(names) - len(pure["stop"]) - len(pure["trafficlight"]) - len(mixed)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
order = ["speedlimit", "crosswalk", "trafficlight", "stop"]
y = np.arange(4)
ax[0].barh(y + 0.2, [object_count[c] for c in order], 0.4, label="objects (boxes)")
ax[0].barh(y - 0.2, [image_count[c] for c in order], 0.4, label="images that contain it")
ax[0].set_yticks(y)
ax[0].set_yticklabels(order)
ax[0].set_xlabel("count")
ax[0].set_title(f"Kaggle dataset: {len(names)} images, {sum(object_count.values())} objects")
ax[0].legend()
groups = ["only stop", "only traffic light", "stop or traffic light\n+ other signs", "neither"]
values = [len(pure["stop"]), len(pure["trafficlight"]), len(mixed), neither]
ax[1].barh(groups[::-1], values[::-1])
for i, v in enumerate(values[::-1]):
    ax[1].text(v + 5, i, str(v), va="center")
ax[1].set_xlabel("number of images")
ax[1].set_title("How the 877 images split for this task")
plt.tight_layout()
plt.savefig(FIG / "dataset_counts.png", dpi=200)
plt.close()


# ---------------------------------------------------------- 2) how big are the signs
# box sizes in %; *info[n][:2] passes the width and the height as two arguments
stop_pure = [box_percent(*info[n][:2], o) for n in pure["stop"] for o in info[n][2]]
light_pure = [box_percent(*info[n][:2], o) for n in pure["trafficlight"] for o in info[n][2]]
stop_mixed = [box_percent(*info[n][:2], o) for n in mixed for o in info[n][2] if o[0] == "stop"]

# the unseen test images: mixed images with only ONE of the two classes, plus the pure
# stop image missing from the folder (images with both classes have no single answer)
unseen = []
for n in mixed + sorted(set(pure["stop"]) - stop_folder):
    classes = set(o[0] for o in info[n][2])
    if "stop" in classes and "trafficlight" in classes:
        continue
    unseen.append((n, 0 if "stop" in classes else 1))
stop_unseen = [box_percent(*info[n][:2], o) for n, label in unseen if label == 0 for o in info[n][2] if o[0] == "stop"]

print("median box area %%: stop (pure) %.1f, traffic light (pure) %.1f, stop (all mixed) %.1f, stop (the 13 unseen stop images) %.1f"
      % (statistics.median(stop_pure), statistics.median(light_pure),
         statistics.median(stop_mixed), statistics.median(stop_unseen)))

bins = np.logspace(-1, 2, 25)    # 25 bins from 0.1 % to 100 %, evenly spaced on a log scale
plt.figure(figsize=(7, 3))
plt.hist(stop_pure, bins, alpha=0.8, label=f"stop boxes in 'only stop' images (median {statistics.median(stop_pure):.1f}%)")
plt.hist(light_pure, bins, alpha=0.7, label=f"traffic light boxes in 'only traffic light' images (median {statistics.median(light_pure):.1f}%)")
plt.xscale("log")
plt.xlabel("box area as % of the whole image (log scale)")
plt.ylabel("number of boxes")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "box_size.png", dpi=200)
plt.close()


# ---------------------------------------------------------- 3) the saved model
model = RoadSignModel()
model.load_state_dict(torch.load(MODEL))
model.eval()
print("parameters:", sum(p.numel() for p in model.parameters()),
      " tensors:", [(k, tuple(v.shape)) for k, v in model.state_dict().items()])

# (a) the 118 prepared images (94 of them were training images, so not a test)
cm_seen = np.zeros((2, 2), dtype=int)
for label, cls in enumerate(CLASSES):
    for p in sorted((PROCESSED / cls).iterdir()):
        pred = int(predict(model, p).argmax())
        cm_seen[label, pred] += 1
        if pred != label:
            print("  wrong on prepared image:", cls, p.name)
print("prepared images confusion [true][pred]:", cm_seen.tolist())
print("Canada_Stop_sign.svg.png stop score: %.3f" % predict(model, PROCESSED / "stop" / "Canada_Stop_sign.svg.png")[0])

# (b) the 50 unseen images
cm_new = np.zeros((2, 2), dtype=int)
scores = {}
for n, label in unseen:
    scores[n] = predict(model, RAW / "images" / n)
    pred = int(scores[n].argmax())
    cm_new[label, pred] += 1
print("unseen images confusion [true][pred]:", cm_new.tolist(),
      " accuracy %d/%d" % (cm_new.trace(), cm_new.sum()))

fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.5))
for a, cm, title in [(ax[0], cm_seen, "(a) the 118 prepared images"), (ax[1], cm_new, "(b) 50 unseen Kaggle images")]:
    a.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.6)
    for i in range(2):
        for j in range(2):
            a.text(j, i, f"{cm[i, j]}\n({100 * cm[i, j] / cm[i].sum():.0f}% of row)", ha="center", va="center")
    a.set_xticks([0, 1])
    a.set_xticklabels(CLASSES)
    a.set_yticks([0, 1])
    a.set_yticklabels(CLASSES)
    a.set_xlabel("predicted")
    a.set_ylabel("true")
    a.set_title(f"{title}, acc = {cm.trace()}/{cm.sum()}", fontsize=10)
plt.tight_layout()
plt.savefig(FIG / "confusion.png", dpi=200)
plt.close()

# examples of mistakes, with the Kaggle boxes drawn (blue stop, orange traffic light, grey other)
examples = ["road302.png", "road160.png", "road876.png", "road183.png"]
colours = {"stop": "tab:blue", "trafficlight": "tab:orange"}
fig, ax = plt.subplots(1, 4, figsize=(10, 3.6))
for a, n in zip(ax, examples):
    w, h, objs = info[n]
    a.imshow(Image.open(RAW / "images" / n).convert("RGB"))
    for o in objs:
        a.add_patch(plt.Rectangle((o[1], o[2]), o[3] - o[1], o[4] - o[2], fill=False,
                                  edgecolor=colours.get(o[0], "grey"), linewidth=2))
    pred = int(scores[n].argmax())
    a.set_title(f"{n}: has {', '.join(sorted(set(o[0] for o in objs)))}\n"
                f"predicted {CLASSES[pred]} ({scores[n][pred]:.2f})", fontsize=8)
    a.axis("off")
    stop_sizes = ["%.1f%%" % box_percent(w, h, o) for o in objs if o[0] == "stop"]
    print("  example", n, "objects", [o[0] for o in objs], "stop box sizes", stop_sizes,
          "predicted", CLASSES[pred], "%.2f" % scores[n][pred])
plt.tight_layout()
plt.savefig(FIG / "mistakes.png", dpi=200)
plt.close()


# ---------------------------------------------------------- 4) images and what the network sees
fig, ax = plt.subplots(2, 4, figsize=(9, 4.9))
picks = {"stop": ["road52.png", "road60.png", "road81.png", "road633.png"],
         "traffic_light": ["road4.png", "road13.png", "road30.png", "road42.png"]}
for i, cls in enumerate(CLASSES):
    for j, n in enumerate(picks[cls]):
        ax[i, j].imshow(Image.open(PROCESSED / cls / n).convert("RGB"))
        ax[i, j].set_title(f"{cls} ({n})", fontsize=8)
        ax[i, j].axis("off")
plt.tight_layout()
plt.savefig(FIG / "samples.png", dpi=200)
plt.close()

example = PROCESSED / "stop" / "road60.png"
img = Image.open(example).convert("RGB")
x = transform(img)                                   # [3, 128, 128]
fig, ax = plt.subplots(1, 5, figsize=(11, 2.6))
ax[0].imshow(img)
ax[0].set_title(f"original {img.size[0]}x{img.size[1]}", fontsize=9)
ax[1].imshow(x.permute(1, 2, 0))                     # back to [128, 128, 3] to show it
ax[1].set_title("after Resize: 128x128", fontsize=9)
for k, (name, cmap) in enumerate([("R", "Reds"), ("G", "Greens"), ("B", "Blues")]):
    ax[2 + k].imshow(x[k], cmap=cmap, vmin=0, vmax=1)
    ax[2 + k].set_title(f"channel {k} ({name}): [128,128]", fontsize=9)
for a in ax:
    a.axis("off")
plt.tight_layout()
plt.savefig(FIG / "preprocess.png", dpi=200)
plt.close()

# the 16 first-layer filters, each [3, 3, 3], scaled to 0..1 to show them as colour images
filters = model.features[0].weight.detach()          # [16, 3, 3, 3]
fig, ax = plt.subplots(2, 8, figsize=(9, 2.6))
for i in range(16):
    f = filters[i].permute(1, 2, 0)
    f = (f - f.min()) / (f.max() - f.min())
    ax[i // 8, i % 8].imshow(f, interpolation="nearest")
    ax[i // 8, i % 8].set_title(f"filter {i}", fontsize=7)
    ax[i // 8, i % 8].axis("off")
plt.tight_layout()
plt.savefig(FIG / "filters.png", dpi=200)
plt.close()

# feature maps of road60 after conv1+ReLU (index 1) and conv2+ReLU (index 4) in model.features
with torch.no_grad():
    a1 = model.features[:2](x.unsqueeze(0))[0]       # [16, 128, 128]
    a2 = model.features[:5](x.unsqueeze(0))[0]       # [32, 64, 64]
print("conv2 channels that are all zero for road60.png:", int((a2.amax(dim=(1, 2)) == 0).sum()), "of 32")
most_active = torch.argsort(a2.mean(dim=(1, 2)), descending=True)[:8]
fig, ax = plt.subplots(2, 9, figsize=(11, 3.4))
for r in range(2):
    ax[r, 0].imshow(x.permute(1, 2, 0))
    ax[r, 0].set_title("input", fontsize=7)
for i in range(8):
    ax[0, i + 1].imshow(a1[i], cmap="gray")
    ax[0, i + 1].set_title(f"conv1 ch{i}", fontsize=7)
    c = int(most_active[i])
    ax[1, i + 1].imshow(a2[c], cmap="gray")
    ax[1, i + 1].set_title(f"conv2 ch{c}", fontsize=7)
for a in ax.ravel():
    a.axis("off")
plt.tight_layout()
plt.savefig(FIG / "feature_maps.png", dpi=200)
plt.close()

# training curve: the epochs I kept from the console output of the run that made the saved model
epochs = [1, 10, 12, 20, 40, 47]
train_acc = [52.13, 92.55, 94.68, 100, 100, 100]
held_out_acc = [54.17, 91.67, 91.67, 79.17, 75.00, 75.00]
plt.figure(figsize=(7, 3.2))
plt.plot(epochs, train_acc, "-o", label="training accuracy")
plt.plot(epochs, held_out_acc, "-s", label="held-out accuracy (called 'test' in train.py)")
plt.axvline(10, color="grey", linestyle="--")
plt.text(10.6, 58, "best held-out: epoch 10\n22/24 = 91.67%", fontsize=8)
plt.xlabel("epoch")
plt.ylabel("accuracy (%)")
plt.xticks(epochs)
plt.ylim(45, 103)
plt.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(FIG / "training.png", dpi=200)
plt.close()

print("figures saved in", FIG)
