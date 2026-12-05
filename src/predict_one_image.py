# Step 5: classify one image with the trained model.
# Run: python src/predict_one_image.py   then type the image path
# The model always answers stop or traffic_light (there is no "none" class).
# "Confidence" = softmax score of the chosen class, not a real probability of being right.

from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from model_CNN import RoadSignModel


user_input = input("Enter image path: ")
# strip quotes so a path pasted with "Copy as path" works
image_path = Path(user_input.strip().strip('"'))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
model_path = PROJECT_ROOT / "models" / "best_road_sign_model.pth"

# same order as the dataset labels (sorted folder names)
class_names = ["stop", "traffic_light"]

# must be the same preprocessing as in training
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


image = Image.open(image_path).convert("RGB")
image_tensor = transform(image)                 # [3, 128, 128]

image_tensor = image_tensor.unsqueeze(0)        # [1, 3, 128, 128], the model wants a batch


model = RoadSignModel()
model.load_state_dict(torch.load(model_path))   # trained on CPU, so no map_location needed
model.eval()   # evaluation mode (only matters for dropout/batchnorm, kept as a habit)


with torch.no_grad():   # only predicting, so PyTorch does not need to track gradients
    logits = model(image_tensor)                        # [1, 2]
    prediction = logits.argmax(dim=1).item()            # 0 or 1
    probabilities = torch.softmax(logits, dim=1)        # [1, 2], adds up to 1
    confidence = probabilities[0][prediction].item()

predicted_class = class_names[prediction]

print("Image:", image_path)
print("Prediction:", predicted_class)
print("Confidence:", round(confidence, 4))

print("Class probabilities:")
for class_name, probability in zip(class_names, probabilities[0]):
    print(class_name, ":", round(probability.item(), 4))
