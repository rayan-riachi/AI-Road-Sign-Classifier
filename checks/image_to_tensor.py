# Check: what happens to one image when it's prepared for the model.
# Expected: shape [3, 128, 128], float32, values between 0 and 1

from PIL import Image
from torchvision import transforms

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
image_path = PROJECT_ROOT / "data" / "processed" / "stop" / "road60.png"

# RGBA -> RGB (drops the transparency channel)
image = Image.open(image_path).convert("RGB")

# same steps as road_sign_dataset.py
transform = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])

tensor_image = transform(image)

print("Shape:", tensor_image.shape)            # [channels, height, width]
print("Data type:", tensor_image.dtype)        # float32 (ToTensor divides by 255)
print("Minimum value:", tensor_image.min())
print("Maximum value:", tensor_image.max())
print("Red channel shape:", tensor_image[0].shape)     # [128, 128]
print("Green channel shape:", tensor_image[1].shape)
print("Blue channel shape:", tensor_image[2].shape)
