# Step 4: train the CNN and save the best weights to models/best_road_sign_model.pth
#
# 118 images -> random 80/20 split (94 train, 24 held out), 50 epochs, Adam lr=0.001.
# The weights are saved every time the held-out accuracy gets a new best, so the
# saved model is the best epoch and not the last one (the model overfits after ~epoch 10).
# Note: the 24 held-out images are called "test" here but they are used to pick the
# best epoch, so they are really a validation set (see report, Chapter 6).
# No random seed, so each run gives a different split.
# Run: python src/train.py   (a few minutes on CPU)

from pathlib import Path
import torch
from torch.utils.data import DataLoader, random_split
from torch import nn
from road_sign_dataset import RoadSignDataset
from model_CNN import RoadSignModel


PROJECT_ROOT = Path(__file__).resolve().parent.parent
data_dir = PROJECT_ROOT / "data" / "processed"
model_path = PROJECT_ROOT / "models" / "best_road_sign_model.pth"
model_path.parent.mkdir(parents=True, exist_ok=True)


# ----- data -----
dataset = RoadSignDataset(data_dir)

total_size = len(dataset)                 # 118

train_size = int(0.8 * total_size)        # 94
test_size = total_size - train_size       # 24

# random_split shuffles the 118 indices and cuts them into two groups
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

# batches: images [12, 3, 128, 128], labels [12]
# shuffle the training set since the files are sorted by class
train_loader = DataLoader(train_dataset, batch_size=12, shuffle=True)   # 8 batches
test_loader = DataLoader(test_dataset, batch_size=12, shuffle=False)    # 2 batches


# ----- model, loss, optimizer -----
model = RoadSignModel()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# Adam adapts the step size for each weight, 0.001 is the usual default

best_test_accuracy = 0
num_epochs = 50


for epoch in range(num_epochs):
    total_loss = 0
    correct = 0
    total = 0

    # no model.train()/eval() needed: there is no dropout or batchnorm

    for batch_images, batch_labels in train_loader:
        logits = model(batch_images)              # [12, 2]

        loss = loss_fn(logits, batch_labels)      # average loss of the batch

        optimizer.zero_grad()   # PyTorch adds gradients up, so clear them first
        loss.backward()         # gradient of the loss for every weight
        optimizer.step()        # moves every weight a small step to lower the loss

        total_loss += loss.item()   # .item(): one-value tensor -> Python number

        predictions = logits.argmax(dim=1)        # index of the bigger score, [12]
        correct += (predictions == batch_labels).sum().item()
        total += batch_labels.size(0)             # images in this batch

    average_loss = total_loss / len(train_loader)   # 8 batches
    train_accuracy = correct / total                # measured while the weights change

    # ----- held-out images -----
    test_correct = 0
    test_total = 0

    with torch.no_grad():       # no learning here, so no gradients
        for batch_images, batch_labels in test_loader:
            logits = model(batch_images)

            predictions = logits.argmax(dim=1)

            test_correct += (predictions == batch_labels).sum().item()
            test_total += batch_labels.size(0)

    test_accuracy = test_correct / test_total      # out of 24, 1 image = 4.17 %

    # ">" so a tie keeps the earlier epoch
    if test_accuracy > best_test_accuracy:
        best_test_accuracy = test_accuracy
        torch.save(model.state_dict(), model_path)   # only the weights

    print(
        "Epoch:", epoch + 1,
        "Average loss:", average_loss,
        "Train accuracy:", train_accuracy,
        "Test accuracy:", test_accuracy,
        "Best test accuracy:", best_test_accuracy
    )
