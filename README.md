# AI Road Sign Classifier (stop sign vs traffic light)

A small CNN in PyTorch that looks at a photo and says if it shows a **stop sign** or a
**traffic light**. Personal project to learn image classification from scratch:
building the dataset from XML labels, writing the Dataset class, the CNN and the
training loop by hand, and then checking where the model fails.

Full write-up: [`report/Road_Sign_Classifier_Report.pdf`](report/Road_Sign_Classifier_Report.pdf)

## Results

- Data: Kaggle "Road Sign Detection" (877 images). Only images with **only** stop signs
  (65) or **only** traffic lights (53) are used -> 118 images, split 94 train / 24 held out.
- Best held-out accuracy: **91.67 % (22/24)** at epoch 10. After that the training
  accuracy goes to 100 % and the held-out accuracy drops to 75 % (overfitting), so the
  best epoch is saved, not the last one. With only 24 held-out images this depends a lot
  on the random split: other runs gave between 79 % and 96 %.
- On 50 Kaggle images the model never saw (with other signs in them too): **36/50**.
  Good on traffic lights (33/37) but bad on small, far-away stop signs (3/13). In the
  training images the median stop sign covers 12.9 % of the picture, in these new images
  only 0.5 %, so the model partly learned the type of picture instead of the sign.

## Project layout

```
src/                       the pipeline, in this order
  prepare_kaggle_dataset.py  1. XML labels -> data/processed/stop, traffic_light
  road_sign_dataset.py       2. Dataset class (folder name -> label, resize to 128x128)
  model_CNN.py               3. the CNN (2 conv blocks + 2 linear layers, 2.1M parameters)
  train.py                   4. training, saves models/best_road_sign_model.pth
  predict_one_image.py       5. classify one image
checks/                    small scripts I used to test each step
learning/                  first experiments (a hand-checkable convolution, an MLP model)
models/                    trained weights
report/                    LaTeX report + the script that made its figures
```

## How to run

```
pip install -r requirements.txt
```

The data is not in this repo. Download the Kaggle "Road Sign Detection" dataset and put
it in `data/raw/kaggle_road_sign/` (with its `annotations/` and `images/` folders), then:

```
python checks/check_kaggle_annotations.py   # optional, prints 65 / 53 / 63
python src/prepare_kaggle_dataset.py        # builds data/processed/
python src/train.py                         # 50 epochs, a few minutes on CPU
python src/predict_one_image.py             # then type an image path
```

`predict_one_image.py` works without the data, using the saved model in `models/`.

Note: the folder used to train the saved model had one extra image
(`Canada_Stop_sign.svg.png`, a drawing I added to test predictions) and was missing
`road876.png`, so re-running the prepare script gives a slightly different set
(report, Section 3.5). There is no random seed, so every training run gives a
different split.

---

© 2026 Rayan Riachi. All rights reserved.
