# GTSRB Pure CNN Classification

This version is simplified for a course project requirement: image classification must be done with a pure CNN.

## Dataset Layout

Use the standard `torchvision.datasets.ImageFolder` directory format:

```text
data/
  train/
    00000/
    00001/
    ...
  test/
    00000/
    00001/
    ...
```

Each class folder contains images for that class. GTSRB has 43 classes.

If your downloaded dataset has this public GTSRB layout:

```text
Data/
  Train/
    0/
    1/
    ...
  Test/
    00000.png
    00001.png
    ...
  Train.csv
  Test.csv
```

convert it first:

```bash
python prepare_data.py --source D:\Pyproject\Data --output data
```

The script creates zero-padded class folders such as `00000`, `00001`, ..., `00042`, so the `ImageFolder` class index matches the original GTSRB `ClassId`.

## Model

The model in `model.py` is a plain CNN:

```text
Conv -> ReLU -> BatchNorm -> MaxPool
Conv -> ReLU -> BatchNorm -> MaxPool
Conv -> ReLU -> BatchNorm -> MaxPool
Conv -> ReLU -> BatchNorm -> MaxPool
Flatten -> Linear -> ReLU -> Dropout -> Linear(43)
```

Spatial Transformer Network code has been removed.

## Data Augmentation

Training uses simple, reasonable augmentations:

- random rotation
- random translation
- brightness and contrast jitter with positive ranges
- random horizontal flip

Test images only use resize, tensor conversion, and normalization.

## Train

```bash
python main.py
```

Common options:

```bash
python main.py --data data --epochs 20 --batch-size 64 --lr 0.001
```

The script prints train loss and test accuracy after every epoch. The best checkpoint is saved to:

```text
model/best_cnn.pth
```

## Evaluate

```bash
python evaluate.py --checkpoint model/best_cnn.pth
```

Optional confusion matrix:

```bash
python evaluate.py --checkpoint model/best_cnn.pth --confusion-matrix
```

## Predict One Image

```bash
python main.py --image path/to/image.png --checkpoint model/best_cnn.pth
```

This prints the predicted class folder name and confidence.
