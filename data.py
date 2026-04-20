import os

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


IMAGE_SIZE = 32
GTSRB_MEAN = (0.3337, 0.3064, 0.3171)
GTSRB_STD = (0.2672, 0.2564, 0.2629)


def build_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, translate=(0.10, 0.10)),
            transforms.ColorJitter(brightness=0.30, contrast=0.30),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(GTSRB_MEAN, GTSRB_STD),
        ])

    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(GTSRB_MEAN, GTSRB_STD),
    ])


def get_dataloaders(data_dir, batch_size=32, num_workers=0, pin_memory=False, val_split=0.2, seed=1):
    train_dir = os.path.join(data_dir, "train")
    test_dir = os.path.join(data_dir, "test")

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(
            f"Training folder not found: {train_dir}. Expected data/train/<class_name>/images."
        )
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(
            f"Test folder not found: {test_dir}. Expected data/test/<class_name>/images."
        )

    train_dataset = datasets.ImageFolder(train_dir, transform=build_transforms(train=True))
    val_dataset = datasets.ImageFolder(train_dir, transform=build_transforms(train=False))
    test_dataset = datasets.ImageFolder(test_dir, transform=build_transforms(train=False))

    indices = list(range(len(train_dataset)))
    targets = train_dataset.targets
    train_indices, val_indices = train_test_split(
        indices,
        test_size=val_split,
        random_state=seed,
        shuffle=True,
        stratify=targets,
    )

    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader, train_dataset.classes
