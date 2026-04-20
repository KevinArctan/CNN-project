import argparse
import csv
import os
import shutil


def class_dir(class_id):
    return f"{int(class_id):05d}"


def copy_tree_by_class(source_train, output_train):
    for class_name in os.listdir(source_train):
        source_class_dir = os.path.join(source_train, class_name)
        if not os.path.isdir(source_class_dir):
            continue

        target_class_dir = os.path.join(output_train, class_dir(class_name))
        os.makedirs(target_class_dir, exist_ok=True)

        for filename in os.listdir(source_class_dir):
            source_file = os.path.join(source_class_dir, filename)
            target_file = os.path.join(target_class_dir, filename)
            if os.path.isfile(source_file) and not os.path.exists(target_file):
                shutil.copy2(source_file, target_file)


def copy_test_by_csv(source_root, output_test):
    csv_path = os.path.join(source_root, "Test.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Missing label file: {csv_path}")

    with open(csv_path, newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            source_file = os.path.join(source_root, row["Path"])
            target_class_dir = os.path.join(output_test, class_dir(row["ClassId"]))
            target_file = os.path.join(target_class_dir, os.path.basename(row["Path"]))

            if not os.path.isfile(source_file):
                raise FileNotFoundError(f"Missing test image: {source_file}")

            os.makedirs(target_class_dir, exist_ok=True)
            if not os.path.exists(target_file):
                shutil.copy2(source_file, target_file)


def count_images(folder):
    total = 0
    class_count = 0
    for class_name in os.listdir(folder):
        class_path = os.path.join(folder, class_name)
        if os.path.isdir(class_path):
            class_count += 1
            total += sum(
                1 for name in os.listdir(class_path)
                if os.path.isfile(os.path.join(class_path, name))
            )
    return class_count, total


def parse_args():
    parser = argparse.ArgumentParser(description="Convert downloaded GTSRB data to ImageFolder layout.")
    parser.add_argument("--source", type=str, default=r"D:\Pyproject\Data")
    parser.add_argument("--output", type=str, default="data")
    return parser.parse_args()


def main():
    args = parse_args()
    source_train = os.path.join(args.source, "Train")
    source_test = os.path.join(args.source, "Test")
    output_train = os.path.join(args.output, "train")
    output_test = os.path.join(args.output, "test")

    if not os.path.isdir(source_train):
        raise FileNotFoundError(f"Missing training folder: {source_train}")
    if not os.path.isdir(source_test):
        raise FileNotFoundError(f"Missing test folder: {source_test}")

    os.makedirs(output_train, exist_ok=True)
    os.makedirs(output_test, exist_ok=True)

    copy_tree_by_class(source_train, output_train)
    copy_test_by_csv(args.source, output_test)

    train_classes, train_images = count_images(output_train)
    test_classes, test_images = count_images(output_test)
    print(f"Prepared training data: {train_classes} classes, {train_images} images")
    print(f"Prepared test data: {test_classes} classes, {test_images} images")
    print(f"Output folder: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
