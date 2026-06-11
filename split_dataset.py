import os
import shutil
import random
from sklearn.model_selection import train_test_split

# ==============================
# Folderi i dataset-it
# ==============================
dataset_dir = os.path.dirname(os.path.abspath(__file__))

# ==============================
# Klasat për Rock Paper Scissors
# Duhet me pas folderat:
# rock/
# paper/
# scissors/
# ==============================
categories = ["rock", "paper", "scissors"]

# ==============================
# Folderat output
# ==============================
output_dirs = {
    "train": "output/train/",
    "test": "output/test/",
    "val": "output/val/"
}

# Llojet e fotove që lejohen
valid_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

# ==============================
# Maksimumi i fotove për klasë
# ==============================
max_images = 200

# Krijimi i folderave train/test/val
for output_dir in output_dirs.values():
    for category in categories:
        os.makedirs(os.path.join(output_dir, category), exist_ok=True)

# ==============================
# Ndarja e dataset-it
# ==============================
for category in categories:

    category_path = os.path.join(dataset_dir, category)
    images = []

    # Merr fotot nga folderi
    for root, _, files in os.walk(category_path):
        for f in files:
            if os.path.splitext(f)[1].lower() in valid_exts:
                images.append(os.path.join(root, f))

    # Përziej fotot
    random.shuffle(images)

    # Merr maksimumi 200 foto
    images = images[:max_images]

    # Kontrollo nëse ka pak foto
    if len(images) < 30:
        print(f"⚠ Warning: '{category}' has only {len(images)} images.")

    # 70% train
    # 30% temp
    train, temp = train_test_split(
        images,
        test_size=0.3,
        random_state=42
    )

    # Nga 30%:
    # 10% validation
    # 20% test
    validate, test = train_test_split(
        temp,
        test_size=0.67,
        random_state=42
    )

    # ==============================
    # Kopjimi i fotove
    # ==============================

    for img in train:
        shutil.copy(
            img,
            os.path.join(output_dirs["train"], category)
        )

    for img in validate:
        shutil.copy(
            img,
            os.path.join(output_dirs["val"], category)
        )

    for img in test:
        shutil.copy(
            img,
            os.path.join(output_dirs["test"], category)
        )

    print(
        f"✅ {category}: "
        f"{len(train)} train | "
        f"{len(validate)} val | "
        f"{len(test)} test"
    )

print("\n🎉 Rock Paper Scissors dataset split completed successfully.")
