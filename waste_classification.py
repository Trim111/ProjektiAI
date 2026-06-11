from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
from PIL import Image, ImageOps, ImageTk
from tensorflow.keras.models import load_model

# ============================================================
# ROCK PAPER SCISSORS AI CLASSIFIER
# ============================================================

APP_TITLE = "Rock Paper Scissors AI Classifier"
CLASSES_TITLE = "Available Classes"
UPLOAD_BUTTON_TEXT = "Choose Image"
EMPTY_IMAGE_TEXT = "Upload a Rock, Paper or Scissors image"
RESULT_EMPTY_TEXT = "Prediction will appear here"

MODEL_FOLDER = "model"
MODEL_FILE = "keras_model.h5"
LABELS_FILE = "labels.txt"

WINDOW_SIZE = "650x800"
PREVIEW_SIZE = (500, 500)
IMAGE_SIZE = (224, 224)

MAIN_COLOR = "#2196F3"
HIGHLIGHT_COLOR = "#FFD700"

# ============================================================
# LOAD MODEL & LABELS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / MODEL_FOLDER / MODEL_FILE
LABELS_PATH = BASE_DIR / MODEL_FOLDER / LABELS_FILE


def load_labels():
    labels = []

    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        for line in file:
            label = line.strip()

            if not label:
                continue

            parts = label.split(" ", 1)

            if len(parts) == 2 and parts[0].isdigit():
                labels.append(parts[1])
            else:
                labels.append(label)

    return labels


def prepare_image(image_path):
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)

    image = Image.open(image_path).convert("RGB")
    image = ImageOps.fit(
        image,
        IMAGE_SIZE,
        Image.Resampling.LANCZOS
    )

    image_array = np.asarray(image)

    normalized_image_array = (
        image_array.astype(np.float32) / 127.5
    ) - 1

    data[0] = normalized_image_array

    return data


def classify_image(image_path):
    data = prepare_image(image_path)

    prediction = model.predict(
        data,
        verbose=0
    )

    index = int(np.argmax(prediction[0]))
    class_name = class_names[index]
    confidence_score = float(prediction[0][index])

    return index, class_name, confidence_score


def show_image_preview(file_path):
    image = Image.open(file_path).convert("RGB")
    image.thumbnail(PREVIEW_SIZE)

    photo = ImageTk.PhotoImage(image)

    image_label.config(
        image=photo,
        text=""
    )

    image_label.image = photo


def highlight_class(index):
    for i, label in enumerate(class_labels):

        if i == index:
            label.config(
                bg=HIGHLIGHT_COLOR,
                font=("Arial", 14, "bold")
            )
        else:
            label.config(
                bg="white",
                font=("Arial", 12)
            )


def upload_image():
    file_path = filedialog.askopenfilename(
        title="Choose Rock, Paper or Scissors Image",
        filetypes=[
            (
                "Image files",
                "*.png;*.jpg;*.jpeg;*.bmp;*.webp"
            ),
            ("All files", "*.*"),
        ],
    )

    if not file_path:
        return

    try:
        show_image_preview(file_path)

        index, class_name, confidence = classify_image(
            file_path
        )

    except Exception as error:
        messagebox.showerror(
            "Error",
            f"Failed to classify image:\n{error}"
        )
        return

    result_label.config(
        text=(
            f"Prediction: {class_name}\n"
            f"Confidence: {confidence * 100:.2f}%"
        )
    )

    highlight_class(index)


# ============================================================
# LOAD MODEL
# ============================================================

try:
    model = load_model(
        MODEL_PATH,
        compile=False
    )

    class_names = load_labels()

except Exception as error:
    messagebox.showerror(
        "Model Error",
        f"Model or labels could not be loaded:\n{error}",
    )
    raise


# ============================================================
# GUI
# ============================================================

app = tk.Tk()

app.title(APP_TITLE)
app.geometry(WINDOW_SIZE)
app.resizable(True, True)

title_label = tk.Label(
    app,
    text=APP_TITLE,
    font=("Arial", 18, "bold")
)
title_label.pack(pady=10)

image_label = tk.Label(
    app,
    text=EMPTY_IMAGE_TEXT,
    font=("Arial", 14),
    bg="lightgray",
    relief="groove",
    width=45,
    height=14,
)
image_label.pack(pady=20)

upload_button = tk.Button(
    app,
    text=UPLOAD_BUTTON_TEXT,
    command=upload_image,
    font=("Arial", 14),
    bg=MAIN_COLOR,
    fg="white",
)
upload_button.pack(pady=10)

classes_frame = tk.Frame(
    app,
    relief="groove",
    borderwidth=2
)
classes_frame.pack(
    pady=20,
    padx=20,
    fill="x"
)

classes_title = tk.Label(
    classes_frame,
    text=CLASSES_TITLE,
    font=("Arial", 14, "bold")
)
classes_title.pack()

class_labels = []

for class_name in class_names:

    label = tk.Label(
        classes_frame,
        text=class_name,
        font=("Arial", 12),
        anchor="w",
        width=40,
        bg="white",
    )

    label.pack(
        fill="x",
        padx=5,
        pady=2
    )

    class_labels.append(label)

result_label = tk.Label(
    app,
    text=RESULT_EMPTY_TEXT,
    font=("Arial", 14),
    wraplength=500,
    justify="center",
)
result_label.pack(pady=20)

app.mainloop()
