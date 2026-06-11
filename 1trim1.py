```python
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import tensorflow as tf
from PIL import Image, ImageTk

# =========================
# SETTINGS
# =========================

MODEL_PATH = "rps_model.h5"
PREVIEW_SIZE = (320, 240)
CLASSES = ["Rock", "Paper", "Scissors"]

# Load AI model
model = tf.keras.models.load_model(MODEL_PATH)


def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    img = np.array(image, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)[0]

    class_index = np.argmax(prediction)

    return {
        "class_name": CLASSES[class_index],
        "confidence": float(prediction[class_index]),
    }


class AIClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Rock Paper Scissors Classifier")
        self.root.geometry("550x550")
        self.root.resizable(False, False)

        self.preview_image = None

        self.title_label = tk.Label(
            root,
            text="Rock Paper Scissors Classifier",
            font=("Segoe UI", 18, "bold"),
        )
        self.title_label.pack(pady=(20, 10))

        self.image_label = tk.Label(
            root,
            text="Choose an image",
            width=45,
            height=15,
            relief="solid",
            borderwidth=1,
        )
        self.image_label.pack(pady=10)

        self.choose_button = tk.Button(
            root,
            text="Choose Image",
            command=self.choose_image,
            font=("Segoe UI", 11),
            width=20,
        )
        self.choose_button.pack(pady=10)

        self.result_label = tk.Label(
            root,
            text="Class: -",
            font=("Segoe UI", 15, "bold"),
        )
        self.result_label.pack(pady=(20, 5))

        self.confidence_label = tk.Label(
            root,
            text="Confidence: -",
            font=("Segoe UI", 12),
        )
        self.confidence_label.pack()

        self.path_label = tk.Label(
            root,
            text="",
            font=("Segoe UI", 9),
            wraplength=500,
            fg="gray",
        )
        self.path_label.pack(pady=(20, 0))

    def choose_image(self):
        image_path = filedialog.askopenfilename(
            title="Choose Image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All Files", "*.*"),
            ],
        )

        if not image_path:
            return

        self.show_preview(image_path)
        self.classify(image_path)

    def show_preview(self, image_path):
        image = Image.open(image_path).convert("RGB")
        image.thumbnail(PREVIEW_SIZE)

        self.preview_image = ImageTk.PhotoImage(image)

        self.image_label.configure(
            image=self.preview_image,
            text=""
        )

        self.path_label.configure(text=str(Path(image_path)))

    def classify(self, image_path):
        try:
            result = predict_image(image_path)

            self.result_label.configure(
                text=f"Class: {result['class_name']}"
            )

            self.confidence_label.configure(
                text=f"Confidence: {result['confidence']:.2%}"
            )

        except Exception as error:
            messagebox.showerror(
                "Classification Error",
                str(error)
            )


def main():
    root = tk.Tk()
    AIClassifierApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
```
