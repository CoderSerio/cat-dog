import tkinter as tk
from tkinter import filedialog, messagebox

import joblib
from PIL import Image, ImageTk

from index import ROOT, model_file, predict_photo


class CatDogClassifierGUI:
    def __init__(self, model, method="pixels"):
        self.root = tk.Tk()
        self.root.title(f"Cat-Dog ({method})")
        self.model = model
        self.method = method
        self.image_label = tk.Label(self.root)
        self.image_label.pack()
        tk.Button(self.root, text="UPLOAD IMAGE", command=self.load_image).pack()
        self.result_label = tk.Label(self.root)
        self.result_label.pack()
        self.root.mainloop()

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if not path:
            return
        try:
            animal = predict_photo(self.model, self.method, path)
            with Image.open(path) as image:
                preview = image.convert("RGB")
            preview.thumbnail((640, 480))
            window_img = ImageTk.PhotoImage(preview)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not read the image", str(error))
            return
        self.image_label.config(image=window_img)
        self.image_label.image = window_img
        self.result_label.config(text="这是猫猫" if animal == "cat" else "这是狗狗")


if __name__ == "__main__":
    method = "hog"
    path = model_file(method)
    if not path.is_file():
        # Older checkouts ship a fitted logistic regression on 100 x 100 RGB inputs.
        method = "pixels"
        path = ROOT / "model" / "cat-dog.pkl"
    CatDogClassifierGUI(joblib.load(path), method)
