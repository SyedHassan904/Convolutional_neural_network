import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np
from tensorflow.keras.models import load_model
import cv2


# Load your trained CNN model
model = load_model("myModel.h5")

# EMNIST character mapping: 0-9, A-Z, a-z
characters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

# Preprocess a single letter image for CNN prediction
def preprocess_letter(cropped_img):
    # Convert to grayscale if needed
    if len(cropped_img.shape) == 3:
        img = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
    else:
        img = cropped_img.copy()
    
    # Invert colors: EMNIST is white text on black background
    img = 255 - img

    # Pad to square
    h, w = img.shape
    if h > w:
        pad = (h - w) // 2
        img = cv2.copyMakeBorder(img, 0, 0, pad, pad, cv2.BORDER_CONSTANT, value=0)
    elif w > h:
        pad = (w - h) // 2
        img = cv2.copyMakeBorder(img, pad, pad, 0, 0, cv2.BORDER_CONSTANT, value=0)

    # Resize to 28x28
    img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)

    # Normalize
    img = img.astype("float32") / 255.0

    # Reshape for model
    img = img.reshape(1, 28, 28, 1)
    return img

# Simple MSER-like letter segmentation
def segment_letters(img_pil):
    img = np.array(img_pil.convert("L"))  # grayscale
    _, bw = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    bw = 255 - bw  # invert for contour detection

    # Find contours
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    letters = []
    bounding_boxes = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w*h > 50:  # ignore tiny noise
            cropped = img[y:y+h, x:x+w]
            letters.append(cropped)
            bounding_boxes.append((x, y, w, h))

    # Sort left-to-right
    letters = [x for _, x in sorted(zip([b[0] for b in bounding_boxes], letters))]
    return letters

# Tkinter app
class HandwritingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Offline Handwritten Letter & Number Recognition")

        self.canvas_size = 280
        self.canvas = tk.Canvas(root, bg="white", width=self.canvas_size, height=self.canvas_size)
        self.canvas.pack(padx=10, pady=10)

        self.image = Image.new("L", (self.canvas_size, self.canvas_size), 255)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas.bind("<B1-Motion>", self.draw_lines)

        self.predict_btn = tk.Button(root, text="Predict", command=self.predict)
        self.predict_btn.pack(side=tk.LEFT, padx=10, pady=10)

        self.clear_btn = tk.Button(root, text="Clear", command=self.clear)
        self.clear_btn.pack(side=tk.LEFT, padx=10, pady=10)

        self.result_label = tk.Label(root, text="Draw a character", font=("Arial", 24))
        self.result_label.pack(pady=10)

    def draw_lines(self, event):
        x, y = event.x, event.y
        r = 8
        self.canvas.create_oval(x-r, y-r, x+r, y+r, fill="black")
        self.draw.ellipse([x-r, y-r, x+r, y+r], fill=0)

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, self.canvas_size, self.canvas_size], fill=255)
        self.result_label.config(text="Draw a character")

    def predict(self):
        # Segment letters from canvas
        letters = segment_letters(self.image)
        result_text = ""

        for letter_img in letters:
            img_input = preprocess_letter(letter_img)
            pred = model.predict(img_input)
            index = np.argmax(pred)
            result_text += characters[index]

        self.result_label.config(text=f"Prediction: {result_text if result_text else '?'}")

# Run the app
if __name__ == "__main__":
    root = tk.Tk()
    app = HandwritingApp(root)
    root.mainloop()
