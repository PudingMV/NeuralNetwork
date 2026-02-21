import tkinter as tk
import pickle
import numpy as np
from PIL import Image, ImageDraw, ImageOps

with open("trainedNetwork.pkl", "rb") as f:
  network = pickle.load(f)


CANVAS_SIZE = 280
BRUSH_SIZE = 6


class DigitUI:
  def __init__(self, root):
    self.root = root
    self.root.title("Digit Recognizer")

    self.canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black")
    self.canvas.pack()

    self.label = tk.Label(root, text="Draw a digit", font=("Arial", 24))
    self.label.pack()

    self.clearButton = tk.Button(root, text="Clear", command=self.clear)
    self.clearButton.pack()

    self.canvas.bind("<B1-Motion>", self.draw)

    self.canvas.bind("<B3-Motion>", self.erase)


    self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), "black")
    self.draw_image = ImageDraw.Draw(self.image)


  def draw(self, event):
    self.__paint(event.x, event.y, "white")

  def erase(self, event):
    self.__paint(event.x, event.y, "black")

  def __paint(self, x, y, color):
    x1 = x - BRUSH_SIZE
    y1 = y - BRUSH_SIZE
    x2 = x + BRUSH_SIZE
    y2 = y + BRUSH_SIZE

    self.canvas.create_oval(x1, y1, x2, y2, fill = color, outline=color)
    self.draw_image.ellipse([x1, y1, x2, y2], fill=color)

    self.predict()


  def clear(self):
    self.canvas.delete("all")
    self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), "black")
    self.draw_image = ImageDraw.Draw(self.image)
    self.label.config(text="Draw a digit")


  def predict(self):
    """img = self.image.resize((28,28))

    img = ImageOps.invert(img)

    pixels = list(img.getdata())

    inputs = [p / 255.0 for p in pixels]

    prediction = network.Classify(inputs)

    self.label.config(text=f"Prediction: {prediction}")"""

    img = np.array(self.image)
    #img = 255 - img

    coords = np.column_stack(np.where(img>20))
    if coords.shape[0] == 0:
      return

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    img = img[y_min:y_max+1, x_min:x_max+1]

    pilImg = Image.fromarray(img)
    pilImg = pilImg.resize((20, 20), Image.Resampling.LANCZOS)

    newImg = Image.new("L", (28,28), 0)
    newImg.paste(pilImg, (4, 4))

    pixels = np.array(newImg).astype(np.float32) / 255.0
    inputs = pixels.reshape(784).tolist()

    prediction = network.Classify(inputs)
    self.label.config(text=f"Prediction: {prediction}")

if __name__=="__main__":
  root = tk.Tk()
  app = DigitUI(root)
  root.mainloop()
