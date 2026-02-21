import struct
import random
from PIL import Image, ImageOps
import numpy as np

class MnistLoader:

  @staticmethod
  def loadImages(filePath):
    with open(filePath, 'rb') as f:
      magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))

      images = []
      for _ in range(num_images):
        image = []
        for _ in range(rows*cols):
          pixel = struct.unpack(">B", f.read(1))[0]
          image.append(pixel / 255.0)
        images.append(image)

      return images


  @staticmethod
  def loadLabels(filePath):
    with open(filePath, 'rb') as f:
      magic, num_labels = struct.unpack(">II", f.read(8))

      labels = []
      for _ in range(num_labels):
        label = struct.unpack(">B", f.read(1))[0]
        labels.append(label)

      return labels


  @staticmethod
  def loadDataset(train_images_path, train_labels_path,
                   test_images_path, test_labels_path):

    iTrain = MnistLoader.loadImages(train_images_path)
    lTrain = MnistLoader.loadLabels(train_labels_path)

    iTest = MnistLoader.loadImages(test_images_path)
    lTest = MnistLoader.loadLabels(test_labels_path)

    return (iTrain, lTrain), (iTest, lTest)

def augmentImage(flatImage):
  imgArray = np.array(flatImage).reshape(28,28)

  img = Image.fromarray((imgArray * 255).astype(np.uint8))

  angle = random.uniform(-10, 10)
  img = img.rotate(angle, fillcolor = 0)

  maxShift = 2
  shiftX = random.randint(-maxShift, maxShift)
  shiftY = random.randint(-maxShift, maxShift)

  img = img.transform(
    img.size,
    Image.AFFINE,
    (1, 0, shiftX, 0, 1, shiftY),
    fillcolor=0)

  imgNp = np.array(img).astype(np.float32)
  noise = np.random.normal(0, 3, imgNp.shape)
  imgNp += noise

  imgNp = np.clip(imgNp, 0, 255)

  return (imgNp / 255.0).reshape(784).tolist()
