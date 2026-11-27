import urllib.request
import cv2
import numpy as np
import matplotlib.pyplot as plt

url_apple = "https://upload.wikimedia.org/wikipedia/commons/1/15/Red_Apple.jpg"
req = urllib.request.Request(url_apple, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req) as resp:
    image_data_apple = np.asarray(bytearray(resp.read()), dtype=np.uint8)

img_bgr_apple = cv2.imdecode(image_data_apple, cv2.IMREAD_COLOR)
img_rgb_apple = cv2.cvtColor(img_bgr_apple, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(6, 4))
plt.imshow(img_rgb_apple)
plt.title(f"Nowy Oryginał ({img_rgb_apple.shape[1]}x{img_rgb_apple.shape[0]})")
plt.axis("off")
plt.show()


new_width_apple = int(img_bgr_apple.shape[1] * 0.5)
new_height_apple = int(img_bgr_apple.shape[0] * 0.5)
img_resized_apple = cv2.resize(img_bgr_apple, (new_width_apple, new_height_apple), interpolation=cv2.INTER_AREA)
img_gray_apple = cv2.cvtColor(img_resized_apple, cv2.COLOR_BGR2GRAY)


img_rotated_apple = cv2.rotate(img_gray_apple, cv2.ROTATE_90_CLOCKWISE)


plt.figure(figsize=(4, 6))
plt.imshow(img_rotated_apple, cmap="gray")
plt.title(f"Wynik: 50%, Grayscale, Obrót 90° ({img_rotated_apple.shape[1]}x{img_rotated_apple.shape[0]})")
plt.axis("off")
plt.show()


print("Wymiary nowej macierzy (wysokość, szerokość):", img_rotated_apple.shape)
print("Nowa macierz obrazu:")
print(img_rotated_apple)
