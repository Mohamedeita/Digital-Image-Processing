
# ==============================================================================
# Digital Image Processing (DIP)
# Wavelet Transform Filtering on Noisy Image
# ==============================================================================
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pywt

# Read the image and convert to grayscale
img = Image.open("C:\\Users\\Eita\\Desktop\\DIP\\Noise_salt_and_pepper.png").convert("L")
img_array = np.array(img, dtype=np.float32)

# Add Gaussian Noise to create a noisy image
rng = np.random.default_rng(42)
noise = rng.normal(loc=0, scale=25, size=img_array.shape)
noisy_img = np.clip(img_array + noise, 0, 255).astype(np.float32)

# Wavelet Transform (2D Discrete Wavelet Transform)
wavelet = "db4"
level = 2
coeffs = pywt.wavedec2(noisy_img, wavelet=wavelet, level=level)

# Threshold detail coefficients to reduce noise
cA, details = coeffs[0], coeffs[1:]
sigma = np.median(np.abs(details[-1][2])) / 0.6745
threshold = sigma * np.sqrt(2 * np.log(noisy_img.size))

filtered_details = []
for cH, cV, cD in details:
  filtered_details.append((
      pywt.threshold(cH, value=threshold, mode="soft"),
      pywt.threshold(cV, value=threshold, mode="soft"),
      pywt.threshold(cD, value=threshold, mode="soft"),
  ))

# Back to spatial domain (Inverse 2D DWT)
img_wavelet = np.clip(
    pywt.waverec2([cA] + filtered_details, wavelet=wavelet), 0, 255
).astype(np.uint8)

# Show results
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.title("Original")
plt.imshow(img_array.astype(np.uint8), cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Noisy Image")
plt.imshow(noisy_img.astype(np.uint8), cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Wavelet Filtered")
plt.imshow(img_wavelet, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()