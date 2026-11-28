
import numpy as np
import matplotlib.pyplot as plt
import pywt
from PIL import Image

img = Image.open("flower.jpg").convert("L")
img_array = np.array(img, dtype=float)

wavelet = 'haar'
coeffs = pywt.dwt2(img_array, wavelet)

cA, (cH, cV, cD) = coeffs

zeros = np.zeros_like(cA)

img_Low = pywt.idwt2(
    (cA, (zeros, zeros, zeros)), wavelet
)

img_Horizontal = pywt.idwt2(
    (zeros, (cH, zeros, zeros)), wavelet
)

img_Vertical = pywt.idwt2(
    (zeros, (zeros, cV, zeros)), wavelet
)

img_Diagonal = pywt.idwt2(
    (zeros, (zeros, zeros, cD)), wavelet
)

img_Reconstructed = pywt.idwt2(coeffs, wavelet)

h, w = img_array.shape

img_Low = img_Low[:h, :w]
img_Horizontal = img_Horizontal[:h, :w]
img_Vertical = img_Vertical[:h, :w]
img_Diagonal = img_Diagonal[:h, :w]
img_Reconstructed = img_Reconstructed[:h, :w]


fig, axes = plt.subplots(2, 3, figsize=(15, 10))

axes[0, 0].imshow(img_array, cmap='gray')
axes[0, 0].set_title("Original Image")

axes[0, 1].imshow(img_Low, cmap='gray')
axes[0, 1].set_title("Approximation (Low Frequency)")


details = [
    (axes[0, 2], img_Horizontal, "Horizontal Details"),
    (axes[1, 0], img_Vertical, "Vertical Details"),
    (axes[1, 1], img_Diagonal, "Diagonal Details")
]

for ax, image, title in details:
    limit = np.max(np.abs(image))
    ax.imshow(image, cmap='seismic', vmin=-limit, vmax=limit)
    ax.set_title(title)

axes[1, 2].imshow(img_Reconstructed, cmap='gray')
axes[1, 2].set_title("Reconstructed Image")


for ax in axes.flat:
    ax.axis('off')

plt.tight_layout()
plt.show()
