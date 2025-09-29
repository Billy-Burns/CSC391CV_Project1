import rawpy
import numpy as np
import matplotlib.pyplot as plt

pics = [
    "Pictures/APC_0001.dng",
    "Pictures/APC_0002.dng",
    "Pictures/APC_0003.dng",
    "Pictures/APC_0004.dng",
    "Pictures/APC_0005.dng",
    "Pictures/APC_0006.dng"
]

def analyze_patch(raw_image, x0, y0, xsize=100, ysize=100):
    patch = raw_image[y0:y0+ysize, x0:x0+xsize]
    mean = np.mean(patch)
    std = np.std(patch)
    return mean, std, patch

for fname in pics:
    with rawpy.imread(fname) as raw:
        img = raw.raw_image_visible
        print("File:", fname)
        print("Shape:", img.shape, "Type:", img.dtype)
        print("Min:", np.min(img), "Max:", np.max(img))  

        μ, σ, patch = analyze_patch(img, x0=100, y0=100)
        print("Patch mean (μ):", μ)
        print("Patch std deviation (σ):", σ)
    
        print("Patch shape:", patch.shape)

        plt.hist(patch.flatten(), bins=50, range=(np.min(patch), np.max(patch)))
        plt.title(f"Histogram of patch in {fname}")
        plt.xlabel("Pixel Value")
        plt.ylabel("Frequency")
        plt.show()