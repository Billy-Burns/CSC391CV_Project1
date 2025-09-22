import rawpy
import numpy as np
import matplotlib.pyplot as plt

# List of DNG files for either dark frames or bright frames
files = ["dark1.dng", "dark2.dng", "dark3.dng"]  # Or use bright files

def analyze_patch(raw_image, x0, y0, xsize=100, ysize=100):
    patch = raw_image[y0:y0+ysize, x0:x0+xsize]
    mean = np.mean(patch)
    std = np.std(patch)
    return mean, std, patch

for fname in files:
    with rawpy.imread(fname) as raw:
        img = raw.raw_image_visible
        print("File:", fname)
        print("Shape:", img.shape, "Type:", img.dtype)
        print("Min:", np.min(img), "Max:", np.max(img))

        # Pick a region (adjust as needed)
        μ, σ, patch = analyze_patch(img, x0=100, y0=100)
        print("Patch mean:", μ)
        print("Patch std deviation:", σ)
        
        # Histogram
        plt.hist(patch.flatten(), bins=50, range=(np.min(patch), np.max(patch)))
        plt.title(f"Histogram of patch in {fname}")
        plt.xlabel("Pixel Value")
        plt.ylabel("Frequency")
        plt.show()