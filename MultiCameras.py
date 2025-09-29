import rawpy
import numpy as np
import matplotlib.pyplot as plt
import math

def calculate_fov(sensor_width, focal_length):
    return 2 * math.degrees(math.atan(sensor_width / (2 * focal_length)))

def analyze_patch(raw_image, x0, y0, xsize=100, ysize=100):
    patch = raw_image[y0:y0+ysize, x0:x0+xsize]
    mean = np.mean(patch)
    std = np.std(patch)
    return mean, std, patch

sensor_width_main = 7.3  
focal_length_main = 6.86    
sensor_width_uw = 4.2   
focal_length_uw = 1.57    

fov_main = calculate_fov(sensor_width_main, focal_length_main)
fov_tele = calculate_fov(sensor_width_uw, focal_length_uw)
print(f"Main FOV: {fov_main:.2f} degrees")
print(f"Telephoto FOV: {fov_tele:.2f} degrees")

# Analyze images (replace with your file paths)
for fname, cam in [("Pictures/APC_0013.dng", "Main"), ("Pictures/APC_0012.dng", "Ultra-wide")]:
    with rawpy.imread(fname) as raw:
        img = raw.raw_image_visible
        print(f"{cam} Camera - Shape: {img.shape}, Type: {img.dtype}, Min: {np.min(img)}, Max: {np.max(img)}")
        mu, sigma, patch = analyze_patch(img, x0=100, y0=100)
        print(f"{cam} Camera Patch Mean (μ): {mu}")
        print(f"{cam} Camera Patch Std Dev (σ): {sigma}")
        plt.hist(patch.flatten(), bins=50, range=(np.min(patch), np.max(patch)))
        plt.title(f"Histogram of patch in {cam} camera")
        plt.xlabel("Pixel Value")
        plt.ylabel("Frequency")
        plt.show()