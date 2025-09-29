import cv2
import numpy as np

# Convolution function
def apply_convolution(image, kernel):
    k = kernel.shape[0]
    pad = k // 2
    padded = np.pad(image, pad, mode='constant')
    output = np.zeros_like(image)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded[i:i+k, j:j+k]
            output[i, j] = np.clip(np.sum(region * kernel), 0, 255)
    return output.astype(np.uint8)

# Kernels
box_kernel = np.ones((3,3)) / 9

gaussian = (1/16) * np.array([[1,2,1],[2,4,2],[1,2,1]])
sobel_x = np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
sobel_y = np.array([[-1,-2,-1],[0,0,0],[1,2,1]])
sharpen = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
embossing = np.array([[-2,-1,0],[-1,1,1],[0,1,2]])

filter_names = ['Box', 'Gaussian', 'Sobel X', 'Sobel Y', 'Sharpen', 'Embossing']
kernels = [box_kernel, gaussian, sobel_x, sobel_y, sharpen, embossing]

# Filter selection menu
print("Select a filter to apply:")
for i, name in enumerate(filter_names):
    print(f"{i}: {name}")
choice = input("Enter the filter number: ")
try:
    current = int(choice)
    if current < 0 or current >= len(kernels):
        print("Invalid selection. Defaulting to Box filter.")
        current = 0
except ValueError:
    print("Invalid input. Defaulting to Box filter.")
    current = 0

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    filtered = apply_convolution(gray, kernels[current])
    combined = np.hstack((gray, filtered))
    cv2.imshow(f'Original | {filter_names[current]}', combined)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()

