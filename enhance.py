from PIL import Image
import numpy as np
import cv2

img = cv2.imread("outputs/synthetic_mri.png", cv2.IMREAD_GRAYSCALE)


img_norm = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)


clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
img_clahe = clahe.apply(img_norm)

cv2.imwrite("outputs/synthetic_mri_enhanced.png", img_clahe)

print("Enhanced image saved to outputs/synthetic_mri_enhanced.png")