import cv2
import numpy as np
from PIL import Image

def crayon_effect (input_path, output_path):
	img = cv2.imread (input_path)
	img_small = cv2.resize (img, (img.shape[1]//4, img.shape[0]//4))
	img_small = cv2.resize (img_small, (img.shape[1], img.shape[0]))
	gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)
	blur = cv2.GaussianBlur(gray, (5, 5), 0)
	edges = cv2.Canny(blur, 30, 80)
	edges = cv2.bitwise_not(edges)
	hsv = cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV)
	hsv[:,:,1] = cv2.multiply(hsv[:,:,1], 2.0)
	saturated = cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
	noise = np.random.normal(0, 15, saturated.shape).astype(np.int16)
	textured = np.clip(saturated.astype(np.int16) + noise, 0, 255).astype(np.uint8)
	edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
	result = cv2.multiply(textured, edges_colored, scale=1/225)
	cv2.imwrite(output_path, result)
	print("Done! Saved to", output_path)

crayon_effect("test.jpg", "output_crayon.jpg")
