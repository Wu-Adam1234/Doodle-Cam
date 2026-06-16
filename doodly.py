import cv2
import numpy as np
from rembg import remove
from PIL import Image
import io

def pencil_sketch(input_path, output_path):
    print("Removing background...")
    with open(input_path, "rb") as f:
        img_bytes = f.read()
    removed = remove(img_bytes)
    subject = Image.open(io.BytesIO(removed)).convert("RGBA")
    white_bg = Image.new("RGBA", subject.size, (255, 255, 255, 255))
    white_bg.paste(subject, mask=subject.split()[3])
    img = cv2.cvtColor(np.array(white_bg.convert("RGB")), cv2.COLOR_RGB2BGR)

    print("Applying pencil sketch...")
    smooth = cv2.bilateralFilter(img, 9, 60, 60)

    gray_sketch, _ = cv2.pencilSketch(smooth, sigma_s=60, sigma_r=0.07, shade_factor=0.05)

    gray_img = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    shading = (gray_img.astype(np.float32) * 0.5 + 128).clip(0, 255).astype(np.uint8)
    shaded = cv2.multiply(gray_sketch, shading, scale=1/255)

    edges = cv2.Canny(gray_img, 30, 90)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    edges_inv = cv2.bitwise_not(edges)

    result = cv2.min(shaded, edges_inv)

    cv2.imwrite(output_path, result)
    print("Done! Saved", output_path)

pencil_sketch("test.jpg", "output_sketch.jpg")