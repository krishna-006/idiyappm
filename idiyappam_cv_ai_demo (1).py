# idiyappam_cv_ai_demo.py

import cv2
import numpy as np

# Load Image
def load_image(path):
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray

# Preprocess Image
def preprocess_image(gray_img):
    blurred = cv2.GaussianBlur(gray_img, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    return edges

# Skeletonization (Thinning)
def skeletonize(img):
    size = np.size(img)
    skel = np.zeros(img.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    done = False

    while not done:
        eroded = cv2.erode(img, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(img, temp)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded.copy()
        zeros = size - cv2.countNonZero(img)
        if zeros == size:
            done = True

    return skel

# Find Endpoints in Skeleton
def find_endpoints(skel_img):
    endpoints = []
    rows, cols = skel_img.shape
    for y in range(1, rows - 1):
        for x in range(1, cols - 1):
            if skel_img[y, x] == 255:
                neighborhood = skel_img[y - 1:y + 2, x - 1:x + 2]
                count = cv2.countNonZero(neighborhood) - 1
                if count == 1:
                    endpoints.append((x, y))
    return endpoints

# Draw Detected Points
def draw_endpoints(original_img, endpoints):
    for (x, y) in endpoints:
        cv2.circle(original_img, (x, y), 3, (0, 0, 255), -1)
    return original_img

# Main Flow
def main():
    img_path = 'idiyappam_samplee.jpg'  # Replace with your image path
    img, gray = load_image(img_path)

    edges = preprocess_image(gray)
    skeleton = skeletonize(edges)
    endpoints = find_endpoints(skeleton)

    output_img = draw_endpoints(img.copy(), endpoints)

    cv2.imshow("Original", img)
    cv2.imshow("Skeleton", skeleton)
    cv2.imshow("Detected Endpoints", output_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
