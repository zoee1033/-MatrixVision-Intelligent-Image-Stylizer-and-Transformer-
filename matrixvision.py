import cv2
import numpy as np

def load_image(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img / 255.0

def grayscale(img):
    gray_matrix = np.array([[0.299, 0.587, 0.114], [0.299, 0.587, 0.114], [0.299, 0.587, 0.114]])
    return np.clip(img @ gray_matrix.T, 0, 1)

def sepia(img):
    sepia_matrix = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]])
    return np.clip(img @ sepia_matrix.T, 0, 1)

def convolution(img, kernel):
    kernel = kernel / np.sum(kernel) if np.sum(kernel) != 0 else kernel
    result = np.zeros_like(img)
    for i in range(3):
        result[:, :, i] = cv2.filter2D(img[:, :, i], -1, kernel)
    return result

def rotate_image(img, angle):
    h, w, _ = img.shape
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1)
    return cv2.warpAffine(img, matrix, (w, h))

def blend_images(img1, img2, alpha=0.5):
    # This line was causing your error. Ensure it ends exactly at the parenthesis.
    img2_resized = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    return np.clip(alpha * img1 + (1 - alpha) * img2_resized, 0, 1)

def svd_compress(img, k=50):
    compressed = np.zeros_like(img)
    for i in range(3):
        U, S, V = np.linalg.svd(img[:, :, i], full_matrices=False)
        compressed[:, :, i] = U[:, :k] @ np.diag(S[:k]) @ V[:k, :]
    return np.clip(compressed, 0, 1)