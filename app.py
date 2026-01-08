from flask import Flask, render_template, request, url_for
import os
import cv2
import numpy as np
from matrixvision import load_image, grayscale, sepia, convolution, rotate_image, svd_compress, blend_images

app = Flask(__name__)
UPLOAD_FOLDER = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def save_image(img, filename):
    path = os.path.join(UPLOAD_FOLDER, filename)
    img_uint8 = np.clip(img * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR))
    return filename

@app.route("/", methods=["GET", "POST"])
def index():
    result_filename = None
    if request.method == "POST":
        file1 = request.files.get("image")
        operation = request.form.get("operation")
        
        if file1 and file1.filename != '':
            path1 = os.path.join(UPLOAD_FOLDER, file1.filename)
            file1.save(path1)
            img1 = load_image(path1)

            if operation == "blend":
                file2 = request.files.get("image2")
                alpha = float(request.form.get("alpha", 0.5))
                if file2 and file2.filename != '':
                    path2 = os.path.join(UPLOAD_FOLDER, file2.filename)
                    file2.save(path2)
                    img2 = load_image(path2)
                    result_img = blend_images(img1, img2, alpha)
                else:
                    result_img = img1
            elif operation == "grayscale":
                result_img = grayscale(img1)
            elif operation == "sepia":
                result_img = sepia(img1)
            elif operation == "blur":
                kernel = np.ones((7,7))
                result_img = convolution(img1, kernel)
            elif operation == "sharpen":
                kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
                result_img = convolution(img1, kernel)
            elif operation == "rotate":
                result_img = rotate_image(img1, 30)
            elif operation == "svd":
                result_img = svd_compress(img1, k=40)
            else:
                result_img = img1

            result_filename = save_image(result_img, "result_" + file1.filename)

    return render_template("index.html", result=result_filename)

if __name__ == "__main__":
    # host='0.0.0.0' is required for the QR code to work on other devices
    app.run(host='0.0.0.0', port=5000, debug=True)