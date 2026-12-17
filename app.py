from flask import Flask, render_template, request, redirect, url_for
import pickle
import os
import numpy as np
from skimage.feature import hog
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.transform import resize

app = Flask(__name__)

# Path folder model
MODEL_PATH = "./models"

# Ekstensi file yang diizinkan
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    """Periksa apakah file memiliki ekstensi yang diizinkan."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Fungsi untuk load model
def load_model(model_name, feature_method, train_ratio):
    model_file = os.path.join(MODEL_PATH, f"{model_name}_{feature_method}_model_{train_ratio}.pkl")
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model {model_file} tidak ditemukan.")
    with open(model_file, "rb") as f:
        model = pickle.load(f)
    return model

#Preprocessing gambar
def preprocess_image(filepath, feature_method):
    from skimage.feature import hog
    from skimage.io import imread
    from skimage.color import rgb2gray
    from skimage.transform import resize

    image = imread(filepath)
    image = rgb2gray(image)
    image_resized = resize(image, (128, 128)) 

    if feature_method == "hog":
        features, _ = hog(image_resized, pixels_per_cell=(16, 16), cells_per_block=(2, 2), 
                          block_norm='L2-Hys', visualize=True)
        return features.reshape(1, -1)
    elif feature_method == "none":
        return image_resized.flatten().reshape(1, -1)
    elif feature_method == "pca":
        return image_resized.flatten().reshape(1, -1)
    else:
        raise ValueError(f"Feature method '{feature_method}' tidak dikenal.")

# Halaman utama
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("file")
        if not file or not allowed_file(file.filename):
            return render_template("index.html", error="Invalid file type. Please upload a valid image.")

        filepath = os.path.join("static", "uploads", file.filename)
        file.save(filepath)

        model_name = request.form.get("model")
        feature_method = request.form.get("feature_method")
        train_ratio = request.form.get("train_ratio")
        test_ratio = request.form.get("test_ratio")
        accuracy = request.form.get("accuracy")

        try:
            model = load_model(model_name, feature_method, train_ratio)
        except FileNotFoundError as e:
            return render_template("index.html", error=str(e))

        try:
            input_data = preprocess_image(filepath, feature_method)
        except ValueError as e:
            return render_template("index.html", error=str(e))

        prediction = model.predict(input_data)[0]

        # Redirect ke halaman hasil
        return redirect(
            url_for(
                "result",
                filename=file.filename,
                prediction=prediction,
                model=model_name,
                feature_method=feature_method,
                train_ratio=train_ratio,
                test_ratio=test_ratio,
                accuracy=accuracy
            )
        )
    return render_template("index.html")

# Halaman hasil
@app.route("/result")
def result():
    filename = request.args.get("filename")
    prediction = request.args.get("prediction")
    model = request.args.get("model", "Unknown Model").upper() 
    feature_method = request.args.get("feature_method", "Unknown Feature Method").upper()
    train_ratio = float(request.args.get("train_ratio", 0))  
    test_ratio = request.args.get("test_ratio")
    accuracy = request.args.get("accuracy")

    # Data akurasi statis berdasarkan model dan feature_method
    stats_data = {
        ("SVM", "NONE", 0.6): 0.86,
        ("SVM", "HOG", 0.6): 0.98,
        ("SVM", "NONE", 0.7): 0.87,
        ("SVM", "HOG", 0.7): 0.98,
        ("SVM", "NONE", 0.8): 0.89,
        ("SVM", "HOG", 0.8): 0.98,
        ("Random Forest", "NONE", 0.6): 0.86,
        ("Random Forest", "HOG", 0.6): 0.96,
        ("Random Forest", "NONE", 0.7): 0.86,
        ("Random Forest", "HOG", 0.7): 0.96,
        ("Random Forest", "NONE", 0.8): 0.86,
        ("Random Forest", "HOG", 0.8): 0.96
    }

    # Dapatkan akurasi berdasarkan model dan feature_method
    accuracy = stats_data.get((model, feature_method, train_ratio), "Unknown Accuracy")
    return render_template(
        "result.html",
        filename=filename,
        prediction=prediction,
        model=model,
        feature_method=feature_method,
        train_ratio=train_ratio,
        accuracy=accuracy
    )

if __name__ == "__main__":
    app.run(debug=True)
