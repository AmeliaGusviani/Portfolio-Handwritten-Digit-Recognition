# Portfolio: Handwritten Digit Recognition 

Image Processing · Machine Learning · Web Application

## 1. Project Overview

A handwritten digit recognition system developed to identify numerical characters from images of 2024 Presidential Election vote recapitulation records. The system applies image preprocessing and machine learning algorithms to support accurate digit recognition.

## 2. Problem

During the 2024 Presidential Election vote recapitulation process, handwritten numerical records could potentially be misread when transferred into digital systems. Such errors may affect data accuracy. This project explores image processing and machine learning techniques to help recognize handwritten digits and reduce potential reading errors.

## 3. Solution & Implementation

- Converted handwritten digit images to grayscale and resized them to 128 × 128 pixels.
- Applied Histogram of Oriented Gradients (HOG) for feature extraction.
- Compared Support Vector Machine (SVM) and Random Forest classification models.
- Evaluated model performance using 60:40, 70:30, and 80:20 training-testing splits.
- Developed a Flask-based web application for uploading handwritten digit images and displaying prediction results.

## 4. Technologies Used

- Python
- Flask
- Scikit-image
- HOG (Feature Extraction)
- Support Vector Machine (SVM)
- Random Forest

## 5. Results

The SVM model with HOG feature extraction achieved the highest accuracy of **98.76%** using an 80:20 training-testing split, while the Random Forest model achieved its best accuracy of **96.68%** with the same data split.
