SVM Shark Gender Classifier (SMO Algorithm)
This project implements a Support Vector Machine (SVM) from scratch in C, using the Sequential Minimal Optimization (SMO) algorithm. As a practical experiment, the model is trained to distinguish between male and female Great White Sharks based on morphological data.

🦈 Project Overview
Using C for machine learning allows for high-performance computation and a deeper understanding of how optimization boundaries are formed. This specific implementation focuses on binary classification using a dataset of shark measurements.

🛠️ Implementation Details
Language: Pure C (C99 standard).

Optimization: SMO algorithm (avoids heavy quadratic programming libraries).

Use Case: Binary classification of biological data (Shark Gender).

Kernel: Currently supports Linear Kernel (suitable for linearly separable morphological features).

📊 The Dataset: Great White Sharks
The model expects input features that characterize the physical dimensions of the sharks, such as:

Total Length

Width of pelvic fins

Presence/absence of specific markers (encoded numerically)

The goal is to find the optimal hyperplane that separates the two classes (Male vs. Female) with the maximum margin.

🧠 Why SVM for this?
SVMs are particularly effective for biological classification because:

They work well with high-dimensional data.

The Margin Maximization helps in generalizing the model even with smaller datasets (often common in marine biology research).

It provides a clear "decision boundary" that can be interpreted by researchers.
