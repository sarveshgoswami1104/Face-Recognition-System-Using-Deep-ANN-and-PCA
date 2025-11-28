# Enhanced Face Recognition using PCA + Deep ANN without face_recognition

import numpy as np
import cv2
import os
from scipy.linalg import svd
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

# ----------------------- Image Loader with Augmentation -----------------------
def read_images_from_folder(folder_path, image_size=(100, 100), max_classes=None, augment=True):
    X, y, label_map = [], [], {}
    label_id = 0
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    for person_name in sorted(os.listdir(folder_path)):
        if max_classes and label_id >= max_classes:
            break
        person_path = os.path.join(folder_path, person_name)
        if not os.path.isdir(person_path):
            continue
        label_map[label_id] = person_name
        count = 0
        for img_name in os.listdir(person_path):
            if count >= 96:
                break
            if not img_name.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')):
                continue
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(30, 30))
            if len(faces) == 0:
                print(f"Warning: Skipping {img_path}, faces detected: 0")
                continue
            x, y_, w, h = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)[0]
            face_image = gray[y_:y_+h, x:x+w]
            face_image = cv2.resize(face_image, image_size)
            img_flat = face_image.flatten() / 255.0
            X.append(img_flat)
            y.append(label_id)
            count += 1
            if augment:
                flipped = cv2.flip(face_image, 1).flatten() / 255.0
                noisy = np.clip(face_image + np.random.normal(0, 10, face_image.shape), 0, 255).astype(np.uint8)
                noisy_flat = noisy.flatten() / 255.0
                bright = np.clip(face_image * 1.2, 0, 255).astype(np.uint8)
                bright_flat = bright.flatten() / 255.0
                X.extend([flipped, noisy_flat, bright_flat])
                y.extend([label_id] * 3)
        label_id += 1
    print("Class distribution:", Counter(y))
    return np.array(X), np.array(y), label_map

def read_imposters(imposter_folder, image_size=(100, 100)):
    X_imp = []
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    for img_name in os.listdir(imposter_folder):
        if not img_name.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')):
            continue
        img_path = os.path.join(imposter_folder, img_name)
        img = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(30, 30))
        if len(faces) == 0:
            print(f"Warning: Skipping {img_path}, faces detected: 0")
            continue
        x, y_, w, h = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)[0]
        face_image = gray[y_:y_+h, x:x+w]
        face_image = cv2.resize(face_image, image_size)
        X_imp.append(face_image.flatten() / 255.0)
    return np.array(X_imp)

# ----------------------- PCA -----------------------
def apply_pca(X, num_components):
    mean = np.mean(X, axis=0)
    X_centered = X - mean
    U, S, Vt = svd(X_centered, full_matrices=False)
    components = Vt[:num_components]
    X_pca = np.dot(X_centered, components.T)
    return X_pca, components, mean

# ----------------------- Deep ANN Model -----------------------
class DeepANN:
    def __init__(self, input_size, hidden_sizes, output_size, dropout_rate=0.1):
        self.weights = []
        self.biases = []
        self.dropout_rate = dropout_rate
        layer_sizes = [input_size] + hidden_sizes + [output_size]
        for i in range(len(layer_sizes) - 1):
            self.weights.append(np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2. / layer_sizes[i]))
            self.biases.append(np.zeros(layer_sizes[i+1]))

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def softmax(self, x):
        e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return e_x / np.sum(e_x, axis=1, keepdims=True)

    def cross_entropy(self, y_pred, y_true):
        m = y_true.shape[0]
        p = self.softmax(y_pred)
        log_likelihood = -np.log(p[range(m), y_true] + 1e-9)
        return np.sum(log_likelihood) / m

    def apply_dropout(self, layer):
        mask = (np.random.rand(*layer.shape) > self.dropout_rate).astype(float)
        return layer * mask / (1.0 - self.dropout_rate)

    def fit(self, X, y, epochs=700, learning_rate=0.0001):
        y_onehot = np.zeros((len(y), self.biases[-1].shape[0]))
        y_onehot[np.arange(len(y)), y] = 1

        for epoch in range(epochs):
            activations = [X]
            for i in range(len(self.weights) - 1):
                z = np.dot(activations[-1], self.weights[i]) + self.biases[i]
                a = self.relu(z)
                if self.dropout_rate > 0:
                    a = self.apply_dropout(a)
                activations.append(a)
            logits = np.dot(activations[-1], self.weights[-1]) + self.biases[-1]
            loss = self.cross_entropy(logits, y)

            grad_logits = self.softmax(logits) - y_onehot
            grads_w = [np.dot(activations[-1].T, grad_logits)]
            grads_b = [np.sum(grad_logits, axis=0)]

            grad = grad_logits
            for i in range(len(self.weights) - 2, -1, -1):
                grad = np.dot(grad, self.weights[i+1].T) * self.relu_derivative(activations[i+1])
                grads_w.insert(0, np.dot(activations[i].T, grad))
                grads_b.insert(0, np.sum(grad, axis=0))

            for i in range(len(self.weights)):
                self.weights[i] -= learning_rate * grads_w[i]
                self.biases[i] -= learning_rate * grads_b[i]

            if epoch % 50 == 0:
                acc = np.mean(np.argmax(self.softmax(logits), axis=1) == y)
                print(f"Epoch {epoch}, Loss: {loss:.4f}, Accuracy: {acc*100:.2f}%")

    def predict(self, X):
        a = X
        for i in range(len(self.weights) - 1):
            a = self.relu(np.dot(a, self.weights[i]) + self.biases[i])
        logits = np.dot(a, self.weights[-1]) + self.biases[-1]
        probs = self.softmax(logits)
        return np.argmax(probs, axis=1), np.max(probs, axis=1)

# ----------------------- Main -----------------------
if __name__ == "__main__":
    dataset_path = r"C:/sarvesh/dataset/faces"
    imposter_path = r"C:/sarvesh/dataset/imposters"
    image_size = (100, 100)

    X, y, label_map = read_images_from_folder(dataset_path, image_size=image_size, augment=True)
    X_imp = read_imposters(imposter_path, image_size=image_size)
    if len(X) == 0:
        raise ValueError("No images found!")

    accuracy_vs_k = []
    k_values = list(range(50, 301, 50))

    for k in k_values:
        print(f"\n--- Training with k = {k} ---")
        X_pca, components, mean = apply_pca(X, k)
        scaler = StandardScaler()
        X_pca = scaler.fit_transform(X_pca)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        acc_scores = []
        for fold, (train_idx, test_idx) in enumerate(skf.split(X_pca, y)):
            X_train, X_test = X_pca[train_idx], X_pca[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            model = DeepANN(input_size=k, hidden_sizes=[512, 256, 128], output_size=len(np.unique(y)), dropout_rate=0.15)
            model.fit(X_train, y_train, epochs=500, learning_rate=0.0001)

            y_pred, _ = model.predict(X_test)
            acc = np.mean(y_pred == y_test)
            print(f"Fold {fold+1} Test Accuracy: {acc*100:.2f}%")
            acc_scores.append(acc)

            print("\n--- Predictions on Test Set (fold view) ---")
            for true_label, pred_label in zip(y_test, y_pred):
                print(f"True: {label_map[true_label]}, Predicted: {label_map[pred_label]}")

        avg_acc = np.mean(acc_scores)
        accuracy_vs_k.append(avg_acc)
        print(f"\nAverage Test Accuracy for k={k}: {avg_acc*100:.2f}%")

    # Plot accuracy vs k
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, [a*100 for a in accuracy_vs_k], marker='o')
    plt.xlabel('Number of Principal Components (k)')
    plt.ylabel('Average Test Accuracy (%)')
    plt.title('Accuracy vs Number of Principal Components')
    plt.grid(True)
    plt.show()

    # Improved Imposter Detection Block
    X_imp_centered = X_imp - mean
    X_imp_pca = np.dot(X_imp_centered, components.T)
    X_imp_pca = scaler.transform(X_imp_pca)
    imp_pred, imp_conf = model.predict(X_imp_pca)

    threshold = 0.85
    rejected = np.sum(imp_conf < threshold)
    accepted = len(X_imp) - rejected

    print(f"\nTotal Imposter Images: {len(X_imp)}")
    print(f"Correctly Rejected as Imposters: {rejected}")
    print(f"Incorrectly Recognized: {accepted}")
