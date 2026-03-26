import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import fashion_mnist
from sklearn.model_selection import train_test_split
import cv2

# 1. Load Dataset
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

# Normalize
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# 2. Train-Validation Split

X_train_full, X_val, y_train_full, y_val = train_test_split(
    X_train, y_train, test_size=0.1, stratify=y_train, random_state=42
)


# 3. OpenCV Preprocessing

def preprocess_with_opencv(images):
    processed = []
    for img in images:
        img = cv2.resize(img, (28, 28))  # resize
        img = cv2.GaussianBlur(img, (3, 3), 0)  # apply blur
        processed.append(img)
    return np.array(processed)

X_train_full = preprocess_with_opencv(X_train_full)
X_val = preprocess_with_opencv(X_val)
X_test = preprocess_with_opencv(X_test)


# 4. ANN Model

X_train_ann = X_train_full.reshape(-1, 784)
X_val_ann = X_val.reshape(-1, 784)
X_test_ann = X_test.reshape(-1, 784)

ann = models.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

ann.compile(optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy'])

print("\nTraining ANN...")
ann.fit(X_train_ann, y_train_full,
        validation_data=(X_val_ann, y_val),
        epochs=10, batch_size=128, verbose=1)

ann_acc = ann.evaluate(X_test_ann, y_test, verbose=0)[1]
print(f"ANN Test Accuracy: {ann_acc:.4f}")


# 5. CNN Model

X_train_cnn = X_train_full.reshape(-1, 28, 28, 1)
X_val_cnn = X_val.reshape(-1, 28, 28, 1)
X_test_cnn = X_test.reshape(-1, 28, 28, 1)

cnn = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

cnn.compile(optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy'])

print("\nTraining CNN...")
cnn.fit(X_train_cnn, y_train_full,
        validation_data=(X_val_cnn, y_val),
        epochs=10, batch_size=128, verbose=1)

cnn_acc = cnn.evaluate(X_test_cnn, y_test, verbose=0)[1]
print(f"CNN Test Accuracy: {cnn_acc:.4f}")


# 6. Tuned CNN (Lower LR)

optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)

cnn_tuned = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

cnn_tuned.compile(optimizer=optimizer,
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

print("\nTraining Tuned CNN...")
cnn_tuned.fit(X_train_cnn, y_train_full,
              validation_data=(X_val_cnn, y_val),
              epochs=10, batch_size=128, verbose=1)

tuned_acc = cnn_tuned.evaluate(X_test_cnn, y_test, verbose=0)[1]
print(f"Tuned CNN Test Accuracy: {tuned_acc:.4f}")


# 7. Comparison Plot

print("\nFinal Results:")
print(f"ANN Accuracy: {ann_acc:.4f}")
print(f"CNN Accuracy: {cnn_acc:.4f}")
print(f"Tuned CNN Accuracy: {tuned_acc:.4f}")


# 8. Sample Predictions

y_pred = np.argmax(cnn.predict(X_test_cnn), axis=1)

plt.figure(figsize=(8, 8))
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(X_test[i], cmap='gray')
    plt.title(f"True:{y_test[i]} Pred:{y_pred[i]}")
    plt.axis('off')

plt.tight_layout()


# plt.show()
with open("results.txt", "w") as f:
    f.write(f"ANN Accuracy: {ann_acc:.4f}\n")
    f.write(f"CNN Accuracy: {cnn_acc:.4f}\n")
    f.write(f"Tuned CNN Accuracy: {tuned_acc:.4f}\n")
    
plt.savefig("predictions.png")
plt.show()