import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# ---- Set the directory to match your absolute dataset path ----
datadir =r"C:\\Users\\LENOVO\\Documents\\petitems\\test"
categories = ['Cats', 'Dogs']
img_size = 50  # Resized image dimensions

data = []
labels = []

# ---- Load and preprocess images ----
for category in categories:
    path = os.path.join(datadir, category)
    label = categories.index(category)
    for img in os.listdir(path)[:1000]:  # Limit: 1000 per class (adjust as needed)
        try:
            imgpath = os.path.join(path, img)
            pet_img = cv2.imread(imgpath, 0)  # Load as grayscale
            pet_img = cv2.resize(pet_img, (img_size, img_size))
            image = np.array(pet_img).flatten()
            data.append(image)
            labels.append(label)
        except Exception as e:
            pass  # Skip unreadable files

data = np.array(data)
labels = np.array(labels)

print(f"Loaded {data.shape[0]} images.")

# ---- Train/Test Split ----
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

# ---- Train SVM ----
svm = SVC(kernel='linear', probability=True)
svm.fit(X_train, y_train)
y_pred = svm.predict(X_test)

# ---- Print metrics ----
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=categories))

# ---- Plot confusion matrix ----
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0, 1], categories)
plt.yticks([0, 1], categories)
plt.colorbar()
plt.show()

# ---- Show some predictions ----
fig, axes = plt.subplots(2, 5, figsize=(12, 6))
for i, ax in enumerate(axes.flat):
    idx = np.random.randint(len(X_test))
    img = X_test[idx].reshape(img_size, img_size)
    ax.imshow(img, cmap='gray')
    pred = categories[y_pred[idx]]
    truth = categories[y_test[idx]]
    ax.set_title(f"P: {pred}\nT: {truth}")
    ax.axis("off")
plt.tight_layout()
plt.show()
