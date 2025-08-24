import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
X = X / 255.0
y = y.astype(int)

encoder = OneHotEncoder(sparse_output=False)
y_encoded = encoder.fit_transform(y.reshape(-1, 1))

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2)


class NeuralNetwork:
    def __init__(self, input_size, h_layer_1, h_layer_2, output_size, alpha=0.01):
        self.alpha = alpha
        self.w1 = np.random.randn(input_size, h_layer_1) * np.sqrt(2. / input_size)
        self.b1 = np.zeros((1, h_layer_1))
        self.w2 = np.random.randn(h_layer_1, h_layer_2) * np.sqrt(2. / h_layer_1)
        self.b2 = np.zeros((1, h_layer_2))
        self.w3 = np.random.randn(h_layer_2, output_size) * np.sqrt(2. / h_layer_2)
        self.b3 = np.zeros((1, output_size))

    def relu(self, x):
        return np.maximum(0, x)

    def relu_deriv(self, x):
        return (x > 0).astype(float)

    def softmax(self, x):
        exp = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)

    def forward_prop(self, x):
        self.z1 = x @ self.w1 + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = self.a1 @ self.w2 + self.b2
        self.a2 = self.relu(self.z2)
        self.z3 = self.a2 @ self.w3 + self.b3
        self.a3 = self.softmax(self.z3)
        return self.a3

    def back_prop(self, x, y_label):
        m = x.shape[0]
        d_a3 = (self.a3 - y_label) / m

        dw3 = self.a2.T @ d_a3
        db3 = np.sum(d_a3, axis=0, keepdims=True)

        d_hid_2 = d_a3 @ self.w3.T * self.relu_deriv(self.z2)
        dw2 = self.a1.T @ d_hid_2
        db2 = np.sum(d_hid_2, axis=0, keepdims=True)

        d_hid_1 = d_hid_2 @ self.w2.T * self.relu_deriv(self.z1)
        dw1 = x.T @ d_hid_1
        db1 = np.sum(d_hid_1, axis=0, keepdims=True)

        self.w3 -= self.alpha * dw3
        self.b3 -= self.alpha * db3
        self.w2 -= self.alpha * dw2
        self.b2 -= self.alpha * db2
        self.w1 -= self.alpha * dw1
        self.b1 -= self.alpha * db1

    def predict(self, x):
        probs = self.forward_prop(x)
        return np.argmax(probs, axis=1)

    def train(self, X, y, epochs=10, batch_size=64):
        self.losses = []
        self.accuracies = []

        num_samples = X.shape[0]
        for epoch in range(epochs):
            indices = np.arange(num_samples)
            np.random.shuffle(indices)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            total_loss = 0

            print(f"\nEpoch {epoch + 1}/{epochs}")
            for i in range(0, num_samples, batch_size):
                X_batch = X_shuffled[i:i + batch_size]
                y_batch = y_shuffled[i:i + batch_size]

                outputs = self.forward_prop(X_batch)
                self.back_prop(X_batch, y_batch)

                loss = -np.sum(y_batch * np.log(outputs + 1e-8)) / y_batch.shape[0]
                total_loss += loss

                progress = (i + batch_size) / num_samples
                bar = "#" * int(progress * 30)
                print(f"\r[{'{:<30}'.format(bar)}] {int(progress * 100)}%  Loss: {loss:.4f}", end="")

            preds = self.predict(X)
            acc = accuracy_score(np.argmax(y, axis=1), preds)
            self.accuracies.append(acc)
            self.losses.append(total_loss)
            print(f" Epoch {epoch + 1}, Accuracy: {acc:.4f}")


nn = NeuralNetwork(input_size=784, h_layer_1=128, h_layer_2=64, output_size=10, alpha=0.01)
nn.train(X_train, y_train, epochs=10, batch_size=64)

test_preds = nn.predict(X_test)
test_labels = np.argmax(y_test, axis=1)
print("Test accuraacy:", accuracy_score(test_labels, test_preds))


def show_sample_predictions(X_test, y_test, preds, num_samples=10):
    indices = np.random.choice(len(X_test), num_samples, replace=False)
    plt.figure(figsize=(15, 4))

    for i, idx in enumerate(indices):
        image = X_test[idx].reshape(28, 28)
        true_label = np.argmax(y_test[idx])
        pred_label = preds[idx]
        plt.subplot(1, num_samples, i + 1)
        plt.imshow(image, cmap='gray')
        plt.title(f"Pred: {pred_label}\nTrue: {true_label}")
        plt.axis('off')

    plt.tight_layout()
    plt.show()

show_sample_predictions(X_test, y_test, test_preds)


def plot_metrics(losses, accuracies):
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(losses, label='Loss')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(accuracies, label='Accuracy', color='orange')
    plt.title('Training Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True)

    plt.tight_layout()
    plt.show()


plot_metrics(nn.losses, nn.accuracies)


def show_misclassified(X_test, y_test, preds, num_to_show=10):
    true_labels = np.argmax(y_test, axis=1)
    misclassified_idxs = np.where(preds != true_labels)[0]

    if len(misclassified_idxs) == 0:
        print("No misclassifications!")
        return

    selected = np.random.choice(misclassified_idxs, min(num_to_show, len(misclassified_idxs)), replace=False)

    plt.figure(figsize=(15, 4))
    for i, idx in enumerate(selected):
        img = X_test[idx].reshape(28, 28)
        true_label = true_labels[idx]
        pred_label = preds[idx]

        plt.subplot(1, num_to_show, i + 1)
        plt.imshow(img, cmap='gray')
        plt.title(f"Pred: {pred_label}\nTrue: {true_label}")
        plt.axis('off')

    plt.tight_layout()
    plt.show()


show_misclassified(X_test, y_test, test_preds)
