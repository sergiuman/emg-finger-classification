"""
Neural Network Classifier Module
Based on Section 2.5 of Man et al.:
"The neural network was designed as a two stage classifier:
 1. Feed forward neural network (FFNN): 12 RMS inputs -> Hidden layer of 20 neurons (tanh activation) -> Output layer of 4 neurons (linear function).
 2. Perceptron with a Heaviside step function in the last layer transforming the output into a binary representation:
    - [0, 0, 0, 0]: Rest
    - [1, 0, 0, 0]: Index flexion
    - [0, 1, 0, 0]: Middle flexion
    - [0, 0, 1, 0]: Ring flexion
    - [0, 0, 0, 1]: Little flexion"
"""

import numpy as np
import json
from typing import Dict, Tuple, List, Optional, Union

CLASSES = ["Rest", "Index", "Middle", "Ring", "Little"]
CLASS_TO_BINARY = {
    "Rest":   [0, 0, 0, 0],
    "Index":  [1, 0, 0, 0],
    "Middle": [0, 1, 0, 0],
    "Ring":   [0, 0, 1, 0],
    "Little": [0, 0, 0, 1],
}

BINARY_TO_CLASS = {
    (0, 0, 0, 0): "Rest",
    (1, 0, 0, 0): "Index",
    (0, 1, 0, 0): "Middle",
    (0, 0, 1, 0): "Ring",
    (0, 0, 0, 1): "Little",
}

class TwoStageEMGClassifier:
    """
    Paper-exact 2-stage Neural Network Classifier.
    Stage 1: FFNN (12 inputs -> 20 tanh hidden units -> 4 linear outputs)
    Stage 2: Heaviside Perceptron thresholding
    """
    def __init__(self, input_dim: int = 12, hidden_dim: int = 20, output_dim: int = 4, threshold: float = 0.4):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.threshold = threshold
        self.is_trained = False
        
        # Initialize weights and biases (Xavier / He initialization)
        np.random.seed(42)
        self.W1 = np.random.randn(hidden_dim, input_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros((hidden_dim, 1))
        self.W2 = np.random.randn(output_dim, hidden_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros((output_dim, 1))

    def _tanh(self, z: np.ndarray) -> np.ndarray:
        return np.tanh(z)

    def _tanh_deriv(self, a: np.ndarray) -> np.ndarray:
        return 1.0 - a**2

    def forward_stage1(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Stage 1 FFNN Forward pass.
        X: (batch_size, 12) or (12,)
        Returns: linear output Y (batch_size, 4), hidden activation A1 (batch_size, 20)
        """
        X = np.asarray(X, dtype=np.float64)
        single = (X.ndim == 1)
        if single:
            X = X.reshape(1, -1)
        
        # X_t: (12, batch_size)
        X_t = X.T
        Z1 = np.dot(self.W1, X_t) + self.b1   # (20, N)
        A1 = self._tanh(Z1)                   # (20, N)
        Z2 = np.dot(self.W2, A1) + self.b2    # (4, N) linear output
        
        Y = Z2.T  # (N, 4)
        if single:
            return Y[0], A1.T[0]
        return Y, A1.T

    def stage2_perceptron(self, Y_linear: np.ndarray) -> Tuple[np.ndarray, str]:
        """
        Stage 2 Heaviside Perceptron.
        Transforms 4-element continuous linear output into binary representation [b0, b1, b2, b3] and class name.
        """
        Y_linear = np.asarray(Y_linear, dtype=np.float64)
        if Y_linear.ndim == 2:
            Y_vec = Y_linear[0]
        else:
            Y_vec = Y_linear

        # Find maximum activation among the 4 outputs
        max_idx = np.argmax(Y_vec)
        max_val = Y_vec[max_idx]

        binary = np.zeros(4, dtype=int)
        # Apply Heaviside threshold logic:
        # If max activation > threshold, activate the corresponding finger channel
        if max_val > self.threshold:
            binary[max_idx] = 1

        binary_tuple = tuple(binary)
        class_name = BINARY_TO_CLASS.get(binary_tuple, "Rest")
        return binary, class_name

    def predict(self, X_rms: np.ndarray) -> Dict[str, Union[List[int], str, List[float]]]:
        """Runs Stage 1 + Stage 2 classification for a given 12-channel RMS input."""
        Y_linear, _ = self.forward_stage1(X_rms)
        if Y_linear.ndim == 2:
            Y_linear = Y_linear[0]
            
        binary, class_name = self.stage2_perceptron(Y_linear)
        return {
            "class_name": class_name,
            "binary_output": binary.tolist(),
            "linear_output": Y_linear.tolist(),
        }

    def train(
        self,
        X_train: np.ndarray,
        y_train_classes: List[str],
        epochs: int = 300,
        learning_rate: float = 0.01,
        verbose: bool = False
    ) -> Dict[str, List[float]]:
        """
        Trains the FFNN on RMS feature vectors and string class targets using gradient descent with MSE loss.
        """
        X = np.asarray(X_train, dtype=np.float64)  # (N, 12)
        N = X.shape[0]
        
        # Convert target classes to (N, 4) target vectors
        Y_target = np.zeros((N, 4), dtype=np.float64)
        for i, cls in enumerate(y_train_classes):
            vec = CLASS_TO_BINARY.get(cls, [0, 0, 0, 0])
            Y_target[i] = vec

        X_t = X.T          # (12, N)
        Y_t = Y_target.T   # (4, N)
        
        loss_history = []

        for epoch in range(epochs):
            # Forward pass
            Z1 = np.dot(self.W1, X_t) + self.b1     # (20, N)
            A1 = self._tanh(Z1)                     # (20, N)
            Z2 = np.dot(self.W2, A1) + self.b2      # (4, N)
            
            # Loss computation (Mean Squared Error)
            error = Z2 - Y_t                        # (4, N)
            loss = np.mean(error**2)
            loss_history.append(float(loss))
            
            # Backpropagation
            dZ2 = 2.0 * error / N                   # (4, N)
            dW2 = np.dot(dZ2, A1.T)                 # (4, 20)
            db2 = np.sum(dZ2, axis=1, keepdims=True)# (4, 1)

            dA1 = np.dot(self.W2.T, dZ2)            # (20, N)
            dZ1 = dA1 * self._tanh_deriv(A1)        # (20, N)
            dW1 = np.dot(dZ1, X_t.T)                # (20, 12)
            db1 = np.sum(dZ1, axis=1, keepdims=True)# (20, 1)

            # Gradient update
            self.W2 -= learning_rate * dW2
            self.b2 -= learning_rate * db2
            self.W1 -= learning_rate * dW1
            self.b1 -= learning_rate * db1

            if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch}/{epochs} - Loss: {loss:.6f}")

        self.is_trained = True
        return {"loss_history": loss_history}

    def evaluate(self, X_test: np.ndarray, y_test_classes: List[str]) -> Dict[str, float]:
        """Calculates classification accuracy on a test dataset."""
        correct = 0
        total = len(y_test_classes)
        for i in range(total):
            res = self.predict(X_test[i])
            if res["class_name"] == y_test_classes[i]:
                correct += 1
        accuracy = (correct / total) if total > 0 else 0.0
        return {"accuracy": accuracy, "correct": correct, "total": total}

    def save_weights(self, filepath: str):
        data = {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
            "threshold": self.threshold,
            "is_trained": self.is_trained
        }
        with open(filepath, "w") as f:
            json.dump(data, f)

    def load_weights(self, filepath: str):
        with open(filepath, "r") as f:
            data = json.load(f)
        self.W1 = np.array(data["W1"])
        self.b1 = np.array(data["b1"])
        self.W2 = np.array(data["W2"])
        self.b2 = np.array(data["b2"])
        self.threshold = data.get("threshold", 0.4)
        self.is_trained = data.get("is_trained", True)
