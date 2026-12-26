import gzip
import json
import struct
import numpy as np
from datetime import datetime, timezone
from pathlib import Path
from typing import Union
from numpy.typing import NDArray

DATA_DIR = Path(__file__).resolve().parent / "data" / "mnist"
RUNS_DIR = Path(__file__).resolve().parent / "runs"

def load_images(path: Path) -> NDArray[np.uint8]:
    with gzip.open(path, "rb") as f:
        _, n, rows, cols = struct.unpack(">IIII", f.read(16))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows, cols)

def load_labels(path: Path) -> NDArray[np.uint8]:
    with gzip.open(path, "rb") as f:
        struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)

def encode_labels(labels: NDArray[np.uint8], dimension: int=10) -> NDArray[np.float64]:
    encoded_labels = labels[..., None] == np.arange(dimension)[None]
    return encoded_labels.astype(np.float64)

# returns the input if it's positive, 0 otherwise
def relu(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return (x > 0) * x

# returns 1.0 where output is positive, 0.0 otherwise
def relu_deriv(output: NDArray[np.float64]) -> NDArray[np.float64]:
    return (output > 0).astype(np.float64)

# converts raw scores (logits) into probabilities that sum to 1.0 per row
def softmax(x: NDArray[np.float64]) -> NDArray[np.float64]:
    # Subtract the row max first for numerical stability (prevents overflow in np.exp)
    shifted = x - np.max(x, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)

# measures how well predicted probabilities match the one-hot target labels
def cross_entropy_loss(
    targets: NDArray[np.float64], probs: NDArray[np.float64]
) -> float:
    # Clip to avoid log(0)
    clipped = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(targets * np.log(clipped)))

def save_run(
    config: dict[str, Union[int, float]],
    metrics: list[dict[str, Union[int, float]]],
    runs_dir: Path = RUNS_DIR,
) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    run_path = runs_dir / f"{timestamp}.json"
    run_data = {"config": config, "metrics": metrics}
    with run_path.open("w", encoding="utf-8") as f:
        json.dump(run_data, f, indent=2)
    return run_path

def main() -> None:
    x_train = load_images(DATA_DIR / "train-images-idx3-ubyte.gz")
    y_train = load_labels(DATA_DIR / "train-labels-idx1-ubyte.gz")
    x_test = load_images(DATA_DIR / "t10k-images-idx3-ubyte.gz")
    y_test = load_labels(DATA_DIR / "t10k-labels-idx1-ubyte.gz")

    # The image data is a number between 0-255. This represents the grayscale value (0 - black, 255 white).
    # We convert these into floats which are better for training.
    # These variables are now massive arrays with values like 0.03, 0.54 ...
    training_images = (x_train / 255).reshape(len(x_train), 784)
    test_images = (x_test / 255).reshape(len(x_test), 784)

    # Next we convert the labels into a vector using one-hot encoding.
    # One hot encoding creates a single row of float64 entries for each label (0-9 so 10 labels)
    # 1.0 represents the position of the label. so two would be like this:
    # [0.0, 0.0, 1.0, 0.0 ...]
    # We do this for all the training and testing labels and end up with a matrix of 0.0 & 1.0's
    training_labels = encode_labels(y_train)
    test_labels = encode_labels(y_test)

    # Hyperparameters - Chosen numbers by me, these control aspects of the neural network.
    
    # Rate at which the weights are changed. 
    learning_rate = 0.05
    # Total number of full passes over the dataset
    epochs = 100
    # Number of training images processed together before updating weights
    batch_size = 64
    # Size of the hidden layers
    hidden_size_1 = 128
    hidden_size_2 = 128

    # Input layer size, 28*28 pixel images so 784 features (1 neuron for each grayscale value)
    pixels_per_image = 784
    # Output layer size, number of labels (0-9) so 10 neurons
    num_labels = 10

    # So weights should start out random, each run then nudges the weights in one direction or another.
    # Eventually the weights become more accurate. We start with a specific seed number though.
    # This is so if we run this multiple times we don't accidentally attribute improvements/regressions
    # to random starting weights.
    seed = 42
    rng = np.random.default_rng(seed)

    # Weight initialisation
    # Here we initialise the weights for the layers. The 'magic' numbers
    # are to help scale the weights down and center them around 0. This is to help with the training run.
    # Scaling the weights down means nudges from back propagation have a better effect. Centering the weights around
    # 0 (e.g. -0.1 and 0.1) and having negative numbers means the network can get both positive and negative feedback.
    # Positive only weights would bias the network initially. The network could never say 'we need less of that'
    weights_1 = 0.2 * rng.random((pixels_per_image, hidden_size_1)) - 0.1
    weights_2 = 0.2 * rng.random((hidden_size_1, hidden_size_2)) - 0.1
    weights_3 = 0.2 * rng.random((hidden_size_2, num_labels)) - 0.1

    # Here we add biases. These usually start out as 0's
    # Bias lets each neuron shift its activation threshold up or down, instead of being stuck at 0.
    # Weights control what a neuron looks for. Biases control how much evidence is required to fire it.
    bias_1 = np.zeros(hidden_size_1)
    bias_2 = np.zeros(hidden_size_2)
    bias_3 = np.zeros(num_labels)

    metrics: list[dict[str, Union[int, float]]] = []

    # Training run - first we loop over the epochs
    for epoch in range(epochs):
        # We start the loss at 0. The loss is the ultimate goal here. The entire goal
        # of neural networks is to reduce the loss value on unseen data as much as possible.
        # Reducing the training loss too much can lead to overfitting.
        training_loss = 0.0
        # We've made no accurate predictions so 0, obviously
        training_accurate_predictions = 0

        # Now let's loop over each of the training images
        # Let's randomise the order each epoch so there's no chance of subtle order biases from creeping in.
        indices = rng.permutation(len(training_images))
        for start in range(0, len(training_images), batch_size):
            batch_indices = indices[start : start + batch_size]
            input_layer = training_images[batch_indices]
            batch_labels = training_labels[batch_indices]
            current_batch_size = len(batch_indices)

            # First hidden layer (batch_size, 50).
            # Matrix multiplication multiplies each pixel input against its matching weight and sums them up.
            # ReLU decides whether to 'activate' each neuron: positive values pass through, negative go to 0 (stays quiet).
            hidden_layer_1 = relu(input_layer @ weights_1 + bias_1)

            # Dropout is a trick to stop the model from overfitting.
            # Overfitting is when a model does really well on the training data, but
            # falls over when it sees real world examples not in the training set.
            # Here we generate 0s & 1s to temporarily turn ~50% of neurons off.
            dropout_mask_1 = rng.integers(low=0, high=2, size=hidden_layer_1.shape)

            # By temporarily turning some neurons off it forces the other neurons to improve,
            # spreading the workload across all the neurons evenly to help generalise the model.
            # We multiply by 2 to keep the scale, since we turned 50% off.
            hidden_layer_1 *= dropout_mask_1 * 2

            # Second hidden layer (batch_size, 50), using the first hidden layer's outputs as inputs.
            # Same ReLU activation and 50% dropout pattern as above.
            hidden_layer_2 = relu(hidden_layer_1 @ weights_2 + bias_2)
            dropout_mask_2 = rng.integers(low=0, high=2, size=hidden_layer_2.shape)
            hidden_layer_2 *= dropout_mask_2 * 2

            # Now we matrix multiply the second hidden layer with the final set of weights.
            # Softmax turns the 10 raw scores into probabilities that sum to 1.0.
            output_layer = softmax(hidden_layer_2 @ weights_3 + bias_3)

            # Cross-entropy loss penalises confident wrong predictions heavily using -log(prob of true label).
            # Then we keep a running loss value.
            training_loss += cross_entropy_loss(batch_labels, output_layer)

            # This is for the humans reading this.
            # We can see how many predictions it got right
            training_accurate_predictions += int(
                np.sum(
                    np.argmax(output_layer, axis=1) == np.argmax(batch_labels, axis=1)
                )
            )

            # Below is the start of backpropagation.
            # Deltas represent how much blame belongs to each neuron and by how much they need to change.
            # We start at the output layer (target - prediction) and pass the blame backward through each layer.
            # For the hidden layers, relu_deriv stops blame flowing through neurons that were inactive (0),
            # and the dropout mask stops blame flowing through neurons that were turned off this step.
            output_layer_delta = batch_labels - output_layer
            hidden_layer_2_delta = (output_layer_delta @ weights_3.T) * relu_deriv(hidden_layer_2)
            hidden_layer_2_delta *= dropout_mask_2 * 2
            hidden_layer_1_delta = (hidden_layer_2_delta @ weights_2.T) * relu_deriv(hidden_layer_1)
            hidden_layer_1_delta *= dropout_mask_1 * 2

            # Multiply inputs (transposed) by the next layer's deltas to get the total weight nudge
            # across the batch, then divide by current_batch_size to average it.
            # learning_rate controls how big the nudge is so we don't overshoot.
            # We use += because output_layer_delta is (target - prediction), which already points downhill.
            # The loop then starts again with the updated weights.
            weights_1 += learning_rate * (input_layer.T @ hidden_layer_1_delta) / current_batch_size
            weights_2 += learning_rate * (hidden_layer_1.T @ hidden_layer_2_delta) / current_batch_size
            weights_3 += learning_rate * (hidden_layer_2.T @ output_layer_delta) / current_batch_size

            bias_1 += learning_rate * np.sum(hidden_layer_1_delta, axis=0) / current_batch_size
            bias_2 += learning_rate * np.sum(hidden_layer_2_delta, axis=0) / current_batch_size
            bias_3 += learning_rate * np.sum(output_layer_delta, axis=0) / current_batch_size

        # Run the same forward pass on the test images.
        # There's no dropout here because we actually want to see each neuron's
        # contributions. This is the actual performance of the trained weights
        test_predictions = softmax(
            relu(relu(test_images @ weights_1 + bias_1) @ weights_2 + bias_2)
            @ weights_3
            + bias_3
        )

        # This is test loss for this epoch, we use the same loss function as we did in training.
        test_loss = cross_entropy_loss(test_labels, test_predictions)
        test_accurate_predictions = np.sum(
            np.argmax(test_predictions, axis=1) == np.argmax(test_labels, axis=1)
        )

        train_error = float(training_loss / len(training_images))
        train_accuracy = float(training_accurate_predictions / len(training_images))
        test_error = float(test_loss / len(test_images))
        test_accuracy = float(test_accurate_predictions / len(test_images))

        metrics.append(
            {
                "epoch": epoch,
                "train_error": round(train_error, 4),
                "train_accuracy": round(train_accuracy, 4),
                "test_error": round(test_error, 4),
                "test_accuracy": round(test_accuracy, 4),
            }
        )

        print(
            (
                f"Epoch: {epoch}\n"
                f"  Training set error: {train_error:.3f}\n"
                f"  Training set accuracy: {train_accuracy}\n"
                f"  Test set error: {test_error:.3f}\n"
                f"  Test set accuracy: {test_accuracy}"
            )
        )

    config: dict[str, Union[int, float]] = {
        "seed": seed,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "batch_size": batch_size,
        "hidden_size_1": hidden_size_1,
        "hidden_size_2": hidden_size_2,
        "pixels_per_image": pixels_per_image,
        "num_labels": num_labels,
    }
    run_path = save_run(config, metrics)
    print(f"\nSaved run log to {run_path}")

    model_path = Path(__file__).resolve().parent / "model.json"
    model_data = {
        "weights_1": weights_1.tolist(),
        "bias_1": bias_1.tolist(),
        "weights_2": weights_2.tolist(),
        "bias_2": bias_2.tolist(),
        "weights_3": weights_3.tolist(),
        "bias_3": bias_3.tolist(),
    }
    with model_path.open("w", encoding="utf-8") as f:
        json.dump(model_data, f)
    print(f"Saved model weights to {model_path}")
