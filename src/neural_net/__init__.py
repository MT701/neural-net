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

    # the image data is a number between 0-255. This represents the grayscale value (0 - black, 255 white)
    # we convert these into floats which are better for training
    # these variables are now massive arrays with values like 0.03, 0.54 ...
    training_images = (x_train / 255).reshape(len(x_train), 784)
    test_images = (x_test / 255).reshape(len(x_test), 784)

    # next we convert the labels into a vector using one-hot encoding.
    # wtf is that you ask? It looks like it just creates a single row (of 10 float64 entries) for each label
    # If the label is One it looks like [0., 1. , 0., 0., ...]
    # you then end up with a massive matrix of floats
    training_labels = encode_labels(y_train)
    test_labels = encode_labels(y_test)

    # Hyperparameters
    
    # rate at which the weights are changed. 
    learning_rate = 0.005
    # total number of forward and backward propagations(runs) (forward & backward for entire dataset = 1 epoch)
    epochs = 100
    # size of the hidden layer (100 neurons)
    hidden_size = 100
    # input layer size, 28*28 pixel images so 784 features (1 neuron for each grayscale value)
    pixels_per_image = 784
    # output layer size, number of labels (0-9) so 10 neurons
    num_labels = 10

    # create a seed so we can reliably generate the starting weights. This is required so 
    # multiple runs can attribute improvements or regressions to changes made in config
    # not the random start weights
    seed = 42
    rng = np.random.default_rng(seed)

    # weight initialisation
    # I wondered what the magic numbers were. They're for centering the weights around 0 and scaling them down.
    # why? starting with massive positive scores means two things. positive only means neurons can't say 'no, less'
    # it would already start biased. larger numbers means tweaks during the back propagation would have less of an effect.
    weights_1 = 0.2 * rng.random((pixels_per_image, hidden_size)) - 0.1
    weights_2 = 0.2 * rng.random((hidden_size, num_labels)) - 0.1

    metrics: list[dict[str, Union[int, float]]] = []

    # Okay this is the training run
    # so first we loop over the epochs (20 runs forward and backward over the entire dataset)
    for epoch in range(epochs):
        # we start the loss at 0. The loss is the ultimate goal here. The entire goal
        # of neural networks is the reduce the loss value as much as possible.
        training_loss = 0.0
        # we've made no accurate predictions so 0, obviously
        training_accurate_predictions = 0

        # now let's loop over each of the training images
        for i in range(len(training_images)):
            # input layer, all 784 pixel values
            input_layer = training_images[i]
            # hidden layer is the value of each neuron in that layer (100 values in an array)
            # we use matrix multiplication here. that's a really fast way of multiplying
            # each input pixel against it's matching weight and then sums them up for each neuron in the hidden layer.
            hidden_layer = np.dot(input_layer, weights_1)
            # now we use the relu function to decide whether to 'activate' the neuron or not.
            # positive values pass through, negative go to 0 (stays quiet)
            hidden_layer = relu(hidden_layer)

            # dropout is a trick to stop the model from overfitting
            # overfitting is when a model does really well on the training data, but
            # falls over when it sees real world examples not in the training set.
        
            # here we generate a 100 0's & 1's
            dropout_mask = rng.integers(low=0, high=2, size=hidden_layer.shape)

            # by temporarily turning some neurons off it forces the other neurons to improve.
            # this spreads the workload across all the neurons evenly which helps to generalise the model.
            hidden_layer *= dropout_mask * 2

            # now we just matrix multiply the hidden layer with the 2nd set of weights.
            # no relu here because a negative score is a useful signal.
            # if the output is -5.0 for 4 we can say, 'definitely not this number' 
            output_layer = np.dot(hidden_layer, weights_2)

            # the function here is the loss function. remember the hot-encoded array from earlier.
            # so for each of those 10 values we subtract the corresponding prediction made by the network.
            # we then square this to punish large misses and so negatives and positives don't cancel each other out.
            # then we keep a running loss value.
            training_loss += np.sum((training_labels[i] - output_layer) ** 2)

            # this is for the humans reading this
            # we can see how many predictions it got right
            training_accurate_predictions += int(
                np.argmax(output_layer) == np.argmax(training_labels[i])
            )

            # below is the start of the back propagation
            # delta is just how much blame belongs to each neuron
            # and how do they need to change (increase or decrease)
            output_layer_delta = training_labels[i] - output_layer
            hidden_layer_delta = np.dot(weights_2, output_layer_delta) * relu_deriv(hidden_layer)
            hidden_layer_delta *= dropout_mask

            # np.outer multiplies every input neuron by every delta in the next layer (how much it needs to change)
            # the loop then starts again with the updated weights
            # learning rate is by how much it shifts (small nudge so it doesn't overshoot)
            weights_1 += learning_rate * np.outer(input_layer, hidden_layer_delta)
            weights_2 += learning_rate * np.outer(hidden_layer, output_layer_delta)

        # run the same forward pass on the test images
        # there's no dropout here because we actually want to see each neurons
        # contributions. This is the actual performance of the trained weights
        test_predictions = relu(test_images @ weights_1) @ weights_2

        # this is test loss for this epoch, we use the same loss function as we
        # did in training.
        test_loss = np.sum((test_labels - test_predictions) ** 2)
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
        "hidden_size": hidden_size,
        "pixels_per_image": pixels_per_image,
        "num_labels": num_labels,
    }
    run_path = save_run(config, metrics)
    print(f"\nSaved run log to {run_path}")
