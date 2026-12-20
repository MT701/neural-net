import gzip
import struct
import numpy as np
from pathlib import Path
from numpy.typing import NDArray

DATA_DIR = Path(__file__).resolve().parent / "data" / "mnist"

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

def main() -> None:
    x_train = load_images(DATA_DIR / "train-images-idx3-ubyte.gz")
    y_train = load_labels(DATA_DIR / "train-labels-idx1-ubyte.gz")
    x_test = load_images(DATA_DIR / "t10k-images-idx3-ubyte.gz")
    y_test = load_labels(DATA_DIR / "t10k-labels-idx1-ubyte.gz")

    # the image data is a number between 0-255. This represents the grayscale value (0 - black, 255 white)
    # we convert these into floats which are better for training
    # these variables are now massive arrays with values like 0.03, 0.54 ...
    training_images = x_train / 255
    test_images = x_test / 255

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
    epochs = 20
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
