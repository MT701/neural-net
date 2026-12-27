from pathlib import Path

import torch
import torch.nn as neural_network

from .data import DATA_DIR, load_images as load_raw_images, load_labels as load_raw_labels

def load_images(path: Path) -> torch.Tensor:
    return torch.from_numpy(load_raw_images(path)).float() / 255.0

def load_labels(path: Path) -> torch.Tensor:
    return torch.from_numpy(load_raw_labels(path)).long()

def build_model(
    pixels_per_image: int,
    hidden_size_1: int,
    hidden_size_2: int,
    num_labels: int,
) -> neural_network.Module:
    # This defines how the model should run. It is a sequential container.
    # This feeds the output from each step into the next.
    return neural_network.Sequential(
        # this turns each image into a 1D vector of grayscale values
        neural_network.Flatten(), 
        # linear transformation, like the matrix multiplication step in numpy version. Also adds the bias.
        neural_network.Linear(pixels_per_image, hidden_size_1), 
        # run the output of the previous step through the ReLU function. Negative - quiet, Positive - pass through
        neural_network.ReLU(), 
        # deactivate 50% of the neurons and scales the remaining by 2 during training so each neuron pulls its weight during the test
        neural_network.Dropout(p=0.5), 
        # repeat for the 2nd hidden layer
        neural_network.Linear(hidden_size_1, hidden_size_2), 
        neural_network.ReLU(),
        neural_network.Dropout(p=0.5), 
        # output layer, outputs the raw logits (-1.2, 3.2 ,...) not the probabilities calculated by the softmax function
        # that's calculated in the loss function for stability
        neural_network.Linear(hidden_size_2, num_labels),
    )

def main() -> None:
    # Defines where the training should run. CPU was faster for this size of NN
    device = "cpu"

    # Manual seeding so starting weights are consistent across runs.
    # Prevents differences caused by the randomness of the starting weights.
    seed = 42
    torch.manual_seed(seed)

    # Hyperparameters
    learning_rate = 0.05
    epochs = 100
    batch_size = 64
    input_layer = 784
    layer_1 = 128
    layer_2 = 128
    num_labels = 10

    train_images = load_images(DATA_DIR / "train-images-idx3-ubyte.gz").to(device)
    train_labels = load_labels(DATA_DIR / "train-labels-idx1-ubyte.gz").to(device)
    test_images = load_images(DATA_DIR / "t10k-images-idx3-ubyte.gz").to(device)
    test_labels = load_labels(DATA_DIR / "t10k-labels-idx1-ubyte.gz").to(device)

    # Builds the model, no data is passed through it just initialises all the weights and biases.
    model = build_model(input_layer, layer_1, layer_2, num_labels).to(device)

    # Loss function - applies softmax to convert the model's logits into probabilities,
    # then compares them against the true labels to score how wrong the predictions are.
    criterion = neural_network.CrossEntropyLoss()

    # place holder for the logic which will nudge the parameters in the opposite
    # direction based on the loss (this is the stuff responsible for the gradient descent)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        # switches model to training mode
        model.train() 
        training_loss = 0.0
        training_correct = 0

        # Randomise the order of the training images to prevent any order bias
        indices = torch.randperm(len(train_images), device=device)

        # mini batching
        for start in range(0, len(train_images), batch_size):
            batch_indices = indices[start : start + batch_size]
            images = train_images[batch_indices]
            labels = train_labels[batch_indices]

            # clears the gradients between batches 
            optimizer.zero_grad()

            # this is the forward pass
            logits = model(images)

            # computes the loss for this pass
            loss = criterion(logits, labels)

            # this is the backpropagation
            loss.backward()

            # this applies the gradient descent
            optimizer.step()

            training_loss += loss.item() * len(labels)
            training_correct += (logits.argmax(dim=1) == labels).sum().item()

        model.eval()

        # This is the run on the test data
        with torch.no_grad():
            # forward pass
            test_logits = model(test_images)
            # computes the loss
            test_loss = criterion(test_logits, test_labels).item() * len(test_labels)
            # computes the amount the test run got correct
            test_correct = (test_logits.argmax(dim=1) == test_labels).sum().item()

        train_error = training_loss / len(train_images)
        train_accuracy = training_correct / len(train_images)
        test_error = test_loss / len(test_images)
        test_accuracy = test_correct / len(test_images)

        print(
            (
                f"Epoch: {epoch}\n"
                f"  Training set error: {train_error:.3f}\n"
                f"  Training set accuracy: {train_accuracy:.4f}\n"
                f"  Test set error: {test_error:.3f}\n"
                f"  Test set accuracy: {test_accuracy:.4f}"
            )
        )

    model_path = Path(__file__).resolve().parent / "model_pytorch.pt"
    torch.save(model.state_dict(), model_path)

if __name__ == "__main__":
    main()
