import numpy as np
import json

# Number of samples
num_train = 5
num_test = 3

# Dummy training data
train_loss = list(np.linspace(1.0, 0.2, num_train))
train_acc = list(np.linspace(0.5, 0.9, num_train))

# Dummy test data
test_loss = list(np.linspace(0.9, 0.3, num_test))
test_acc = list(np.linspace(0.6, 0.85, num_test))

# Dummy predictions (one-hot)
test_predictions = np.eye(2)[np.random.randint(0,2,size=num_test)].tolist()
test_labels = np.eye(2)[np.random.randint(0,2,size=num_test)].tolist()

# Dummy logits (probabilities for 2 classes)
test_logits = np.random.rand(num_test, 2).tolist()
# Normalize to sum to 1
test_logits = (np.array(test_logits)/np.sum(test_logits, axis=1, keepdims=True)).tolist()

# Combine into dict
dummy_data = {
    "train_loss": train_loss,
    "train_acc": train_acc,
    "test_loss": test_loss,
    "test_acc": test_acc,
    "test_predictions": test_predictions,
    "test_labels": test_labels,
    "test_logits": test_logits
}

# Save to JSON
with open("output.json", "w") as f:
    json.dump(dummy_data, f, indent=4)

print("Dummy data created: output.json")
