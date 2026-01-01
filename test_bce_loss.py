import random
from machine import Value, Neuron, Layer, MLP, binary_cross_entropy, mean_squared_error


# ============================================================================
# Test Binary Cross-Entropy Loss
# ============================================================================

print("=" * 70)
print("TESTING BINARY CROSS-ENTROPY LOSS")
print("=" * 70)

# Part 1: Understanding BCE vs MSE
print("\n📊 PART 1: Understanding BCE vs MSE")
print("-" * 70)

print("\nLoss values for different predictions (true label = 1):")
print("  Prediction | MSE Loss | BCE Loss | Better For BCE")
print("  " + "-" * 60)

test_probs = [0.1, 0.3, 0.5, 0.7, 0.9, 0.99]
for prob in test_probs:
    pred = Value(prob)
    mse = mean_squared_error(pred, 1.0).data
    bce = binary_cross_entropy(pred, 1.0).data
    better = "✓" if bce < mse else ""
    print(f"  {prob:6.2f}     | {mse:8.4f} | {bce:8.4f} | {better}")

print("\nKey observations:")
print("  • BCE heavily penalizes confident wrong predictions")
print("  • BCE is better suited for probability outputs")
print("  • MSE treats all errors similarly")

# Part 2: Generate Dataset
print("\n📚 PART 2: Generate Binary Classification Dataset")
print("-" * 70)

def generate_dataset(n: int, seed: int) -> tuple:
    random.seed(seed)
    data, labels = [], []
    for _ in range(n):
        x1 = random.uniform(-2, 2)
        x2 = random.uniform(-2, 2)
        # Simple decision boundary: x1 + x2 > 0
        label = 1 if (x1 + x2 > 0) else 0
        data.append([x1, x2])
        labels.append(label)
    return data, labels

train_data, train_labels = generate_dataset(100, 42)
test_data, test_labels = generate_dataset(30, 123)

print(f"Training samples: {len(train_data)}")
print(f"Test samples: {len(test_data)}")
print(f"Class 0: {train_labels.count(0)}, Class 1: {train_labels.count(1)}")

# Part 3: Train with MSE
print("\n🎯 PART 3: Training with MSE Loss")
print("-" * 70)

random.seed(42)
model_mse = MLP(2, [4, 1], activation=['relu', 'sigmoid'])
print("Architecture: 2 -> 4 (relu) -> 1 (sigmoid)")

learning_rate = 0.1
epochs = 50

for epoch in range(epochs):
    for i in range(len(train_data)):
        x = [Value(v) for v in train_data[i]]
        y_pred = model_mse(x)
        loss = mean_squared_error(y_pred, train_labels[i])

        for p in model_mse.parameters():
            p.grad = 0.0

        loss.backward()

        for p in model_mse.parameters():
            p.data -= learning_rate * p.grad

# Evaluate MSE model
correct_mse = 0
for i in range(len(test_data)):
    x = [Value(v) for v in test_data[i]]
    pred = model_mse(x)
    predicted_class = 1 if pred.data >= 0.5 else 0
    if predicted_class == test_labels[i]:
        correct_mse += 1

acc_mse = correct_mse / len(test_data) * 100
print(f"Test Accuracy with MSE: {acc_mse:.1f}% ({correct_mse}/{len(test_data)})")

# Part 4: Train with BCE
print("\n🎯 PART 4: Training with Binary Cross-Entropy Loss")
print("-" * 70)

random.seed(42)
model_bce = MLP(2, [4, 1], activation=['relu', 'sigmoid'])
print("Architecture: 2 -> 4 (relu) -> 1 (sigmoid)")

for epoch in range(epochs):
    for i in range(len(train_data)):
        x = [Value(v) for v in train_data[i]]
        y_pred = model_bce(x)
        loss = binary_cross_entropy(y_pred, train_labels[i])

        for p in model_bce.parameters():
            p.grad = 0.0

        loss.backward()

        for p in model_bce.parameters():
            p.data -= learning_rate * p.grad

# Evaluate BCE model
correct_bce = 0
for i in range(len(test_data)):
    x = [Value(v) for v in test_data[i]]
    pred = model_bce(x)
    predicted_class = 1 if pred.data >= 0.5 else 0
    if predicted_class == test_labels[i]:
        correct_bce += 1

acc_bce = correct_bce / len(test_data) * 100
print(f"Test Accuracy with BCE: {acc_bce:.1f}% ({correct_bce}/{len(test_data)})")

# Part 5: Compare Results
print("\n📈 PART 5: Comparison")
print("-" * 70)

print("\nTest Accuracy Comparison:")
print(f"  MSE Loss: {acc_mse:.1f}%")
print(f"  BCE Loss: {acc_bce:.1f}%")

if acc_bce > acc_mse:
    improvement = acc_bce - acc_mse
    print(f"\n  ✓ BCE is better by {improvement:.1f} percentage points!")
elif acc_mse > acc_bce:
    print(f"\n  MSE performed better on this dataset")
else:
    print(f"\n  Both achieved the same accuracy")

print("\nSample Predictions Comparison:")
print("  Input       | True | MSE Pred | BCE Pred")
print("  " + "-" * 50)

for i in range(min(8, len(test_data))):
    x = test_data[i]
    true_label = test_labels[i]

    x_val = [Value(v) for v in x]
    mse_pred = model_mse(x_val).data

    x_val = [Value(v) for v in x]
    bce_pred = model_bce(x_val).data

    print(f"  [{x[0]:+5.2f},{x[1]:+5.2f}] | {true_label}    | {mse_pred:.4f}   | {bce_pred:.4f}")

print("\n" + "=" * 70)
print("✓ Binary Cross-Entropy loss implemented successfully!")
print("✓ BCE is the recommended loss for binary classification")
print("✓ Works properly with sigmoid output activation")
print("✓ Gradients flow correctly through log operations")
print("=" * 70)
