"""
Example 1: XOR Problem
======================
The classic XOR (exclusive OR) problem demonstrates that neural networks
can learn non-linearly separable functions.

XOR Truth Table:
    Input (x1, x2) | Output
    ---------------+--------
    (0, 0)         | 0
    (0, 1)         | 1
    (1, 0)         | 1
    (1, 1)         | 0

This problem is impossible for a single linear neuron to solve,
but a simple MLP with one hidden layer can learn it.
"""

import sys
sys.path.append('..')  # Add parent directory to path

from machine import MLP, Value, Adam, mean_squared_error

print("=" * 60)
print("EXAMPLE 1: XOR PROBLEM")
print("=" * 60)

# 1. Create the model
# Network: 2 inputs → 4 hidden neurons → 1 output
model = MLP(2, [4, 1], activation='tanh')
print(f"\n✓ Model created: 2 → 4 → 1")
print(f"  Total parameters: {len(model.parameters())}")

# 2. Setup optimizer
optimizer = Adam(model.parameters(), lr=0.1)
print(f"✓ Optimizer: Adam (lr=0.1)")

# 3. Training data (XOR truth table)
X_train = [
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
]
y_train = [0.0, 1.0, 1.0, 0.0]

print(f"✓ Training data: {len(X_train)} samples")
print("\nXOR Truth Table:")
for x, y in zip(X_train, y_train):
    print(f"  {x} → {y}")

# 4. Training loop
print("\n" + "-" * 60)
print("TRAINING")
print("-" * 60)

epochs = 100
for epoch in range(epochs):
    epoch_loss = 0.0

    for x, y_true in zip(X_train, y_train):
        # Forward pass
        x_val = [Value(xi) for xi in x]
        y_pred = model(x_val)

        # Compute loss
        loss = mean_squared_error(y_pred, y_true)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.data

    # Print progress
    if epoch % 10 == 0 or epoch == epochs - 1:
        avg_loss = epoch_loss / len(X_train)
        print(f"Epoch {epoch:3d} | Loss: {avg_loss:.6f}")

# 5. Test the trained model
print("\n" + "-" * 60)
print("RESULTS")
print("-" * 60)

print("\nPredictions:")
correct = 0
for x, y_true in zip(X_train, y_train):
    x_val = [Value(xi) for xi in x]
    y_pred = model(x_val)

    # Round to nearest integer for classification
    y_pred_rounded = round(y_pred.data)
    is_correct = "✓" if y_pred_rounded == y_true else "✗"

    if y_pred_rounded == y_true:
        correct += 1

    print(f"  {x} → Predicted: {y_pred.data:.3f} (rounded: {y_pred_rounded}) | True: {int(y_true)} {is_correct}")

accuracy = (correct / len(X_train)) * 100
print(f"\nAccuracy: {accuracy:.0f}% ({correct}/{len(X_train)} correct)")

# 6. Interpretation
print("\n" + "=" * 60)
print("KEY INSIGHTS")
print("=" * 60)
print("""
1. XOR is NOT linearly separable
   - A single neuron cannot solve this
   - A hidden layer adds non-linearity needed to learn XOR

2. The network learns to:
   - Output ~0 when both inputs are same (0,0) or (1,1)
   - Output ~1 when inputs are different (0,1) or (1,0)

3. This demonstrates:
   - Universal approximation theorem in action
   - Why deep learning is powerful (non-linear function approximation)
""")
