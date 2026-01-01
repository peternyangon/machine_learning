"""
Example 2: Binary Classification
=================================
Classify points inside vs outside a circle.

Problem: Given a point (x, y), predict if it's inside a circle of radius 1.5
    - Inside circle: x² + y² < 1.5² → label = 1
    - Outside circle: x² + y² ≥ 1.5² → label = 0

This demonstrates:
- Binary classification with binary cross-entropy loss
- Using sigmoid activation for probability output
- Proper train/test split evaluation
"""

import sys
sys.path.append('..')

from machine import MLP, Value, Adam, binary_cross_entropy
import random

print("=" * 60)
print("EXAMPLE 2: BINARY CLASSIFICATION")
print("=" * 60)

# 1. Generate dataset
def generate_circle_data(n_samples, radius=1.5, seed=42):
    """Generate points and label them based on distance from origin."""
    random.seed(seed)
    data = []
    labels = []

    for _ in range(n_samples):
        x = random.uniform(-2.5, 2.5)
        y = random.uniform(-2.5, 2.5)
        distance = (x**2 + y**2) ** 0.5

        # Label: 1 if inside circle, 0 if outside
        label = 1.0 if distance < radius else 0.0

        data.append([x, y])
        labels.append(label)

    return data, labels

# Generate train and test sets
X_train, y_train = generate_circle_data(200, seed=42)
X_test, y_test = generate_circle_data(50, seed=123)

inside_count = sum(y_train)
outside_count = len(y_train) - inside_count

print(f"\n✓ Dataset generated:")
print(f"  Training: {len(X_train)} samples ({int(inside_count)} inside, {int(outside_count)} outside)")
print(f"  Testing: {len(X_test)} samples")
print(f"  Decision boundary: circle with radius 1.5")

# 2. Create model with sigmoid output for probabilities
# Network: 2 inputs → 8 hidden (relu) → 8 hidden (relu) → 1 output (sigmoid)
model = MLP(2, [8, 8, 1], activation=['relu', 'relu', 'sigmoid'])
print(f"\n✓ Model created: 2 → 8 (relu) → 8 (relu) → 1 (sigmoid)")
print(f"  Total parameters: {len(model.parameters())}")

# 3. Setup optimizer
optimizer = Adam(model.parameters(), lr=0.01)
print(f"✓ Optimizer: Adam (lr=0.01)")

# 4. Training loop
print("\n" + "-" * 60)
print("TRAINING")
print("-" * 60)

epochs = 50
for epoch in range(epochs):
    epoch_loss = 0.0
    correct = 0

    for x, y_true in zip(X_train, y_train):
        # Forward pass
        x_val = [Value(xi) for xi in x]
        y_pred = model(x_val)

        # Compute binary cross-entropy loss
        loss = binary_cross_entropy(y_pred, y_true)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.data

        # Track accuracy
        predicted_class = 1 if y_pred.data > 0.5 else 0
        if predicted_class == y_true:
            correct += 1

    # Print progress
    if epoch % 5 == 0 or epoch == epochs - 1:
        avg_loss = epoch_loss / len(X_train)
        accuracy = (correct / len(X_train)) * 100
        print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} | Train Accuracy: {accuracy:.1f}%")

# 5. Evaluate on test set
print("\n" + "-" * 60)
print("EVALUATION ON TEST SET")
print("-" * 60)

correct = 0
total_loss = 0.0

print("\nSample predictions:")
for i, (x, y_true) in enumerate(zip(X_test, y_test)):
    x_val = [Value(xi) for xi in x]
    y_pred = model(x_val)

    predicted_class = 1 if y_pred.data > 0.5 else 0
    if predicted_class == y_true:
        correct += 1

    loss = binary_cross_entropy(y_pred, y_true)
    total_loss += loss.data

    # Show first 5 predictions
    if i < 5:
        distance = (x[0]**2 + x[1]**2) ** 0.5
        status = "✓" if predicted_class == y_true else "✗"
        print(f"  Point ({x[0]:5.2f}, {x[1]:5.2f}) | Distance: {distance:.2f} | "
              f"Pred: {y_pred.data:.3f} ({predicted_class}) | True: {int(y_true)} {status}")

test_accuracy = (correct / len(X_test)) * 100
test_loss = total_loss / len(X_test)

print(f"\nTest Results:")
print(f"  Accuracy: {test_accuracy:.1f}% ({correct}/{len(X_test)} correct)")
print(f"  Average Loss: {test_loss:.4f}")

# 6. Key insights
print("\n" + "=" * 60)
print("KEY INSIGHTS")
print("=" * 60)
print(f"""
1. Binary Cross-Entropy Loss
   - Optimized for binary classification (0 or 1 labels)
   - Penalizes confident wrong predictions more heavily
   - Works well with sigmoid activation

2. Sigmoid Activation
   - Outputs probabilities between 0 and 1
   - Threshold at 0.5: >0.5 → class 1, <0.5 → class 0
   - Smooth decision boundary

3. Non-Linear Decision Boundary
   - The circle is a non-linear boundary
   - Hidden layers with ReLU create necessary non-linearity
   - Model learns to approximate the circular decision boundary

4. Results Interpretation
   - Training accuracy: Shows how well model fits training data
   - Test accuracy: Shows generalization to unseen data
   - Good test accuracy means model learned the pattern, not memorized
""")
