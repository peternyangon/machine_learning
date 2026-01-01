"""
Example 3: Regression
=====================
Predict continuous values using neural networks.

Problem: Learn the function f(x) = x² - 2x + 1 (a parabola)
    - Input: x value
    - Output: continuous y value

This demonstrates:
- Regression with mean squared error loss
- Learning continuous functions
- Comparing predictions to ground truth
"""

import sys
sys.path.append('..')

from machine import MLP, Value, Adam, mean_squared_error
import random

print("=" * 60)
print("EXAMPLE 3: REGRESSION")
print("=" * 60)

# 1. Generate dataset from a known function
def true_function(x):
    """The target function: f(x) = x² - 2x + 1"""
    return x**2 - 2*x + 1

def generate_regression_data(n_samples, x_range=(-2, 4), noise=0.1, seed=42):
    """Generate data from true function with optional noise."""
    random.seed(seed)
    data = []
    labels = []

    for _ in range(n_samples):
        x = random.uniform(*x_range)
        y = true_function(x)

        # Add small noise to make it realistic
        if noise > 0:
            y += random.uniform(-noise, noise)

        data.append([x])
        labels.append(y)

    return data, labels

# Generate train and test sets
X_train, y_train = generate_regression_data(100, seed=42)
X_test, y_test = generate_regression_data(20, seed=123)

print(f"\n✓ Dataset generated:")
print(f"  Target function: f(x) = x² - 2x + 1")
print(f"  Training: {len(X_train)} samples")
print(f"  Testing: {len(X_test)} samples")
print(f"  Input range: [-2, 4]")

# Show some examples
print("\nSample data points:")
for i in range(5):
    x = X_train[i][0]
    y = y_train[i]
    print(f"  x = {x:5.2f} → y = {y:5.2f}")

# 2. Create model
# Network: 1 input → 16 hidden → 16 hidden → 1 output
model = MLP(1, [16, 16, 1], activation='tanh')
print(f"\n✓ Model created: 1 → 16 → 16 → 1")
print(f"  Total parameters: {len(model.parameters())}")

# 3. Setup optimizer
optimizer = Adam(model.parameters(), lr=0.01)
print(f"✓ Optimizer: Adam (lr=0.01)")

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

        # Compute mean squared error
        loss = mean_squared_error(y_pred, y_true)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.data

    # Print progress
    if epoch % 10 == 0 or epoch == epochs - 1:
        avg_loss = epoch_loss / len(X_train)
        rmse = avg_loss ** 0.5  # Root mean squared error
        print(f"Epoch {epoch:3d} | MSE: {avg_loss:.6f} | RMSE: {rmse:.4f}")

# 5. Evaluate on test set
print("\n" + "-" * 60)
print("EVALUATION ON TEST SET")
print("-" * 60)

total_loss = 0.0
absolute_errors = []

print("\nPredictions vs Ground Truth:")
print(f"{'x':>8} | {'Predicted':>10} | {'True Value':>10} | {'Error':>8}")
print("-" * 50)

# Sort test data by x for better visualization
test_sorted = sorted(zip(X_test, y_test), key=lambda pair: pair[0][0])

for x, y_true in test_sorted:
    x_val = [Value(xi) for xi in x]
    y_pred = model(x_val)

    error = abs(y_pred.data - y_true)
    absolute_errors.append(error)

    loss = mean_squared_error(y_pred, y_true)
    total_loss += loss.data

    print(f"{x[0]:8.3f} | {y_pred.data:10.4f} | {y_true:10.4f} | {error:8.4f}")

# Calculate metrics
test_mse = total_loss / len(X_test)
test_rmse = test_mse ** 0.5
mae = sum(absolute_errors) / len(absolute_errors)  # Mean absolute error

print(f"\nTest Metrics:")
print(f"  Mean Squared Error (MSE): {test_mse:.6f}")
print(f"  Root MSE (RMSE): {test_rmse:.4f}")
print(f"  Mean Absolute Error (MAE): {mae:.4f}")

# 6. Predict at specific points
print("\n" + "-" * 60)
print("PREDICTIONS AT KEY POINTS")
print("-" * 60)

key_points = [0.0, 1.0, 2.0, 3.0]
print(f"\n{'x':>6} | {'Predicted':>10} | {'True f(x)':>10} | {'Error':>8}")
print("-" * 45)

for x_val_scalar in key_points:
    x_val = [Value(x_val_scalar)]
    y_pred = model(x_val)
    y_true = true_function(x_val_scalar)
    error = abs(y_pred.data - y_true)

    print(f"{x_val_scalar:6.1f} | {y_pred.data:10.4f} | {y_true:10.4f} | {error:8.4f}")

# 7. Key insights
print("\n" + "=" * 60)
print("KEY INSIGHTS")
print("=" * 60)
print(f"""
1. Mean Squared Error (MSE)
   - Standard loss for regression tasks
   - Penalizes large errors more than small ones (squared term)
   - Units: squared units of target variable

2. Root Mean Squared Error (RMSE)
   - Square root of MSE
   - Same units as target variable
   - Easier to interpret: avg error magnitude ≈ {test_rmse:.3f}

3. Function Approximation
   - Neural network learned to approximate f(x) = x² - 2x + 1
   - Hidden layers create non-linearity needed for parabola
   - More neurons/layers → can fit more complex functions

4. Generalization
   - Low test error means model generalized well
   - Model didn't just memorize training data
   - Can interpolate (predict within training range)

5. Continuous Predictions
   - Unlike classification (discrete classes)
   - Regression outputs any real number
   - Useful for: prices, temperatures, distances, etc.
""")
