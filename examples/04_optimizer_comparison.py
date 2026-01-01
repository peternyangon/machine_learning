"""
Example 4: Optimizer Comparison
================================
Compare different optimization algorithms on the same problem.

Optimizers tested:
1. SGD (Stochastic Gradient Descent) - Basic gradient descent
2. Momentum - SGD with velocity for faster convergence
3. Adam - Adaptive learning rates, usually best default choice

This demonstrates:
- How optimizer choice affects training speed
- Convergence patterns of different algorithms
- When to use which optimizer
"""

import sys
sys.path.append('..')

from machine import MLP, Value, SGD, Momentum, Adam, mean_squared_error
import random

print("=" * 70)
print("EXAMPLE 4: OPTIMIZER COMPARISON")
print("=" * 70)

# 1. Generate dataset (XOR problem)
X_train = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
y_train = [0.0, 1.0, 1.0, 0.0]

print(f"\n✓ Dataset: XOR problem ({len(X_train)} samples)")

# 2. Define optimizer configurations
optimizer_configs = [
    ("SGD", SGD, {"lr": 0.5}),
    ("Momentum", Momentum, {"lr": 0.1, "momentum": 0.9}),
    ("Adam", Adam, {"lr": 0.1}),
]

print(f"\n✓ Testing {len(optimizer_configs)} optimizers:")
for name, _, params in optimizer_configs:
    param_str = ", ".join(f"{k}={v}" for k, v in params.items())
    print(f"  - {name}: {param_str}")

# 3. Train with each optimizer
print("\n" + "=" * 70)
print("TRAINING COMPARISON")
print("=" * 70)

results = []
epochs = 100

for opt_name, opt_class, opt_params in optimizer_configs:
    print(f"\n{opt_name}")
    print("-" * 70)

    # Create fresh model for each optimizer
    random.seed(42)  # Same initialization for fair comparison
    model = MLP(2, [8, 1], activation='tanh')
    optimizer = opt_class(model.parameters(), **opt_params)

    # Track loss history
    loss_history = []

    # Training loop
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

        avg_loss = epoch_loss / len(X_train)
        loss_history.append(avg_loss)

        # Print progress
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch:3d} | Loss: {avg_loss:.6f}")

    # Test final model
    correct = 0
    for x, y_true in zip(X_train, y_train):
        x_val = [Value(xi) for xi in x]
        y_pred = model(x_val)
        predicted = 1 if y_pred.data > 0.5 else 0
        if predicted == y_true:
            correct += 1

    final_accuracy = (correct / len(X_train)) * 100

    # Store results
    results.append({
        'name': opt_name,
        'loss_history': loss_history,
        'final_loss': loss_history[-1],
        'final_accuracy': final_accuracy,
        'model': model
    })

# 4. Compare results
print("\n" + "=" * 70)
print("COMPARISON SUMMARY")
print("=" * 70)

print(f"\n{'Optimizer':<15} | {'Final Loss':<12} | {'Accuracy':<10} | {'Converged'}")
print("-" * 70)

for result in results:
    converged_epoch = "N/A"
    for i, loss in enumerate(result['loss_history']):
        if loss < 0.01:  # Threshold for "converged"
            converged_epoch = f"~{i} epochs"
            break

    print(f"{result['name']:<15} | {result['final_loss']:<12.6f} | "
          f"{result['final_accuracy']:<9.1f}% | {converged_epoch}")

# 5. Analyze convergence speed
print("\n" + "-" * 70)
print("CONVERGENCE ANALYSIS")
print("-" * 70)

for result in results:
    loss_history = result['loss_history']

    # Find when loss first drops below thresholds
    milestones = [0.5, 0.1, 0.01]
    print(f"\n{result['name']}:")

    for threshold in milestones:
        epoch = next((i for i, loss in enumerate(loss_history) if loss < threshold), None)
        if epoch is not None:
            print(f"  Loss < {threshold:4.2f}: Epoch {epoch:3d}")
        else:
            print(f"  Loss < {threshold:4.2f}: Not reached")

# 6. Test final predictions
print("\n" + "-" * 70)
print("FINAL PREDICTIONS (ALL OPTIMIZERS)")
print("-" * 70)

for result in results:
    model = result['model']
    print(f"\n{result['name']}:")

    for x, y_true in zip(X_train, y_train):
        x_val = [Value(xi) for xi in x]
        y_pred = model(x_val)
        predicted = 1 if y_pred.data > 0.5 else 0
        status = "✓" if predicted == y_true else "✗"
        print(f"  {x} → {y_pred.data:.3f} (class {predicted}) | True: {int(y_true)} {status}")

# 7. Recommendations
print("\n" + "=" * 70)
print("OPTIMIZER SELECTION GUIDE")
print("=" * 70)
print("""
1. SGD (Stochastic Gradient Descent)
   ✓ Pros: Simple, predictable, good for convex problems
   ✗ Cons: Slow convergence, sensitive to learning rate
   📌 Use when: You need simplicity or have a convex optimization

2. Momentum
   ✓ Pros: Faster than SGD, smooths out oscillations
   ✗ Cons: Still needs learning rate tuning
   📌 Use when: SGD is too slow but you want something simple

3. Adam (Adaptive Moment Estimation)
   ✓ Pros: Fast convergence, adapts learning rate automatically, robust
   ✗ Cons: More memory (stores moving averages), can overfit small datasets
   📌 Use when: Default choice for most problems

RECOMMENDATION: Start with Adam (lr=0.001 to 0.01)
If training is unstable, try lower learning rate or add regularization.
""")

# 8. Learning rate sensitivity
print("\n" + "=" * 70)
print("KEY INSIGHTS")
print("=" * 70)
print(f"""
1. Convergence Speed
   - Fastest: {'Adam' if results[2]['final_loss'] < results[0]['final_loss'] else 'Momentum'}
   - Slowest: {'SGD' if results[0]['final_loss'] > results[1]['final_loss'] else 'Momentum'}
   - Adam typically converges in fewer epochs

2. Learning Rate Sensitivity
   - SGD: Very sensitive - too high diverges, too low takes forever
   - Momentum: Less sensitive than SGD
   - Adam: Most robust - adapts learning rate per parameter

3. Final Performance
   - All can reach similar final accuracy given enough epochs
   - Difference is mainly in SPEED of convergence
   - Adam usually fastest to good solution

4. Practical Advice
   - Start with Adam (lr=0.001 or 0.01)
   - If overfitting, try SGD with lower learning rate
   - If training stalls, increase learning rate or switch optimizer
""")
