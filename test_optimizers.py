import random
from machine import Value, Neuron, Layer, MLP, mean_squared_error, Optimizer, SGD, Momentum, Adam


# ============================================================================
# Test Optimizers
# ============================================================================

print("=" * 70)
print("COMPARING OPTIMIZERS: SGD vs Momentum vs Adam")
print("=" * 70)

# Generate dataset
def generate_dataset(n: int, seed: int) -> tuple:
    random.seed(seed)
    data, labels = [], []
    for _ in range(n):
        x1 = random.uniform(-2, 2)
        x2 = random.uniform(-2, 2)
        # Non-linear decision boundary: x1^2 + x2^2 < 2
        label = 1 if (x1**2 + x2**2 < 2) else 0
        data.append([x1, x2])
        labels.append(label)
    return data, labels

train_data, train_labels = generate_dataset(150, 42)
test_data, test_labels = generate_dataset(50, 123)

print(f"\n📊 Dataset: {len(train_data)} train, {len(test_data)} test")
print(f"Task: Circular decision boundary (x1² + x2² < 2)")
print(f"Class distribution: {train_labels.count(0)} class 0, {train_labels.count(1)} class 1")

# Compare optimizers
optimizers_config = [
    ("SGD", SGD, {"lr": 0.1}),
    ("Momentum", Momentum, {"lr": 0.05, "momentum": 0.9}),
    ("Adam", Adam, {"lr": 0.01}),
]

results = []

for opt_name, opt_class, opt_params in optimizers_config:
    print(f"\n{'=' * 70}")
    print(f"Training with {opt_name} optimizer")
    print(f"Parameters: {opt_params}")
    print('-' * 70)

    # Create model
    random.seed(42)
    model = MLP(2, [8, 4, 1], activation=['relu', 'relu', 'sigmoid'])

    # Create optimizer
    optimizer = opt_class(model.parameters(), **opt_params)

    # Training
    epochs = 50
    loss_history = []

    for epoch in range(epochs):
        epoch_loss = 0

        for i in range(len(train_data)):
            x = [Value(v) for v in train_data[i]]
            y_pred = model(x)
            loss = mean_squared_error(y_pred, train_labels[i])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.data

        avg_loss = epoch_loss / len(train_data)
        loss_history.append(avg_loss)

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch:2d}: loss = {avg_loss:.6f}")

    # Evaluate
    correct = 0
    for i in range(len(test_data)):
        x = [Value(v) for v in test_data[i]]
        pred = model(x)
        predicted_class = 1 if pred.data >= 0.5 else 0
        if predicted_class == test_labels[i]:
            correct += 1

    accuracy = correct / len(test_data) * 100
    final_loss = loss_history[-1]

    print(f"\n  Final loss: {final_loss:.6f}")
    print(f"  Test accuracy: {accuracy:.1f}% ({correct}/{len(test_data)})")

    results.append({
        'name': opt_name,
        'accuracy': accuracy,
        'final_loss': final_loss,
        'loss_history': loss_history
    })

# Comparison
print(f"\n{'=' * 70}")
print("RESULTS SUMMARY")
print('=' * 70)

print("\n📊 Final Results:")
print("  Optimizer  | Final Loss | Test Accuracy | Convergence")
print("  " + "-" * 60)

for r in results:
    # Measure convergence (loss at epoch 10 vs final)
    improvement = r['loss_history'][10] - r['final_loss']
    convergence = "Fast" if improvement > 0.05 else "Moderate" if improvement > 0.02 else "Slow"
    print(f"  {r['name']:10s} | {r['final_loss']:10.6f} | {r['accuracy']:6.1f}%       | {convergence}")

# Find best
best_acc = max(results, key=lambda x: x['accuracy'])
best_loss = min(results, key=lambda x: x['final_loss'])

print(f"\n🏆 Best Accuracy: {best_acc['name']} ({best_acc['accuracy']:.1f}%)")
print(f"🏆 Lowest Loss: {best_loss['name']} ({best_loss['final_loss']:.6f})")

# Learning curves
print("\n📈 Learning Curves (loss over epochs):")
print("  Epoch | " + " | ".join([f"{r['name']:8s}" for r in results]))
print("  " + "-" * (9 + 12 * len(results)))

for epoch in [0, 10, 20, 30, 40, 49]:
    losses = [f"{r['loss_history'][epoch]:8.6f}" for r in results]
    print(f"  {epoch:5d} | " + " | ".join(losses))

print("\n💡 Key Observations:")
print("  • Adam: Adaptive learning rates, often converges faster")
print("  • Momentum: Smooths updates, helps escape local minima")
print("  • SGD: Simple but can be effective with good learning rate")

print("\n" + "=" * 70)
print("✓ All optimizers implemented successfully!")
print("✓ Adam and Momentum typically outperform vanilla SGD")
print("✓ Use optimizer.zero_grad() and optimizer.step() pattern")
print("=" * 70)
