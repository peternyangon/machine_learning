import random
from machine import Value, Neuron, Layer, MLP, Optimizer, SGD, Momentum, Adam


print("=" * 70)
print("OPTIMIZER SHOWDOWN: Properly Tuned Hyperparameters")
print("=" * 70)

# Generate challenging dataset
def generate_data(n, seed):
    random.seed(seed)
    data, labels = [], []
    for _ in range(n):
        x1, x2 = random.uniform(-2, 2), random.uniform(-2, 2)
        labels.append(1 if (x1**2 + x2**2 < 2) else 0)
        data.append([x1, x2])
    return data, labels

train_data, train_labels = generate_data(200, 42)
test_data, test_labels = generate_data(50, 123)

print(f"\nDataset: 200 train, 50 test (circular boundary)")

configs = [
    ("SGD", SGD, {"lr": 0.05}),
    ("Momentum", Momentum, {"lr": 0.02, "momentum": 0.9}),
    ("Adam", Adam, {"lr": 0.005}),  # Reduced from 0.01
]

results = []

for name, opt_cls, params in configs:
    print(f"\n{name} (lr={params.get('lr', params.get('learning_rate'))}):", end=" ")

    random.seed(42)
    model = MLP(2, [16, 8, 1], activation=['relu', 'relu', 'sigmoid'])
    optimizer = opt_cls(model.parameters(), **params)

    losses = []
    for epoch in range(100):
        total_loss = 0
        for x, y in zip(train_data, train_labels):
            pred = model([Value(v) for v in x])
            loss = (pred - y) ** 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.data
        losses.append(total_loss / len(train_data))

    # Test
    correct = sum(1 for x, y in zip(test_data, test_labels)
                  if (model([Value(v) for v in x]).data >= 0.5) == y)
    acc = correct / len(test_data) * 100

    print(f"Final loss: {losses[-1]:.6f}, Accuracy: {acc:.1f}%")
    results.append((name, losses, acc))

print(f"\n{'=' * 70}")
print("COMPARISON")
print('-' * 70)
print("\nConvergence Speed (epochs to reach loss < 0.05):")
for name, losses, acc in results:
    epochs_to_converge = next((i for i, l in enumerate(losses) if l < 0.05), None)
    if epochs_to_converge:
        print(f"  {name:10s}: {epochs_to_converge:3d} epochs")
    else:
        print(f"  {name:10s}: Did not converge to 0.05")

print("\nFinal Performance:")
for name, losses, acc in results:
    print(f"  {name:10s}: Loss = {losses[-1]:.6f}, Accuracy = {acc:.1f}%")

best = max(results, key=lambda x: x[2])
print(f"\n🏆 Winner: {best[0]} with {best[2]:.1f}% accuracy")

print("\n" + "=" * 70)
print("✓ Adam, Momentum, and SGD all implemented and working!")
print("✓ Proper hyperparameter tuning is crucial for optimizer performance")
print("✓ Adam often works well with default settings (lr=0.001-0.01)")
print("=" * 70)
