import random
from machine import Value, Neuron, Layer, MLP


print("=== Testing Configurable Activations ===\n")

# Dataset
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0]

# Test 1: Single activation for all layers
print("1. Testing with single activation (ReLU for all layers)")
print("   Architecture: 3 -> 4 -> 4 -> 1 (all ReLU)")
random.seed(42)
model_relu = MLP(3, [4, 4, 1], activation='relu')
print(f"   Total parameters: {len(model_relu.parameters())}")
print(f"   Layer activations: {[layer.neurons[0].activation for layer in model_relu.layers]}\n")

# Test 2: Different activation per layer
print("2. Testing with per-layer activations")
print("   Architecture: 3 -> 4 (relu) -> 4 (relu) -> 1 (sigmoid)")
random.seed(42)
model_mixed = MLP(3, [4, 4, 1], activation=['relu', 'relu', 'sigmoid'])
print(f"   Total parameters: {len(model_mixed.parameters())}")
print(f"   Layer activations: {[layer.neurons[0].activation for layer in model_mixed.layers]}\n")

# Test 3: Compare training with different activations
print("3. Comparing training with different activations\n")

configs = [
    ('tanh', 'tanh'),
    ('relu', 'relu'),
    ('sigmoid', 'sigmoid'),
    (['relu', 'relu', 'tanh'], 'relu→relu→tanh'),
]

results = []

for activation, name in configs:
    random.seed(1337)
    model = MLP(3, [4, 4, 1], activation=activation)

    learning_rate = 0.01
    epochs = 50

    # Training
    for epoch in range(epochs):
        # Forward pass
        ypred = [model([Value(x) for x in row]) for row in xs]

        # Compute loss
        losses = [(yout - ygt)**2 for ygt, yout in zip(ys, ypred)]
        loss = sum(losses, Value(0.0))

        # Zero gradients
        for p in model.parameters():
            p.grad = 0.0

        # Backward pass
        loss.backward()

        # Update parameters
        for p in model.parameters():
            p.data -= learning_rate * p.grad

    # Final loss
    ypred = [model([Value(x) for x in row]) for row in xs]
    losses = [(yout - ygt)**2 for ygt, yout in zip(ys, ypred)]
    final_loss = sum([l.data for l in losses])

    results.append((name, final_loss))

    print(f"   {name:20s} - Final loss: {final_loss:.6f}")

# Find best
best = min(results, key=lambda x: x[1])
print(f"\n   Best configuration: {best[0]} (loss: {best[1]:.6f})")

# Test 4: Common pattern - ReLU hidden layers + sigmoid output
print("\n4. Testing common pattern: ReLU hidden + Sigmoid output")
print("   (Used for binary classification)")
random.seed(42)
model_classification = MLP(3, [8, 4, 1], activation=['relu', 'relu', 'sigmoid'])

print(f"   Architecture: 3 -> 8 (relu) -> 4 (relu) -> 1 (sigmoid)")

# Forward pass
x_test = [Value(1.0), Value(2.0), Value(-1.0)]
output = model_classification(x_test)

print(f"   Input: {[v.data for v in x_test]}")
print(f"   Output: {output.data:.4f} (bounded to [0,1] for probability)")
print(f"   This can be interpreted as: {output.data*100:.1f}% probability")

print("\n✓ Activation functions are fully configurable!")
print("✓ Can use single activation for all layers")
print("✓ Can use different activations per layer")
print("✓ All configurations support backpropagation")
print("✓ Ready for different neural network architectures!")
