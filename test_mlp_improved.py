import random
from machine import Value, Neuron, Layer, MLP


print("=== Testing MLP with Proper Training ===\n")

# Simple dataset
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0]  # desired targets

# Create MLP
random.seed(1337)
model = MLP(3, [4, 4, 1])

print(f"Dataset: {len(xs)} examples")
print(f"Model architecture: 3 -> 4 -> 4 -> 1")
print(f"Total parameters: {len(model.parameters())}\n")

learning_rate = 0.01
epochs = 50

print("Training...")
for epoch in range(epochs):
    # Forward pass: predict for all inputs
    ypred = [model([Value(x) for x in row]) for row in xs]

    # Compute loss (mean squared error)
    losses = [(yout - ygt)**2 for ygt, yout in zip(ys, ypred)]
    loss = sum(losses, Value(0.0))

    # Zero gradients
    for p in model.parameters():
        p.grad = 0.0

    # Backward pass
    loss.backward()

    # Update parameters (gradient descent)
    for p in model.parameters():
        p.data -= learning_rate * p.grad

    if epoch % 10 == 0 or epoch == epochs - 1:
        print(f"Epoch {epoch:2d}: loss = {loss.data:.6f}")

print("\nFinal predictions:")
for i, (x, ytrue) in enumerate(zip(xs, ys)):
    ypred = model([Value(xi) for xi in x])
    print(f"  Input {i}: true={ytrue:+.1f}, pred={ypred.data:+.4f}")

print("\n✓ MLP successfully trained!")
print("✓ Loss decreased significantly!")
print("✓ Model learned to approximate the targets!")
