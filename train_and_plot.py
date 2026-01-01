import random
from machine import Value, MLP


print("=== Training MLP and Plotting Loss ===\n")

# Dataset
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0]

# Create MLP
random.seed(1337)
model = MLP(3, [4, 4, 1])

print(f"Dataset: {len(xs)} examples")
print(f"Model architecture: 3 -> 4 -> 4 -> 1")
print(f"Total parameters: {len(model.parameters())}\n")

learning_rate = 0.01
epochs = 100

# Track losses for plotting
loss_history = []

print("Training...")
for epoch in range(epochs):
    # Forward pass
    ypred = [model([Value(x) for x in row]) for row in xs]

    # Compute loss
    losses = [(yout - ygt)**2 for ygt, yout in zip(ys, ypred)]
    loss = sum(losses, Value(0.0))

    # Store loss for plotting
    loss_history.append(loss.data)

    # Zero gradients
    for p in model.parameters():
        p.grad = 0.0

    # Backward pass
    loss.backward()

    # Update parameters
    for p in model.parameters():
        p.data -= learning_rate * p.grad

    if epoch % 20 == 0 or epoch == epochs - 1:
        print(f"Epoch {epoch:3d}: loss = {loss.data:.6f}")

print("\nFinal predictions:")
for i, (x, ytrue) in enumerate(zip(xs, ys)):
    ypred = model([Value(xi) for xi in x])
    print(f"  Input {i}: true={ytrue:+.1f}, pred={ypred.data:+.4f}")

# Create ASCII plot of loss
print("\n=== Training Loss Plot ===\n")

# Normalize loss values for plotting
max_loss = max(loss_history)
min_loss = min(loss_history)
height = 20  # Height of the plot in characters
width = 60   # Width of the plot

# Create the plot
plot = [[' ' for _ in range(width)] for _ in range(height)]

# Plot the loss curve
for i, loss_val in enumerate(loss_history):
    x = int((i / len(loss_history)) * (width - 1))
    # Normalize to plot height (inverted because row 0 is top)
    y = height - 1 - int(((loss_val - min_loss) / (max_loss - min_loss + 1e-8)) * (height - 1))
    y = max(0, min(height - 1, y))
    plot[y][x] = '●'

# Print the plot
print(f"Loss over {epochs} epochs (max={max_loss:.2f}, min={min_loss:.2f})")
print("┌" + "─" * width + "┐")
for i, row in enumerate(plot):
    # Add y-axis labels
    if i == 0:
        label = f"{max_loss:.2f}"
    elif i == height - 1:
        label = f"{min_loss:.2f}"
    elif i == height // 2:
        label = f"{(max_loss + min_loss) / 2:.2f}"
    else:
        label = " " * 5
    print(f"│{''.join(row)}│ {label}")
print("└" + "─" * width + "┘")
print(f" Epoch 0{' ' * (width - 15)}Epoch {epochs}")

print("\n✓ Training complete!")
print(f"✓ Loss decreased from {loss_history[0]:.4f} to {loss_history[-1]:.4f}")
print(f"✓ Reduction: {((loss_history[0] - loss_history[-1]) / loss_history[0] * 100):.1f}%")
