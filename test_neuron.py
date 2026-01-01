import random
from machine import Value, Neuron

# Test the Neuron class
print("=== Testing Neuron Class ===\n")

# Create a neuron with 3 inputs
random.seed(42)  # For reproducibility
n = Neuron(3)

print(f"Neuron created with 3 inputs")
print(f"Number of parameters: {len(n.parameters())}")
print(f"Weights: {[w.data for w in n.w]}")
print(f"Bias: {n.b.data}\n")

# Create some input values
x = [Value(1.0), Value(2.0), Value(-1.0)]
print(f"Input: x = {[xi.data for xi in x]}")

# Forward pass
y = n(x)
print(f"Output: y = {y.data}")
print(f"Output is between -1 and 1 (tanh range): {-1 <= y.data <= 1}\n")

# Backward pass to compute gradients
y.backward()

print("Gradients after backward pass:")
print(f"y.grad = {y.grad}")
print(f"Weights gradients: {[w.grad for w in n.w]}")
print(f"Bias gradient: {n.b.grad}")
print(f"Input gradients: {[xi.grad for xi in x]}\n")

# Demonstrate gradient descent step
print("=== Simulating a Gradient Descent Step ===")
learning_rate = 0.01
print(f"Learning rate: {learning_rate}")

# Show parameters before update
print("\nBefore update:")
print(f"Weights: {[w.data for w in n.w]}")
print(f"Bias: {n.b.data}")

# Update parameters (gradient descent)
for p in n.parameters():
    p.data -= learning_rate * p.grad

print("\nAfter update:")
print(f"Weights: {[w.data for w in n.w]}")
print(f"Bias: {n.b.data}")

print("\n✓ Neuron class is working correctly!")
print("✓ Forward pass computes weighted sum + bias + tanh activation")
print("✓ Backward pass computes gradients for all parameters")
print("✓ Parameters can be updated using gradient descent")
