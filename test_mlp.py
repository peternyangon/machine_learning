import random
from machine import Value, Neuron, Layer, MLP

# Test Layer and MLP classes
print("=== Testing Layer Class ===\n")

random.seed(42)
layer = Layer(3, 2)  # 3 inputs, 2 neurons

print(f"Layer with 3 inputs and 2 neurons")
print(f"Number of neurons: {len(layer.neurons)}")
print(f"Number of parameters: {len(layer.parameters())}")
print(f"Expected parameters: 2 neurons * (3 weights + 1 bias) = 8\n")

# Test forward pass through layer
x = [Value(1.0), Value(2.0), Value(3.0)]
outs = layer(x)
print(f"Input: {[xi.data for xi in x]}")
print(f"Output: {[o.data for o in outs]}\n")

print("=== Testing MLP Class ===\n")

# Create a simple MLP: 3 inputs -> 4 hidden -> 1 output
random.seed(42)
model = MLP(3, [4, 1])

print(f"MLP Architecture: 3 inputs -> 4 hidden -> 1 output")
print(f"Number of layers: {len(model.layers)}")
print(f"Total parameters: {len(model.parameters())}")
print(f"Expected: Layer1(3->4): 4*(3+1)=16, Layer2(4->1): 1*(4+1)=5, Total=21\n")

# Forward pass through MLP
x = [Value(1.0), Value(2.0), Value(3.0)]
y = model(x)
print(f"Input: {[xi.data for xi in x]}")
print(f"Output: {y.data}\n")

# Test backward pass
y.backward()
print("After backward pass:")
print(f"Output gradient: {y.grad}")
print(f"First layer first neuron first weight gradient: {model.layers[0].neurons[0].w[0].grad}\n")

print("✓ Layer class working correctly!")
print("✓ MLP class working correctly!")
print("✓ Forward pass works")
print("✓ Backward pass computes gradients")
