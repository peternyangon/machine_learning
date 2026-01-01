# Machine.py - A Minimalist Deep Learning Framework

A lightweight, educational deep learning framework built from scratch in Python. Features automatic differentiation, neural network components, and popular optimization algorithms - all in pure Python with minimal dependencies.

## 🌟 Features

- **Automatic Differentiation**: Reverse-mode autodiff with computational graph
- **Neural Network Building Blocks**: Value, Neuron, Layer, and MLP classes
- **Multiple Activation Functions**: tanh, ReLU, sigmoid, and log
- **Loss Functions**: Binary cross-entropy and mean squared error
- **Optimizers**: SGD, Momentum, and Adam
- **Model Persistence**: Save and load trained models to/from JSON
- **Type Hints**: Full type annotation support for better IDE integration
- **Educational**: Clean, readable code perfect for learning how neural networks work

## 📋 Requirements

- Python 3.10+
- No required dependencies for core functionality
- Optional: `numpy` and `matplotlib` for visualization examples

## 🚀 Quick Start

### Basic Usage

```python
from machine import Value, MLP

# Create values and perform operations
a = Value(2.0)
b = Value(3.0)
c = a * b + Value(10.0)  # c = 2*3 + 10 = 16

# Compute gradients
c.backward()
print(f"dc/da = {a.grad}")  # 3.0
print(f"dc/db = {b.grad}")  # 2.0
```

### Building a Neural Network

```python
from machine import MLP, Value

# Create a 3-layer MLP: 2 inputs → 16 hidden → 16 hidden → 1 output
model = MLP(2, [16, 16, 1])

# Forward pass
x = [Value(0.5), Value(-0.3)]
output = model(x)

# Backward pass
output.backward()

# Access parameters
params = model.parameters()
print(f"Total parameters: {len(params)}")
```

### Training Example

```python
from machine import MLP, Value, SGD, mean_squared_error

# Create model
model = MLP(2, [8, 1])

# Training data
X_train = [[0, 0], [0, 1], [1, 0], [1, 1]]
y_train = [0, 1, 1, 0]  # XOR problem

# Optimizer
optimizer = SGD(model.parameters(), lr=0.1)

# Training loop
for epoch in range(100):
    total_loss = 0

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

        total_loss += loss.data

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {total_loss/len(X_train):.4f}")
```

## 🔄 Training Loop Anatomy

Every machine learning training loop follows the same pattern. Understanding this pattern is key to using any deep learning framework:

```python
for epoch in range(num_epochs):              # Repeat for multiple passes over data
    for x_batch, y_batch in dataset:         # Iterate through training data

        # Step 1: Forward Pass - Make predictions
        predictions = model(x_batch)

        # Step 2: Compute Loss - Measure how wrong we are
        loss = loss_function(predictions, y_batch)

        # Step 3: Zero Gradients - Clear old gradients (CRITICAL!)
        optimizer.zero_grad()

        # Step 4: Backward Pass - Compute gradients via backpropagation
        loss.backward()

        # Step 5: Update Weights - Apply gradient descent
        optimizer.step()
```

### Why This Order Matters

**1. Forward Pass First**
```python
predictions = model(x_batch)
```
- Computes output by passing input through the network
- Builds the computational graph for backpropagation

**2. Compute Loss**
```python
loss = loss_function(predictions, y_batch)
```
- Quantifies how far predictions are from true values
- The loss is what we're trying to minimize

**3. Zero Gradients (CRITICAL!)**
```python
optimizer.zero_grad()
```
- ⚠️ Gradients **accumulate** by default in the computational graph
- Must clear them before each backward pass
- Forgetting this causes gradients from previous batches to add up (wrong!)

**4. Backward Pass**
```python
loss.backward()
```
- Computes gradients for all parameters using the chain rule
- Gradients stored in each `Value.grad` attribute
- This is automatic differentiation in action

**5. Update Weights**
```python
optimizer.step()
```
- Uses computed gradients to update parameters
- Formula: `parameter = parameter - learning_rate * gradient`
- Different optimizers use different update rules

### Common Mistakes

❌ **Wrong: Forgetting to zero gradients**
```python
loss.backward()      # Gradients accumulate!
optimizer.step()     # Uses wrong gradients
```

❌ **Wrong: Wrong order**
```python
optimizer.step()     # Updates with old/zero gradients
optimizer.zero_grad()
loss.backward()
```

✅ **Correct: Always zero → backward → step**
```python
optimizer.zero_grad()  # Clear old gradients
loss.backward()        # Compute new gradients
optimizer.step()       # Update parameters
```

### Complete Training Example

```python
from machine import MLP, Value, Adam, mean_squared_error

model = MLP(2, [16, 1])
optimizer = Adam(model.parameters(), lr=0.01)

# Training data
X = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 1, 1, 0]  # XOR

# Training loop
for epoch in range(100):
    epoch_loss = 0

    for x_data, y_true in zip(X, y):
        # 1. Forward pass
        x = [Value(xi) for xi in x_data]
        y_pred = model(x)

        # 2. Compute loss
        loss = mean_squared_error(y_pred, y_true)

        # 3-5. Backward pass and update
        optimizer.zero_grad()  # Must come first!
        loss.backward()        # Compute gradients
        optimizer.step()       # Update weights

        epoch_loss += loss.data

    # Monitor training
    if epoch % 10 == 0:
        avg_loss = epoch_loss / len(X)
        print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f}")
```

## 🎓 Annotated Training Example

Here's a complete training loop with detailed line-by-line explanations:

```python
from machine import MLP, Value, Adam, mean_squared_error

# 1. CREATE MODEL ARCHITECTURE
# Building a neural network: 2 inputs → 8 hidden neurons → 1 output
model = MLP(2, [8, 1])  # Input size = 2, layers = [8 hidden, 1 output]

# 2. CREATE OPTIMIZER
# Adam optimizer manages how we update weights
# It needs to know which parameters to optimize and learning rate
optimizer = Adam(model.parameters(), lr=0.01)

# 3. PREPARE TRAINING DATA
# XOR problem: output is 1 when inputs differ, 0 when they match
X_train = [[0, 0], [0, 1], [1, 0], [1, 1]]  # 4 possible inputs
y_train = [0, 1, 1, 0]                       # Corresponding outputs

# 4. TRAINING LOOP
for epoch in range(100):  # Train for 100 complete passes through data
    epoch_loss = 0.0      # Track total loss for this epoch

    # Process each training example one at a time
    for x, y_true in zip(X_train, y_train):

        # --- FORWARD PASS ---
        # Convert raw numbers to Value objects (required for autodiff)
        x_val = [Value(xi) for xi in x]

        # Feed input through network to get prediction
        # This builds the computational graph for backpropagation
        y_pred = model(x_val)

        # --- COMPUTE LOSS ---
        # Measure how wrong our prediction is
        # Loss is a single Value object representing error
        loss = mean_squared_error(y_pred, y_true)

        # --- BACKWARD PASS ---
        # CRITICAL: Clear gradients from previous iteration
        # Gradients accumulate by default, so we must reset to 0
        optimizer.zero_grad()

        # Compute gradients via backpropagation
        # This populates the .grad attribute for all parameters
        loss.backward()

        # --- UPDATE WEIGHTS ---
        # Use computed gradients to improve parameters
        # Formula: w_new = w_old - learning_rate * gradient
        optimizer.step()

        # Accumulate loss for monitoring
        epoch_loss += loss.data

    # Print progress every 10 epochs
    if epoch % 10 == 0:
        avg_loss = epoch_loss / len(X_train)
        print(f"Epoch {epoch:3d} | Average Loss = {avg_loss:.4f}")

print("\nTraining complete!")

# 5. TEST THE TRAINED MODEL
print("\nTesting XOR predictions:")
for x, y_true in zip(X_train, y_train):
    # Convert to Value objects
    x_val = [Value(xi) for xi in x]

    # Get prediction (no gradient tracking needed for testing)
    y_pred = model(x_val)

    # Display results
    print(f"Input: {x} → Predicted: {y_pred.data:.3f}, True: {y_true}")
```

### Expected Output

```
Epoch   0 | Average Loss = 0.5234
Epoch  10 | Average Loss = 0.3421
Epoch  20 | Average Loss = 0.1876
Epoch  30 | Average Loss = 0.0982
Epoch  40 | Average Loss = 0.0521
Epoch  50 | Average Loss = 0.0287
Epoch  60 | Average Loss = 0.0165
Epoch  70 | Average Loss = 0.0098
Epoch  80 | Average Loss = 0.0061
Epoch  90 | Average Loss = 0.0041

Training complete!

Testing XOR predictions:
Input: [0, 0] → Predicted: 0.012, True: 0
Input: [0, 1] → Predicted: 0.987, True: 1
Input: [1, 0] → Predicted: 0.989, True: 1
Input: [1, 1] → Predicted: 0.023, True: 0
```

### Key Observations

**1. Loss Decreases Over Time**
- Epoch 0: Loss = 0.52 (model is random, poor predictions)
- Epoch 90: Loss = 0.004 (model has learned the pattern!)

**2. Predictions Improve**
- Model learns to output ~0 when XOR should be 0
- Model learns to output ~1 when XOR should be 1
- Small errors (0.012 instead of 0, 0.987 instead of 1) are acceptable

**3. Training Converges**
- Loss stops decreasing significantly after ~80 epochs
- This is a sign the model has learned as much as it can
- Further training would show diminishing returns

### Troubleshooting Training

**If loss doesn't decrease:**
- ❌ Learning rate too high (gradients explode)
  - Solution: Reduce `lr` (try 0.001 instead of 0.01)
- ❌ Learning rate too low (learning is too slow)
  - Solution: Increase `lr` or train for more epochs
- ❌ Network too small (can't learn the pattern)
  - Solution: Add more neurons or layers
- ❌ Forgot `optimizer.zero_grad()`
  - Solution: Always zero gradients before backward pass

**If loss oscillates wildly:**
- Learning rate is too high
- Try reducing `lr` by 10x (e.g., 0.01 → 0.001)
- Consider using Adam optimizer (adapts learning rate automatically)

**If predictions are all the same:**
- Model might be stuck predicting the mean
- Network might be too shallow
- Try different activation functions or architecture

## ⚠️ Common Training Loop Mistakes

Avoid these common pitfalls that can break training or cause incorrect results:

### Mistake 1: Forgetting to Zero Gradients ❌

**The Problem:** Gradients accumulate by default. If you don't clear them, old gradients add to new ones.

```python
# ❌ WRONG - Gradients accumulate across iterations!
for epoch in range(100):
    for x, y in data:
        y_pred = model(x)
        loss = loss_function(y_pred, y)
        loss.backward()  # Gradients ADD to existing values
        optimizer.step()
        # Missing: optimizer.zero_grad()

# Result: Gradients grow massive, weights explode, loss becomes NaN
```

```python
# ✅ CORRECT - Clear gradients before each backward pass
for epoch in range(100):
    for x, y in data:
        optimizer.zero_grad()  # Reset all gradients to 0
        y_pred = model(x)
        loss = loss_function(y_pred, y)
        loss.backward()
        optimizer.step()
```

**Why it matters:** Without zeroing, gradient for parameter `w` becomes:
- Iteration 1: `w.grad = 0.5`
- Iteration 2: `w.grad = 0.5 + 0.3 = 0.8` ❌ (should be just 0.3)
- Iteration 3: `w.grad = 0.8 + 0.4 = 1.2` ❌ (should be just 0.4)

### Mistake 2: Wrong Order of Operations ❌

**The Problem:** Operations must happen in the correct sequence.

```python
# ❌ WRONG - Updating weights before computing gradients
optimizer.step()      # Updates with old/zero gradients!
loss.backward()       # Computes new gradients (too late)
optimizer.zero_grad() # Clears the gradients we just computed

# ❌ WRONG - Zeroing gradients after using them
loss.backward()
optimizer.step()
optimizer.zero_grad() # Should be BEFORE backward, not after
```

```python
# ✅ CORRECT - The only correct order
optimizer.zero_grad()  # 1. Clear old gradients
loss.backward()        # 2. Compute new gradients
optimizer.step()       # 3. Update weights using new gradients
```

**Memory trick:** "Zero, Backward, Step" (ZBS)

### Mistake 3: Not Converting Data to Value Objects ❌

**The Problem:** Model requires `Value` objects, not raw floats.

```python
# ❌ WRONG - Raw numbers don't have .grad attribute
x = [0.5, -0.3]              # Plain Python floats
y_pred = model(x)            # TypeError: unsupported operand type(s)

# ❌ WRONG - Mixing Value and float
x = [Value(0.5), -0.3]       # Second element is float!
y_pred = model(x)            # Will fail in neuron computation
```

```python
# ✅ CORRECT - All inputs must be Value objects
x = [Value(0.5), Value(-0.3)]
y_pred = model(x)

# ✅ CORRECT - Convert list to Values
x_raw = [0.5, -0.3]
x_val = [Value(xi) for xi in x_raw]
y_pred = model(x_val)
```

### Mistake 4: Creating New Optimizer Each Iteration ❌

**The Problem:** Optimizers like Adam and Momentum maintain internal state (velocity, moving averages). Recreating them loses this state.

```python
# ❌ WRONG - Optimizer state is lost every epoch!
for epoch in range(100):
    optimizer = Adam(model.parameters())  # Creates fresh optimizer
    for x, y in data:
        optimizer.zero_grad()
        # ... training code ...
        optimizer.step()
    # Adam's moving averages are reset each epoch!
```

```python
# ✅ CORRECT - Create optimizer once, use throughout training
optimizer = Adam(model.parameters(), lr=0.001)  # Create ONCE

for epoch in range(100):
    for x, y in data:
        optimizer.zero_grad()
        # ... training code ...
        optimizer.step()  # Uses accumulated state
```

**Why it matters:**
- **Adam**: Maintains moving averages of gradients and squared gradients
- **Momentum**: Accumulates velocity over time
- Recreating loses this history, breaking the optimizer's adaptive behavior

### Mistake 5: Modifying Data Inside Training Loop ❌

**The Problem:** Accidentally modifying the original data can cause subtle bugs.

```python
# ❌ WRONG - Modifying original data
X_train = [[1.0, 2.0], [3.0, 4.0]]

for epoch in range(100):
    for x in X_train:
        x_val = [Value(xi) for xi in x]
        x.append(Value(5.0))  # Modifying original list!
        # X_train is now corrupted
```

```python
# ✅ CORRECT - Don't modify training data
X_train = [[1.0, 2.0], [3.0, 4.0]]

for epoch in range(100):
    for x in X_train:
        x_val = [Value(xi) for xi in x]  # Create new list
        # Original X_train remains unchanged
```

### Mistake 6: Wrong Loss Function for Task ❌

**The Problem:** Using the wrong loss function prevents proper learning.

```python
# ❌ WRONG - MSE for binary classification
# (When model outputs probabilities 0-1)
model = MLP(2, [8, 1], activation=['relu', 'sigmoid'])
loss = mean_squared_error(y_pred, y_true)  # Should use BCE!

# ❌ WRONG - BCE for regression
# (When predicting continuous values like temperature)
model = MLP(2, [8, 1], activation='tanh')
loss = binary_cross_entropy(y_pred, y_true)  # Should use MSE!
```

```python
# ✅ CORRECT - BCE for binary classification
model = MLP(2, [8, 1], activation=['relu', 'sigmoid'])
loss = binary_cross_entropy(y_pred, y_true)

# ✅ CORRECT - MSE for regression
model = MLP(2, [8, 1], activation='tanh')
loss = mean_squared_error(y_pred, y_true)
```

**Rule of thumb:**
- **Binary classification** (output 0 or 1): Use `binary_cross_entropy` with sigmoid activation
- **Regression** (continuous output): Use `mean_squared_error` with tanh/relu

### Quick Reference: Correct Training Loop Template

```python
# Setup (once before training)
model = MLP(nin, nouts, activation)
optimizer = Adam(model.parameters(), lr=0.01)  # Create once!

# Training loop
for epoch in range(num_epochs):
    for x_data, y_true in training_data:

        # Convert to Value objects
        x = [Value(xi) for xi in x_data]

        # Forward pass
        y_pred = model(x)
        loss = loss_function(y_pred, y_true)

        # Backward pass (ALWAYS in this order!)
        optimizer.zero_grad()  # 1. Zero first
        loss.backward()        # 2. Backward second
        optimizer.step()       # 3. Step last
```

**Remember: Zero → Backward → Step** (ZBS)

## 📚 API Documentation

### Value Class

The core automatic differentiation engine.

```python
class Value:
    def __init__(self, data: float, _children=(), _op="")
```

**Attributes:**
- `data: float` - The scalar value
- `grad: float` - The gradient (derivative) of this value
- `_prev: Set[Value]` - Parent nodes in computation graph
- `_op: str` - Operation that created this value

**Operations:**
- Arithmetic: `+`, `-`, `*`, `/`, `**` (power)
- Activation: `tanh()`, `relu()`, `sigmoid()`, `log()`
- Backpropagation: `backward()`

**Example:**
```python
x = Value(2.0)
y = Value(3.0)
z = x * y + Value(5.0)
z.backward()
print(x.grad, y.grad)  # 3.0, 2.0
```

### Neuron Class

A single neuron with configurable activation function.

```python
class Neuron:
    def __init__(self, nin: int, activation: str = 'tanh')
```

**Parameters:**
- `nin: int` - Number of input features
- `activation: str` - Activation function: 'tanh', 'relu', or 'sigmoid'

**Methods:**
- `__call__(x: list[Value]) -> Value` - Forward pass
- `parameters() -> list[Value]` - Returns all weights and bias

**Example:**
```python
neuron = Neuron(3, activation='relu')
x = [Value(1.0), Value(2.0), Value(3.0)]
output = neuron(x)
```

### Layer Class

A layer of neurons (fully connected).

```python
class Layer:
    def __init__(self, nin: int, nout: int, activation: str = 'tanh')
```

**Parameters:**
- `nin: int` - Number of inputs
- `nout: int` - Number of neurons (outputs)
- `activation: str` - Activation function for all neurons

**Methods:**
- `__call__(x: list[Value]) -> list[Value] | Value` - Forward pass
- `parameters() -> list[Value]` - Returns all parameters

**Example:**
```python
layer = Layer(2, 5, activation='relu')  # 2 inputs, 5 outputs
x = [Value(0.5), Value(-0.3)]
outputs = layer(x)
```

### MLP Class

Multi-layer perceptron (feedforward neural network).

```python
class MLP:
    def __init__(self, nin: int, nouts: list[int], activation: str | list[str] = 'tanh')
```

**Parameters:**
- `nin: int` - Number of input features
- `nouts: list[int]` - List of layer sizes (e.g., [16, 16, 1])
- `activation: str | list[str]` - Single activation for all layers, or per-layer list

**Methods:**
- `__call__(x: list[Value]) -> Value | list[Value]` - Forward pass
- `parameters() -> list[Value]` - Returns all parameters from all layers
- `save(filepath: str)` - Save model to JSON file
- `load(filepath: str)` - Load model from JSON file (class method)

**Example:**
```python
# Single activation for all layers
model = MLP(3, [16, 16, 1], activation='relu')

# Different activation per layer
model = MLP(3, [16, 16, 1], activation=['relu', 'relu', 'sigmoid'])

# Save and load
model.save('model.json')
loaded_model = MLP.load('model.json')
```

### Loss Functions

#### Binary Cross-Entropy

```python
def binary_cross_entropy(y_pred: Value, y_true: float) -> Value
```

For binary classification (outputs should be between 0 and 1).

**Example:**
```python
from machine import binary_cross_entropy

# Prediction from sigmoid activation
y_pred = Value(0.8)
y_true = 1.0  # True label

loss = binary_cross_entropy(y_pred, y_true)
```

#### Mean Squared Error

```python
def mean_squared_error(y_pred: Value, y_true: float) -> Value
```

For regression tasks.

**Example:**
```python
from machine import mean_squared_error

y_pred = Value(2.5)
y_true = 3.0

loss = mean_squared_error(y_pred, y_true)  # (2.5 - 3.0)^2
```

### Optimizers

#### SGD (Stochastic Gradient Descent)

```python
class SGD(Optimizer):
    def __init__(self, parameters: list[Value], lr: float = 0.01)
```

**Example:**
```python
from machine import SGD

optimizer = SGD(model.parameters(), lr=0.1)

# Training step
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

#### Momentum

```python
class Momentum(Optimizer):
    def __init__(self, parameters: list[Value], lr: float = 0.01, momentum: float = 0.9)
```

SGD with momentum for faster convergence.

**Example:**
```python
from machine import Momentum

optimizer = Momentum(model.parameters(), lr=0.05, momentum=0.9)
```

#### Adam

```python
class Adam(Optimizer):
    def __init__(self, parameters: list[Value], lr: float = 0.001,
                 beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8)
```

Adaptive learning rate optimizer (recommended default).

**Example:**
```python
from machine import Adam

optimizer = Adam(model.parameters(), lr=0.001)
```

## 🧪 Testing

The repository includes 14 comprehensive test files:

### Run All Tests
```bash
# Run individual test
python3 test_mlp.py
python3 test_backprop.py
python3 test_activations.py

# Run all tests
for test in test_*.py; do python3 $test; done
```

### Test Files
- `test_backprop.py` - Backward propagation verification
- `test_neuron.py` - Single neuron functionality
- `test_activations.py` - All activation functions
- `test_mlp.py` - Multi-layer perceptron
- `test_optimizers.py` - Optimizer comparison
- `test_bce_loss.py` - Binary cross-entropy loss
- `test_save_load.py` - Model persistence
- `train_real_dataset.py` - Real-world dataset training
- And more...

## 📊 Examples

### Classification Example

```python
from machine import MLP, Value, Adam, binary_cross_entropy

# Binary classification: predict if sum > 1
model = MLP(2, [8, 8, 1], activation=['relu', 'relu', 'sigmoid'])
optimizer = Adam(model.parameters(), lr=0.01)

# Training data
data = [
    ([0.0, 0.5], 0),
    ([0.5, 0.7], 1),
    ([0.2, 0.3], 0),
    ([0.8, 0.9], 1),
]

# Train
for epoch in range(100):
    for x, y in data:
        x_val = [Value(xi) for xi in x]
        y_pred = model(x_val)
        loss = binary_cross_entropy(y_pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### Regression Example

```python
from machine import MLP, Value, SGD, mean_squared_error

# Predict y = 2x1 + 3x2
model = MLP(2, [4, 1], activation='tanh')
optimizer = SGD(model.parameters(), lr=0.05)

data = [
    ([1.0, 2.0], 8.0),   # 2*1 + 3*2 = 8
    ([2.0, 1.0], 7.0),   # 2*2 + 3*1 = 7
    ([0.5, 1.5], 5.5),   # 2*0.5 + 3*1.5 = 5.5
]

for epoch in range(200):
    for x, y in data:
        x_val = [Value(xi) for xi in x]
        y_pred = model(x_val)
        loss = mean_squared_error(y_pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### Using Different Activations Per Layer

```python
from machine import MLP

# ReLU in hidden layers, sigmoid in output layer (for binary classification)
model = MLP(10, [32, 32, 1], activation=['relu', 'relu', 'sigmoid'])

# Tanh in hidden layers, no activation in output (for regression)
# Note: For no activation, use relu and ensure final layer is linear
model = MLP(5, [16, 16, 1], activation='tanh')
```

## 🎓 Learning Resources

This library is designed to be educational. Key concepts to understand:

1. **Automatic Differentiation**: The `Value` class builds a computational graph and computes gradients via reverse-mode autodiff (backpropagation)

2. **Chain Rule**: Gradients flow backward through the graph using the chain rule: `dL/dx = dL/dy * dy/dx`

3. **Neural Networks**: Composed of layers of neurons, each computing `activation(w·x + b)`

4. **Optimization**: Iteratively update parameters using gradients: `w = w - lr * dL/dw`

## 🏗️ Architecture

```
machine.py
├── Value              # Automatic differentiation engine
├── Neuron             # Single neuron with activation
├── Layer              # Collection of neurons
├── MLP                # Multi-layer perceptron
├── Loss Functions     # BCE, MSE
└── Optimizers         # SGD, Momentum, Adam
    ├── Optimizer      # Base class
    ├── SGD            # Stochastic gradient descent
    ├── Momentum       # SGD with momentum
    └── Adam           # Adaptive moment estimation
```

## 🔍 Key Design Decisions

1. **Pure Python**: No heavy dependencies, easy to understand and modify
2. **Type Hints**: Full type annotations for better IDE support
3. **Micrograd-inspired**: Based on Andrej Karpathy's micrograd, extended with more features
4. **Educational**: Code prioritizes clarity over performance
5. **Modular**: Easy to extend with new activations, layers, or optimizers

## 🚧 Limitations

- **Performance**: Pure Python implementation, not optimized for speed
- **Scale**: Designed for small to medium networks and educational use
- **Features**: Lacks advanced features like convolutions, batch normalization, etc.
- **Batching**: No vectorized batch operations (processes samples one at a time)

For production use cases, consider PyTorch or TensorFlow.

## 📝 License

This project is intended for educational purposes. Feel free to use, modify, and distribute.

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional activation functions (e.g., Leaky ReLU, GELU)
- More optimizers (e.g., RMSprop, AdaGrad)
- Batch processing support
- Additional loss functions
- Regularization (L1/L2)
- Learning rate scheduling

## 📧 Contact

For questions or feedback, please open an issue on the repository.

---

**Built with ❤️ for learning and education**
