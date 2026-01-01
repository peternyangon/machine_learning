import math
import random
import json
from typing import Callable, Set, Tuple, Union


class Value:
    def __init__(self, data: float, _children: Tuple['Value', ...] = (), _op: str = "") -> None:
        self.data: float = data
        self.grad: float = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: Set['Value'] = set(_children)
        self._op: str = _op


    def __repr__(self) -> str:
        return f"Value(data={self.data})"

    def __add__(self, other: 'Value') -> 'Value':
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: 'Value') -> 'Value':
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __sub__(self, other: 'Value') -> 'Value':
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data - other.data, (self, other), "-")

        def _backward() -> None:
            self.grad += out.grad
            other.grad += -out.grad

        out._backward = _backward
        return out

    def __pow__(self, power: Union[int, float]) -> 'Value':
        """Power operation: x^n"""
        assert isinstance(power, (int, float)), "power must be int or float"
        out = Value(self.data ** power, (self,), f"**{power}")

        def _backward() -> None:
            self.grad += power * (self.data ** (power - 1)) * out.grad

        out._backward = _backward
        return out

    def __neg__(self) -> 'Value':
        """Negation: -x"""
        return self * -1

    def __radd__(self, other: Union[int, float]) -> 'Value':
        """Reverse add: allows scalar + Value"""
        return self + other

    def __rmul__(self, other: Union[int, float]) -> 'Value':
        """Reverse multiply: allows scalar * Value"""
        return self * other

    def __rsub__(self, other: Union[int, float]) -> 'Value':
        """Reverse subtract: allows scalar - Value"""
        return Value(other) - self

    def __truediv__(self, other: Union[int, float, 'Value']) -> 'Value':
        """Division: x / y = x * y^(-1)"""
        other = other if isinstance(other, Value) else Value(other)
        return self * (other ** -1)

    def __rtruediv__(self, other: Union[int, float]) -> 'Value':
        """Reverse division: allows scalar / Value"""
        return Value(other) / self

    def tanh(self) -> 'Value':
        x = self.data
        t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1)
        out = Value(t, (self,), 'tanh')

        def _backward() -> None:
            self.grad += (1 - t**2) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> 'Value':
        """ReLU activation: max(0, x)"""
        out = Value(max(0, self.data), (self,), 'relu')

        def _backward() -> None:
            self.grad += (out.data > 0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self) -> 'Value':
        """Sigmoid activation: 1 / (1 + e^(-x))"""
        x = self.data
        sig = 1 / (1 + math.exp(-x))
        out = Value(sig, (self,), 'sigmoid')

        def _backward() -> None:
            self.grad += sig * (1 - sig) * out.grad

        out._backward = _backward
        return out

    def log(self) -> 'Value':
        """Natural logarithm: ln(x)"""
        assert self.data > 0, "log only defined for positive values"
        out = Value(math.log(self.data), (self,), 'log')

        def _backward() -> None:
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def backward(self) -> None:
        # Build topological order of all nodes in the graph
        topo: list['Value'] = []
        visited: Set['Value'] = set()

        def build_topo(v: 'Value') -> None:
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # Start with gradient of 1.0 at output node
        self.grad = 1.0

        # Go through nodes in reverse topological order and apply chain rule
        for node in reversed(topo):
            node._backward()


class Neuron:
    def __init__(self, nin: int, activation: str = 'tanh') -> None:
        """Initialize a neuron with nin inputs.

        Args:
            nin: Number of inputs
            activation: Activation function - 'tanh', 'relu', or 'sigmoid' (default: 'tanh')
        """
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))
        self.activation = activation

    def __call__(self, x: list[Value]) -> Value:
        """Forward pass: compute weighted sum + bias, then apply activation."""
        # w * x + b
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)

        # Apply activation function
        if self.activation == 'relu':
            out = act.relu()
        elif self.activation == 'sigmoid':
            out = act.sigmoid()
        elif self.activation == 'tanh':
            out = act.tanh()
        else:
            raise ValueError(f"Unknown activation: {self.activation}. Use 'tanh', 'relu', or 'sigmoid'")

        return out

    def parameters(self) -> list[Value]:
        """Return all parameters (weights and bias) of this neuron."""
        return self.w + [self.b]


class Layer:
    def __init__(self, nin: int, nout: int, activation: str = 'tanh') -> None:
        """Initialize a layer with nin inputs and nout neurons.

        Args:
            nin: Number of inputs
            nout: Number of neurons (outputs)
            activation: Activation function for all neurons - 'tanh', 'relu', or 'sigmoid' (default: 'tanh')
        """
        self.neurons = [Neuron(nin, activation) for _ in range(nout)]

    def __call__(self, x: list[Value]) -> list[Value]:
        """Forward pass: apply all neurons to the input."""
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self) -> list[Value]:
        """Return all parameters from all neurons in this layer."""
        return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP:
    def __init__(self, nin: int, nouts: list[int], activation: str | list[str] = 'tanh') -> None:
        """Initialize a multi-layer perceptron.

        Args:
            nin: Number of inputs
            nouts: List of output sizes for each layer
                   e.g., [4, 4, 1] creates 2 hidden layers with 4 neurons each and 1 output
            activation: Activation function(s). Can be:
                       - A single string ('tanh', 'relu', 'sigmoid') for all layers
                       - A list of strings, one per layer
                       Default: 'tanh'
        """
        sz = [nin] + nouts

        # Handle activation parameter
        if isinstance(activation, str):
            # Single activation for all layers
            activations = [activation] * len(nouts)
        elif isinstance(activation, list):
            # Per-layer activations
            if len(activation) != len(nouts):
                raise ValueError(f"If activation is a list, it must have {len(nouts)} elements (one per layer)")
            activations = activation
        else:
            raise ValueError("activation must be a string or list of strings")

        self.layers = [Layer(sz[i], sz[i+1], activations[i]) for i in range(len(nouts))]

    def __call__(self, x: list[Value]) -> Value | list[Value]:
        """Forward pass: pass input through all layers sequentially."""
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> list[Value]:
        """Return all parameters from all layers."""
        return [p for layer in self.layers for p in layer.parameters()]

    def save(self, filepath: str) -> None:
        """Save model architecture and parameters to a JSON file.

        Args:
            filepath: Path to save the model file
        """
        # Extract architecture
        nin = len(self.layers[0].neurons[0].w)
        nouts = [len(layer.neurons) for layer in self.layers]
        activations = [layer.neurons[0].activation for layer in self.layers]

        # Extract all parameter values
        param_values = [p.data for p in self.parameters()]

        # Create model dictionary
        model_dict = {
            'architecture': {
                'nin': nin,
                'nouts': nouts,
                'activations': activations
            },
            'parameters': param_values
        }

        # Save to file
        with open(filepath, 'w') as f:
            json.dump(model_dict, f, indent=2)

        print(f"Model saved to {filepath}")
        print(f"  Architecture: {nin} -> {' -> '.join(map(str, nouts))}")
        print(f"  Parameters: {len(param_values)}")

    @classmethod
    def load(cls, filepath: str) -> 'MLP':
        """Load model architecture and parameters from a JSON file.

        Args:
            filepath: Path to the saved model file

        Returns:
            MLP instance with loaded parameters
        """
        # Load from file
        with open(filepath, 'r') as f:
            model_dict = json.load(f)

        # Extract architecture
        nin = model_dict['architecture']['nin']
        nouts = model_dict['architecture']['nouts']
        activations = model_dict['architecture']['activations']
        param_values = model_dict['parameters']

        # Create model with same architecture
        model = cls(nin, nouts, activations)

        # Load parameter values
        params = model.parameters()
        if len(params) != len(param_values):
            raise ValueError(f"Parameter count mismatch: expected {len(params)}, got {len(param_values)}")

        for param, value in zip(params, param_values):
            param.data = value

        print(f"Model loaded from {filepath}")
        print(f"  Architecture: {nin} -> {' -> '.join(map(str, nouts))}")
        print(f"  Parameters: {len(param_values)}")

        return model


# ============================================================================
# Loss Functions
# ============================================================================

def binary_cross_entropy(y_pred: Value, y_true: float) -> Value:
    """Binary cross-entropy loss for binary classification.

    Formula: -[y*log(p) + (1-y)*log(1-p)]

    Args:
        y_pred: Predicted probability (should be between 0 and 1, e.g., from sigmoid)
        y_true: True label (0 or 1)

    Returns:
        Binary cross-entropy loss value

    Note: Uses small epsilon for numerical stability in log computations
    """
    epsilon = 1e-7

    # Clamp prediction to avoid log(0)
    # Note: We need to work with the data directly for clamping
    clamped_data = max(epsilon, min(1 - epsilon, y_pred.data))
    clamped_pred = Value(clamped_data)
    clamped_pred._prev = {y_pred}
    clamped_pred._op = 'clamp'

    # Set up backward pass for clamping
    def _backward() -> None:
        # Gradient passes through if within bounds, else 0
        if epsilon < y_pred.data < 1 - epsilon:
            y_pred.grad += clamped_pred.grad

    clamped_pred._backward = _backward

    if y_true == 1:
        # -log(p)
        loss = clamped_pred.log() * -1
    else:  # y_true == 0
        # -log(1-p)
        one_minus_p = 1.0 - clamped_pred
        loss = one_minus_p.log() * -1

    return loss


def mean_squared_error(y_pred: Value, y_true: float) -> Value:
    """Mean squared error loss.

    Formula: (y_pred - y_true)^2

    Args:
        y_pred: Predicted value
        y_true: True value

    Returns:
        MSE loss value
    """
    return (y_pred - y_true) ** 2


# ============================================================================
# Optimizers
# ============================================================================

class Optimizer:
    """Base optimizer class."""

    def __init__(self, parameters: list[Value], lr: float = 0.01) -> None:
        """Initialize optimizer.

        Args:
            parameters: List of Value objects to optimize
            lr: Learning rate
        """
        self.parameters = parameters
        self.lr = lr

    def zero_grad(self) -> None:
        """Zero out all gradients."""
        for p in self.parameters:
            p.grad = 0.0

    def step(self) -> None:
        """Update parameters. To be implemented by subclasses."""
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic Gradient Descent optimizer."""

    def step(self) -> None:
        """Update parameters using vanilla gradient descent."""
        for p in self.parameters:
            p.data -= self.lr * p.grad


class Momentum(Optimizer):
    """SGD with momentum optimizer."""

    def __init__(self, parameters: list[Value], lr: float = 0.01, momentum: float = 0.9) -> None:
        """Initialize momentum optimizer.

        Args:
            parameters: List of Value objects to optimize
            lr: Learning rate
            momentum: Momentum coefficient (typically 0.9)
        """
        super().__init__(parameters, lr)
        self.momentum = momentum
        self.velocities = [0.0 for _ in parameters]

    def step(self) -> None:
        """Update parameters using momentum.

        Formula: v = momentum * v - lr * grad
                 param = param + v
        """
        for i, p in enumerate(self.parameters):
            self.velocities[i] = self.momentum * self.velocities[i] - self.lr * p.grad
            p.data += self.velocities[i]


class Adam(Optimizer):
    """Adam optimizer (Adaptive Moment Estimation)."""

    def __init__(self, parameters: list[Value], lr: float = 0.001,
                 beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8) -> None:
        """Initialize Adam optimizer.

        Args:
            parameters: List of Value objects to optimize
            lr: Learning rate (default: 0.001)
            beta1: Exponential decay rate for first moment (default: 0.9)
            beta2: Exponential decay rate for second moment (default: 0.999)
            epsilon: Small constant for numerical stability (default: 1e-8)
        """
        super().__init__(parameters, lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        # Initialize moment estimates
        self.m = [0.0 for _ in parameters]  # First moment (mean)
        self.v = [0.0 for _ in parameters]  # Second moment (variance)
        self.t = 0  # Time step

    def step(self) -> None:
        """Update parameters using Adam.

        Formula:
            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * grad^2
            m_hat = m / (1 - beta1^t)
            v_hat = v / (1 - beta2^t)
            param = param - lr * m_hat / (sqrt(v_hat) + epsilon)
        """
        self.t += 1

        for i, p in enumerate(self.parameters):
            # Update biased first moment estimate
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * p.grad

            # Update biased second moment estimate
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (p.grad ** 2)

            # Compute bias-corrected first moment estimate
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)

            # Compute bias-corrected second moment estimate
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            # Update parameters
            p.data -= self.lr * m_hat / (math.sqrt(v_hat) + self.epsilon)


# ============================================================================
# Tests and Examples
# ============================================================================

if __name__ == '__main__':
    try:
        import numpy as np
        import matplotlib.pyplot as plt

        def f(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
            return 3*x**2-4*x+5

        print("=== Testing function f and numerical derivatives ===")
        # Test the function
        print(f"f(2) = {f(2)}")  # Should print 5

        # Visualize the function
        xs = np.arange(-10, 10, .5)
        ys = f(xs)
        plt.plot(xs, ys)
        # plt.show()  # Uncomment to display plot

        # Test numerical differentiation
        h = 0.000001
        x = 2/3

        k = (f(x+h) - f(x)) / h
        print(f"\nNumerical derivative at x={x}: {k}")  # Should print approximately 0

        # More complex derivative test
        a = 2.0
        b = -3.0
        c = 10.0
        d1 = a*b + c
        c += h
        d2 = a*b + c
        d = (d2 - d1) / h
        print(f"d1 = {d1}")  # Should print 4.0
        print(f"d2 = {d2}")
        print(f"Derivative w.r.t c: {d}")  # Should print approximately 1.0
    except ImportError:
        print("=== Skipping numpy/matplotlib tests (packages not installed) ===")

    print("\n=== Testing Value class operations ===")
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    d = a*b + c
    print(f"a + b = {a+b}")  # Should print Value(data=-1.0)
    print(f"a * b = {a*b}")  # Should print Value(data=-6.0)
    print(f"d = a*b + c = {d}")  # Should print Value(data=4.0)
    print(f"d._prev = {d._prev}")
    print(f"d._op = {d._op}")

    print("\n=== Testing Backward Propagation ===")
    # Reset gradients
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)

    # Computation: d = a*b + c = 2.0*(-3.0) + 10.0 = -6.0 + 10.0 = 4.0
    d = a*b + c

    print(f"Forward pass: d = {d.data}")  # Should be 4.0

    # Compute gradients
    d.backward()

    print(f"d.grad = {d.grad}")  # Should be 1.0 (output gradient)
    print(f"a.grad = {a.grad}")  # Should be -3.0 (derivative of d w.r.t a = b)
    print(f"b.grad = {b.grad}")  # Should be 2.0 (derivative of d w.r.t b = a)
    print(f"c.grad = {c.grad}")  # Should be 1.0 (derivative of d w.r.t c = 1)