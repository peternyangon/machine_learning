# Installation Guide

This guide covers different ways to install and use machine.py.

## 📦 Installation Methods

### Method 1: From Source (Development)

**Best for:** Contributors, learning the code

```bash
# Clone the repository
git clone https://github.com/yourusername/machine-py.git
cd machine-py

# Install in editable mode
pip install -e .

# Install with development tools
pip install -e ".[dev]"

# Install with visualization support
pip install -e ".[viz]"
```

### Method 2: From PyPI (Once Published)

**Best for:** End users, quick setup

```bash
# Install latest stable version
pip install machine-learning-py

# Install with visualization support (numpy, matplotlib)
pip install machine-learning-py[viz]

# Install with development tools
pip install machine-learning-py[dev]
```

### Method 3: Direct File Usage

**Best for:** Quick testing, single-file usage

```bash
# Download just the machine.py file
wget https://raw.githubusercontent.com/yourusername/machine-py/main/machine.py

# Use in your script
python3 your_script.py
```

## 🔧 Verifying Installation

### Quick Test

```python
# Test basic import
python3 -c "from machine import Value, MLP; print('✓ Installation successful!')"
```

### Comprehensive Test

```python
from machine import Value, MLP, Adam

# Test Value operations
a = Value(2.0)
b = Value(3.0)
c = a * b + Value(10.0)
c.backward()

print(f"✓ Value class working: {c.data}")
print(f"✓ Gradients working: a.grad={a.grad}, b.grad={b.grad}")

# Test MLP
model = MLP(2, [4, 1])
params = model.parameters()
print(f"✓ MLP working: {len(params)} parameters")

# Test optimizer
optimizer = Adam(params, lr=0.01)
print(f"✓ Optimizer working")

print("\n✅ All components verified!")
```

Expected output:
```
✓ Value class working: 16.0
✓ Gradients working: a.grad=3.0, b.grad=2.0
✓ MLP working: 17 parameters
✓ Optimizer working

✅ All components verified!
```

## 📋 Requirements

### Minimum Requirements

- **Python:** 3.10 or higher
- **Dependencies:** None (pure Python!)

### Optional Requirements

For examples and visualization:
```bash
pip install numpy matplotlib
```

For development:
```bash
pip install pytest pytest-cov black flake8 mypy
```

## 🎓 Running Examples

After installation:

```bash
# Navigate to examples directory
cd examples

# Run an example
python3 01_xor_problem.py

# Run all examples
for ex in *.py; do python3 "$ex"; done
```

## 🧪 Running Tests

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=machine --cov-report=html

# Run specific test file
python3 test_backprop.py
```

## 🐛 Troubleshooting

### Issue: Import Error

```
ModuleNotFoundError: No module named 'machine'
```

**Solution:**
```bash
# Make sure you're in the right directory
cd /path/to/machine-py

# Reinstall
pip install -e .
```

### Issue: Python Version

```
ERROR: Python 3.10 or later is required
```

**Solution:**
```bash
# Check Python version
python3 --version

# Install Python 3.10+ if needed
# On Ubuntu/Debian:
sudo apt install python3.10

# On macOS (using Homebrew):
brew install python@3.10
```

### Issue: Permission Denied

```
ERROR: Could not install packages due to an OSError
```

**Solution:**
```bash
# Install in user space
pip install --user -e .

# Or use virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate
pip install -e .
```

## 🔄 Updating

### From Source

```bash
cd machine-py
git pull origin main
pip install -e . --upgrade
```

### From PyPI

```bash
pip install --upgrade machine-learning-py
```

## 🗑️ Uninstalling

```bash
# Uninstall package
pip uninstall machine-learning-py

# If installed from source
cd machine-py
pip uninstall -e .
```

## 🌐 Virtual Environment (Recommended)

### Why Use Virtual Environments?

- Isolate project dependencies
- Avoid version conflicts
- Clean project setup

### Setting Up

```bash
# Create virtual environment
python3 -m venv machine-env

# Activate it
# On Linux/macOS:
source machine-env/bin/activate

# On Windows:
machine-env\Scripts\activate

# Install machine.py
pip install -e .

# Deactivate when done
deactivate
```

## 📦 Building Distribution Packages

For maintainers:

```bash
# Install build tools
pip install build twine

# Build distribution
python3 -m build

# Check distribution
twine check dist/*

# Upload to PyPI (requires credentials)
twine upload dist/*
```

## 🎯 Quick Start After Installation

### 1. Import and Test

```python
from machine import Value

# Create values
a = Value(3.0)
b = Value(4.0)

# Compute
c = a**2 + b**2
c.backward()

print(f"c = {c.data}")  # 25.0
print(f"dc/da = {a.grad}")  # 6.0
print(f"dc/db = {b.grad}")  # 8.0
```

### 2. Train a Simple Model

```python
from machine import MLP, Value, Adam, mean_squared_error

# Create model
model = MLP(2, [8, 1])
optimizer = Adam(model.parameters(), lr=0.01)

# Training data
X = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 1, 1, 0]  # XOR

# Train
for epoch in range(100):
    for x_data, y_true in zip(X, y):
        x = [Value(xi) for xi in x_data]
        y_pred = model(x)
        loss = mean_squared_error(y_pred, y_true)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### 3. Explore Examples

```bash
cd examples
python3 01_xor_problem.py
```

## 📚 Next Steps

1. Read the [README.md](README.md) for full documentation
2. Try the [examples](examples/README.md)
3. Check out [CONTRIBUTING.md](CONTRIBUTING.md) if you want to contribute
4. Report issues on [GitHub Issues](https://github.com/yourusername/machine-py/issues)

---

**Need Help?**
- 📖 Documentation: [README.md](README.md)
- 💬 Discussions: [GitHub Discussions](https://github.com/yourusername/machine-py/discussions)
- 🐛 Bug Reports: [GitHub Issues](https://github.com/yourusername/machine-py/issues)
