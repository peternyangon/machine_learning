# Contributing to Machine.py

Thank you for your interest in contributing to machine.py! This document provides guidelines and instructions for contributing.

## 🎯 Project Goals

Machine.py is an **educational** deep learning framework designed to:
- Help people understand how neural networks work
- Demonstrate automatic differentiation from scratch
- Provide clean, readable code for learning
- Maintain simplicity over performance

**Code quality priorities:**
1. **Clarity** - Code should be easy to understand
2. **Educational value** - Comments explain WHY, not just WHAT
3. **Correctness** - Must work as documented
4. **Simplicity** - Avoid unnecessary complexity

## 🚀 Getting Started

### Prerequisites
- Python 3.10 or higher
- Git for version control
- Basic understanding of neural networks

### Setting Up Development Environment

```bash
# Clone the repository
git clone https://github.com/yourusername/machine-py.git
cd machine-py

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e .

# Install development dependencies
pip install -e ".[dev]"

# Run tests to verify setup
python3 -m pytest
```

## 📝 How to Contribute

### Types of Contributions

We welcome:
- 🐛 Bug fixes
- 📚 Documentation improvements
- ✨ New examples
- 🧪 Additional tests
- 🎓 Educational content
- 🎨 Code quality improvements

### Not Currently Accepting

To maintain simplicity, we're **not** accepting:
- Performance optimizations that sacrifice readability
- Heavy dependencies (keep it pure Python)
- Production-scale features (batching, GPU, etc.)
- Complex architectures (CNNs, RNNs, Transformers)

## 🔄 Contribution Workflow

### 1. Find or Create an Issue

- Check [existing issues](https://github.com/yourusername/machine-py/issues)
- Create a new issue if needed
- Discuss your proposed changes before coding

### 2. Fork and Branch

```bash
# Fork the repo on GitHub, then:
git clone https://github.com/YOUR-USERNAME/machine-py.git
cd machine-py

# Create a feature branch
git checkout -b feature/your-feature-name
```

### 3. Make Your Changes

Follow these guidelines:
- **Code Style**: Follow PEP 8
- **Type Hints**: Add type annotations
- **Comments**: Explain complex logic
- **Tests**: Add tests for new features
- **Documentation**: Update README/docs as needed

### 4. Test Your Changes

```bash
# Run all tests
python3 -m pytest

# Run specific test file
python3 test_backprop.py

# Check code formatting
black --check machine.py

# Run linter
flake8 machine.py
```

### 5. Commit and Push

```bash
# Stage changes
git add .

# Commit with descriptive message
git commit -m "Add: brief description of changes

- Detailed change 1
- Detailed change 2
- Fixes #123"

# Push to your fork
git push origin feature/your-feature-name
```

### 6. Create Pull Request

- Go to your fork on GitHub
- Click "New Pull Request"
- Fill out the PR template
- Link related issues

## 📋 Code Style Guidelines

### Python Style

```python
# ✅ Good: Clear, commented, type-hinted
def backward(self) -> None:
    """Compute gradients via reverse-mode autodiff."""
    # Build topological order of computation graph
    topo: list['Value'] = []
    visited: Set['Value'] = set()

    def build_topo(v: 'Value') -> None:
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build_topo(child)
            topo.append(v)

    build_topo(self)
    self.grad = 1.0

    # Apply chain rule in reverse order
    for node in reversed(topo):
        node._backward()

# ❌ Bad: Unclear, no types, no comments
def backward(self):
    topo = []
    visited = set()
    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build_topo(child)
            topo.append(v)
    build_topo(self)
    self.grad = 1.0
    for node in reversed(topo):
        node._backward()
```

### Documentation Style

```python
# ✅ Good: Comprehensive docstring
def binary_cross_entropy(y_pred: Value, y_true: float) -> Value:
    """Binary cross-entropy loss for binary classification.

    Formula: -[y*log(p) + (1-y)*log(1-p)]

    Args:
        y_pred: Predicted probability (should be between 0 and 1)
        y_true: True label (0 or 1)

    Returns:
        Binary cross-entropy loss value

    Note: Uses epsilon for numerical stability

    Example:
        >>> y_pred = Value(0.8)
        >>> loss = binary_cross_entropy(y_pred, 1.0)
    """
    # Implementation...

# ❌ Bad: No docstring
def binary_cross_entropy(y_pred, y_true):
    # Implementation...
```

## 🧪 Testing Guidelines

### Writing Tests

```python
# ✅ Good: Clear test with assertions
def test_value_addition():
    """Test that Value addition works correctly."""
    a = Value(2.0)
    b = Value(3.0)
    c = a + b

    assert c.data == 5.0

    c.backward()
    assert a.grad == 1.0
    assert b.grad == 1.0

# Add test for edge cases
def test_value_addition_zero():
    """Test addition with zero."""
    a = Value(5.0)
    b = Value(0.0)
    c = a + b

    assert c.data == 5.0
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=machine --cov-report=html

# Run specific test
pytest test_backprop.py::test_value_addition
```

## 📚 Documentation Guidelines

### When to Update Documentation

Update docs when you:
- Add new features or classes
- Change existing behavior
- Fix bugs that users might encounter
- Add new examples

### Documentation Locations

- `README.md` - Main documentation, API reference
- `examples/README.md` - Examples guide
- `CHANGELOG.md` - Version history
- Inline comments - Complex code sections
- Docstrings - All public classes and methods

## ✨ Adding New Examples

Examples should:
1. Solve a real problem
2. Be heavily commented
3. Include "Key Insights" section
4. Have clear output
5. Run without errors

```python
"""
Example: Your Example Title
============================
Brief description of what this example demonstrates.

This demonstrates:
- Concept 1
- Concept 2
- Concept 3
"""

import sys
sys.path.append('..')

from machine import MLP, Value, Adam

# Clear section headers
print("=" * 60)
print("EXAMPLE: YOUR TITLE")
print("=" * 60)

# 1. Setup (with comments)
print("\n✓ Step 1: Description")
# ... code ...

# 2. Training
print("\n" + "-" * 60)
print("TRAINING")
print("-" * 60)
# ... code ...

# 3. Results
print("\n" + "-" * 60)
print("RESULTS")
print("-" * 60)
# ... code ...

# 4. Key insights
print("\n" + "=" * 60)
print("KEY INSIGHTS")
print("=" * 60)
print("""
1. Insight 1
   - Detail

2. Insight 2
   - Detail
""")
```

## 🐛 Reporting Bugs

### Before Reporting

1. Check if it's already reported
2. Verify it's reproducible
3. Test with latest version

### Bug Report Template

```markdown
**Description**
Clear description of the bug

**To Reproduce**
```python
# Minimal code to reproduce
from machine import Value
a = Value(1.0)
# ... steps to reproduce
```

**Expected Behavior**
What should happen

**Actual Behavior**
What actually happens

**Environment**
- Python version: 3.10
- OS: macOS / Linux / Windows
- Machine.py version: 1.0.0
```

## 💡 Suggesting Features

### Feature Request Template

```markdown
**Problem**
What problem does this solve?

**Proposed Solution**
How should it work?

**Educational Value**
How does this help learning?

**Alternatives Considered**
Other approaches you considered

**Example Usage**
```python
# How would users use this?
```
```

## 🎨 Code Review Process

Pull requests will be reviewed for:
1. **Correctness** - Does it work as intended?
2. **Clarity** - Is the code easy to understand?
3. **Tests** - Are there adequate tests?
4. **Documentation** - Is it documented?
5. **Style** - Does it follow guidelines?

### Review Timeline

- Initial response: Within 3 days
- Full review: Within 1 week
- Revisions: As needed

## 📜 Commit Message Guidelines

Use conventional commits format:

```
type(scope): brief description

Detailed explanation if needed.

- Change 1
- Change 2

Fixes #123
```

**Types:**
- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation
- `test:` Tests
- `refactor:` Code refactoring
- `style:` Code style/formatting
- `chore:` Build/tooling changes

**Examples:**
```
feat(optimizer): add RMSprop optimizer

- Implement RMSprop algorithm
- Add tests for RMSprop
- Update documentation

Closes #45

---

fix(value): correct gradient computation for division

Division gradient was incorrectly computed. Now uses
proper derivative formula: d/dx(a/x) = -a/x²

Fixes #67

---

docs(examples): add convolutional network example

New example demonstrates how to build CNNs using
the Value class as primitives.
```

## 🏆 Recognition

Contributors will be:
- Listed in CONTRIBUTORS.md
- Credited in release notes
- Acknowledged in documentation

## 📞 Getting Help

- **Questions**: Open a discussion on GitHub
- **Issues**: Create an issue
- **Chat**: Join our community (link)

## 📄 License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

**Thank you for contributing to machine.py!** 🎓

Your efforts help make deep learning education accessible to everyone.
