# Examples Directory

This directory contains practical, runnable examples demonstrating the machine.py library's capabilities.

## 📚 Example Scripts

### 1. XOR Problem (`01_xor_problem.py`)
**Difficulty:** Beginner
**Concepts:** Basic neural network training, non-linear classification

The classic XOR problem - demonstrates that neural networks can learn patterns that aren't linearly separable. Perfect introduction to:
- Creating a simple MLP
- Training with mean squared error
- Understanding non-linearity

**What you'll learn:**
- Why a single neuron can't solve XOR
- How hidden layers add non-linearity
- Basic training loop structure

```bash
python3 01_xor_problem.py
```

**Expected output:**
```
Epoch   0 | Loss: 0.523421
Epoch  90 | Loss: 0.004123
Accuracy: 100% (4/4 correct)
```

---

### 2. Binary Classification (`02_binary_classification.py`)
**Difficulty:** Beginner
**Concepts:** Classification, train/test split, binary cross-entropy

Classify points as inside or outside a circle. Demonstrates:
- Binary cross-entropy loss
- Sigmoid activation for probabilities
- Proper train/test evaluation
- Non-linear decision boundaries

**What you'll learn:**
- When to use binary cross-entropy vs MSE
- How sigmoid outputs probabilities
- Evaluating generalization with test set
- Creating non-linear decision boundaries

```bash
python3 02_binary_classification.py
```

**Expected output:**
```
Training: 200 samples (127 inside, 73 outside)
Test Accuracy: 96.0% (48/50 correct)
```

---

### 3. Regression (`03_regression.py`)
**Difficulty:** Beginner
**Concepts:** Continuous value prediction, function approximation

Learn a continuous function (parabola: f(x) = x² - 2x + 1). Demonstrates:
- Mean squared error for regression
- Predicting continuous values
- Function approximation capabilities
- Evaluation metrics (MSE, RMSE, MAE)

**What you'll learn:**
- Difference between classification and regression
- How neural networks approximate functions
- Interpreting regression metrics
- Interpolation capabilities

```bash
python3 03_regression.py
```

**Expected output:**
```
Test Metrics:
  Mean Squared Error (MSE): 0.012456
  Root MSE (RMSE): 0.1116
  Mean Absolute Error (MAE): 0.0891
```

---

### 4. Optimizer Comparison (`04_optimizer_comparison.py`)
**Difficulty:** Intermediate
**Concepts:** Optimization algorithms, convergence analysis

Compare SGD, Momentum, and Adam on the same problem. Demonstrates:
- Different optimization strategies
- Convergence speed differences
- When to use which optimizer
- Learning rate sensitivity

**What you'll learn:**
- How optimizer choice affects training
- Why Adam is usually the best default
- Momentum's smoothing effect
- Learning rate impact on convergence

```bash
python3 04_optimizer_comparison.py
```

**Expected output:**
```
Optimizer       | Final Loss   | Accuracy  | Converged
--------------------------------------------------------------
SGD             | 0.012456     | 100.0%    | ~80 epochs
Momentum        | 0.003421     | 100.0%    | ~50 epochs
Adam            | 0.001234     | 100.0%    | ~30 epochs
```

---

### 5. Model Save and Load (`05_model_save_load.py`)
**Difficulty:** Beginner
**Concepts:** Model persistence, deployment workflow

Save trained models to disk and load them later. Demonstrates:
- Saving model architecture and weights to JSON
- Loading models for inference
- Continuing training from saved checkpoint
- Production deployment workflow

**What you'll learn:**
- How to persist trained models
- What gets saved (and what doesn't)
- Resuming training from checkpoint
- Production deployment patterns

```bash
python3 05_model_save_load.py
```

**Expected output:**
```
✓ Model saved successfully!
  File: trained_model.json
  Size: 1247 bytes

✓ SUCCESS: Loaded model produces IDENTICAL predictions!
```

---

## 🚀 Running the Examples

### Prerequisites
```bash
# Make sure you're in the project root directory
cd /path/to/python/

# No additional dependencies needed!
```

### Run All Examples
```bash
# From the examples directory
cd examples
python3 01_xor_problem.py
python3 02_binary_classification.py
python3 03_regression.py
python3 04_optimizer_comparison.py
python3 05_model_save_load.py
```

### Run from Project Root
```bash
python3 examples/01_xor_problem.py
```

## 📖 Learning Path

**Recommended order for beginners:**

1. **Start here:** `01_xor_problem.py`
   - Simplest example
   - Core concepts: forward pass, backward pass, training loop

2. **Classification:** `02_binary_classification.py`
   - Introduces proper loss function for classification
   - Adds train/test split concept

3. **Regression:** `03_regression.py`
   - Shows continuous value prediction
   - Different loss function (MSE vs BCE)

4. **Optimization:** `04_optimizer_comparison.py`
   - Understand optimizer impact
   - Learn which optimizer to choose

5. **Production:** `05_model_save_load.py`
   - Real-world deployment workflow
   - Model persistence

## 🎯 Quick Reference

| Example | Problem Type | Loss Function | Activation | Difficulty |
|---------|-------------|---------------|------------|------------|
| 01 | Classification | MSE | tanh | ⭐ |
| 02 | Classification | BCE | relu + sigmoid | ⭐ |
| 03 | Regression | MSE | tanh | ⭐ |
| 04 | Classification | MSE | tanh | ⭐⭐ |
| 05 | Any | MSE | tanh | ⭐ |

## 🔍 What Each Example Teaches

### Core Concepts
- **Training Loop Structure** → Examples 1, 2, 3, 5
- **Forward/Backward Pass** → All examples
- **Loss Functions** → Examples 2, 3
- **Activation Functions** → Examples 1, 2, 3

### Practical Skills
- **Model Selection** → Examples 1, 2, 3
- **Hyperparameter Tuning** → Example 4
- **Evaluation** → Examples 2, 3
- **Production Deployment** → Example 5

### Problem Types
- **Binary Classification** → Examples 1, 2
- **Regression** → Example 3
- **Optimization** → Example 4

## 💡 Tips for Learning

1. **Run Examples in Order**
   - Each builds on concepts from previous ones
   - Start with 01, progress to 05

2. **Modify and Experiment**
   - Change network architectures (layer sizes)
   - Try different learning rates
   - Add more hidden layers
   - See what breaks and why!

3. **Understand the Output**
   - Each example explains its output
   - Compare expected vs actual results
   - Read the "Key Insights" sections

4. **Read the Code Comments**
   - Every example is heavily commented
   - Comments explain WHY, not just WHAT
   - Learn the reasoning behind each decision

## 🐛 Troubleshooting

**Import Error:**
```
ModuleNotFoundError: No module named 'machine'
```
**Solution:** Run from examples directory or add `sys.path.append('..')`

**Poor Performance:**
- Try increasing epochs
- Adjust learning rate (lower if diverging, higher if too slow)
- Try different optimizer (usually Adam)

**NaN Loss:**
- Learning rate too high → reduce by 10x
- Check you're calling `optimizer.zero_grad()`

## 📚 Next Steps

After completing these examples:

1. **Read the main README.md**
   - Comprehensive API documentation
   - Training loop anatomy
   - Common mistakes guide

2. **Explore Test Files**
   - More specialized examples in `test_*.py`
   - Advanced features and edge cases

3. **Build Your Own Project**
   - Apply what you learned to your own data
   - Start with a simple problem
   - Gradually increase complexity

4. **Experiment with Architecture**
   - Try different layer sizes
   - Mix different activations
   - Test various optimizers

## 🤝 Contributing Examples

Have a good example to share? Consider adding:
- Clear problem description
- Heavily commented code
- Expected output
- Key insights section
- Appropriate difficulty level

---

**Happy Learning! 🎓**
