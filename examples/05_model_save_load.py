"""
Example 5: Model Save and Load
===============================
Demonstrate model persistence - saving trained models and loading them later.

This is crucial for:
- Saving trained models for production use
- Resuming training later
- Sharing models with others
- Version control of model weights

This demonstrates:
- Training a model
- Saving model architecture and weights to JSON
- Loading the model back
- Verifying loaded model produces same predictions
"""

import sys
sys.path.append('..')

from machine import MLP, Value, Adam, mean_squared_error
import os

print("=" * 70)
print("EXAMPLE 5: MODEL SAVE AND LOAD")
print("=" * 70)

# 1. Train a model
print("\n" + "-" * 70)
print("STEP 1: TRAIN A MODEL")
print("-" * 70)

# Training data (simple pattern: y = 2*x1 + x2)
X_train = [
    [1.0, 2.0],
    [2.0, 3.0],
    [3.0, 1.0],
    [0.5, 1.5],
]
y_train = [4.0, 7.0, 7.0, 2.5]  # y = 2*x1 + x2

print(f"\n✓ Training data: {len(X_train)} samples")
print("  Pattern: y = 2*x1 + x2")

# Create and train model
model = MLP(2, [8, 1], activation='tanh')
optimizer = Adam(model.parameters(), lr=0.01)

print(f"✓ Model created: 2 → 8 → 1")
print(f"  Total parameters: {len(model.parameters())}")

print("\nTraining for 100 epochs...")
for epoch in range(100):
    epoch_loss = 0.0

    for x, y_true in zip(X_train, y_train):
        x_val = [Value(xi) for xi in x]
        y_pred = model(x_val)
        loss = mean_squared_error(y_pred, y_true)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.data

    if epoch % 20 == 0:
        avg_loss = epoch_loss / len(X_train)
        print(f"  Epoch {epoch:3d} | Loss: {avg_loss:.6f}")

print("\n✓ Training complete!")

# 2. Test original model
print("\n" + "-" * 70)
print("STEP 2: TEST ORIGINAL MODEL")
print("-" * 70)

print("\nOriginal model predictions:")
original_predictions = []
for x, y_true in zip(X_train, y_train):
    x_val = [Value(xi) for xi in x]
    y_pred = model(x_val)
    original_predictions.append(y_pred.data)
    error = abs(y_pred.data - y_true)
    print(f"  Input: {x} → Predicted: {y_pred.data:.4f} | True: {y_true:.4f} | Error: {error:.4f}")

# 3. Save the model
print("\n" + "-" * 70)
print("STEP 3: SAVE MODEL TO FILE")
print("-" * 70)

model_path = "trained_model.json"
model.save(model_path)

# Check file was created
file_size = os.path.getsize(model_path)
print(f"\n✓ Model saved successfully!")
print(f"  File: {model_path}")
print(f"  Size: {file_size} bytes")
print(f"  Format: JSON (human-readable)")

# Peek at saved content
print("\n  Saved structure:")
import json
with open(model_path, 'r') as f:
    saved_data = json.load(f)
    print(f"    - Architecture: {saved_data['architecture']}")
    print(f"    - Number of parameters: {len(saved_data['parameters'])}")

# 4. Load the model
print("\n" + "-" * 70)
print("STEP 4: LOAD MODEL FROM FILE")
print("-" * 70)

print(f"\nLoading model from {model_path}...")
loaded_model = MLP.load(model_path)

print("✓ Model loaded successfully!")

# 5. Test loaded model
print("\n" + "-" * 70)
print("STEP 5: VERIFY LOADED MODEL")
print("-" * 70)

print("\nLoaded model predictions:")
all_match = True
for i, (x, y_true) in enumerate(zip(X_train, y_train)):
    x_val = [Value(xi) for xi in x]
    y_pred = loaded_model(x_val)

    # Compare with original
    original_pred = original_predictions[i]
    difference = abs(y_pred.data - original_pred)
    match = "✓ MATCH" if difference < 1e-10 else "✗ DIFFER"

    if difference >= 1e-10:
        all_match = False

    print(f"  Input: {x}")
    print(f"    Original: {original_pred:.6f}")
    print(f"    Loaded:   {y_pred.data:.6f}")
    print(f"    {match} (diff: {difference:.2e})")
    print()

if all_match:
    print("✓ SUCCESS: Loaded model produces IDENTICAL predictions!")
else:
    print("✗ WARNING: Predictions differ (this shouldn't happen)")

# 6. Continue training loaded model
print("\n" + "-" * 70)
print("STEP 6: CONTINUE TRAINING (OPTIONAL)")
print("-" * 70)

print("\nYou can continue training a loaded model:")
print("This is useful for:")
print("  - Fine-tuning on new data")
print("  - Resuming interrupted training")
print("  - Transfer learning")

# Continue training for 20 more epochs
optimizer_new = Adam(loaded_model.parameters(), lr=0.005)  # Lower learning rate

print("\nTraining loaded model for 20 more epochs...")
for epoch in range(20):
    epoch_loss = 0.0

    for x, y_true in zip(X_train, y_train):
        x_val = [Value(xi) for xi in x]
        y_pred = loaded_model(x_val)
        loss = mean_squared_error(y_pred, y_true)

        optimizer_new.zero_grad()
        loss.backward()
        optimizer_new.step()

        epoch_loss += loss.data

    if epoch % 5 == 0:
        avg_loss = epoch_loss / len(X_train)
        print(f"  Epoch {epoch:3d} | Loss: {avg_loss:.6f}")

print("\n✓ Additional training complete!")

# 7. Clean up
print("\n" + "-" * 70)
print("CLEANUP")
print("-" * 70)

os.remove(model_path)
print(f"✓ Removed temporary file: {model_path}")

# 8. Key insights
print("\n" + "=" * 70)
print("KEY INSIGHTS")
print("=" * 70)
print("""
1. Model Persistence
   ✓ Saved model includes both architecture AND weights
   ✓ JSON format is human-readable and portable
   ✓ Can reload model for inference without retraining

2. What Gets Saved
   - Architecture: Input size, layer sizes, activations
   - Parameters: All weights and biases (as numbers)
   - Format: JSON dictionary with 'architecture' and 'parameters'

3. What Doesn't Get Saved
   ✗ Optimizer state (momentum, Adam's moving averages)
   ✗ Training history (loss values, etc.)
   ✗ Gradients (those are temporary anyway)

4. Use Cases
   📌 Production: Train once, deploy saved model
   📌 Experimentation: Save best model during training
   📌 Sharing: Send model file to collaborators
   📌 Checkpointing: Save periodically during long training

5. Best Practices
   - Save after training completes successfully
   - Include metadata (date, accuracy, etc.) in filename
   - Version your models (model_v1.json, model_v2.json)
   - Test loaded model before deploying to production

Example workflow:
    # Train
    model = MLP(2, [16, 16, 1])
    # ... train model ...
    model.save('model_final.json')

    # Later, in production
    model = MLP.load('model_final.json')
    prediction = model([Value(x1), Value(x2)])
""")
