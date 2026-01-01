import random
from machine import Value, MLP


# ============================================================================
# Test Model Saving and Loading
# ============================================================================

print("=" * 70)
print("TESTING MODEL SAVE AND LOAD FUNCTIONALITY")
print("=" * 70)

# Step 1: Create and train a model
print("\n📚 STEP 1: Create and Train Model")
print("-" * 70)

random.seed(42)

# Create simple dataset
xs = [
    [2.0, 3.0],
    [3.0, -1.0],
    [0.5, 1.0],
    [1.0, 1.0],
]
ys = [1.0, -1.0, -1.0, 1.0]

# Create model
model = MLP(2, [4, 4, 1], activation=['relu', 'relu', 'tanh'])
print(f"Created model: 2 -> 4 (relu) -> 4 (relu) -> 1 (tanh)")
print(f"Total parameters: {len(model.parameters())}")

# Train for a few epochs
print("\nTraining for 20 epochs...")
for epoch in range(20):
    for i in range(len(xs)):
        x = [Value(v) for v in xs[i]]
        y_pred = model(x)
        loss = (y_pred - ys[i]) ** 2

        for p in model.parameters():
            p.grad = 0.0

        loss.backward()

        for p in model.parameters():
            p.data -= 0.01 * p.grad

# Get predictions from original model
print("\nOriginal model predictions:")
original_predictions = []
for i, x in enumerate(xs):
    x_val = [Value(v) for v in x]
    pred = model(x_val)
    original_predictions.append(pred.data)
    print(f"  Input {x} -> Prediction: {pred.data:.6f} (target: {ys[i]})")


# Step 2: Save the model
print("\n💾 STEP 2: Save Model")
print("-" * 70)

model_path = "student_model.json"
model.save(model_path)


# Step 3: Inspect the saved file
print("\n🔍 STEP 3: Inspect Saved File")
print("-" * 70)

with open(model_path, 'r') as f:
    content = f.read()
    lines = content.split('\n')

print(f"File size: {len(content)} bytes")
print(f"First 20 lines of saved model:\n")
for i, line in enumerate(lines[:20]):
    print(f"  {line}")
if len(lines) > 20:
    print(f"  ... ({len(lines) - 20} more lines)")


# Step 4: Load the model
print("\n📂 STEP 4: Load Model from File")
print("-" * 70)

loaded_model = MLP.load(model_path)


# Step 5: Verify predictions match
print("\n✅ STEP 5: Verify Loaded Model")
print("-" * 70)

print("Loaded model predictions:")
loaded_predictions = []
all_match = True

for i, x in enumerate(xs):
    x_val = [Value(v) for v in x]
    pred = loaded_model(x_val)
    loaded_predictions.append(pred.data)

    # Check if prediction matches
    diff = abs(pred.data - original_predictions[i])
    match = "✓" if diff < 1e-10 else "✗"
    if diff >= 1e-10:
        all_match = False

    print(f"  Input {x} -> Prediction: {pred.data:.6f} {match}")

print("\nComparison:")
print("  Input       | Original  | Loaded    | Difference")
print("  " + "-" * 55)
for i, x in enumerate(xs):
    diff = abs(original_predictions[i] - loaded_predictions[i])
    print(f"  {x}  | {original_predictions[i]:.6f}  | {loaded_predictions[i]:.6f}  | {diff:.2e}")

if all_match:
    print("\n🎉 SUCCESS: All predictions match perfectly!")
else:
    print("\n⚠️  WARNING: Some predictions differ!")


# Step 6: Test with new data
print("\n🧪 STEP 6: Test Both Models on New Data")
print("-" * 70)

test_inputs = [[1.5, 2.5], [-1.0, 0.5]]

print("Testing on new inputs:")
for test_x in test_inputs:
    x_val = [Value(v) for v in test_x]

    # Original model
    orig_pred = model(x_val).data

    # Loaded model
    x_val2 = [Value(v) for v in test_x]
    load_pred = loaded_model(x_val2).data

    diff = abs(orig_pred - load_pred)
    match = "✓" if diff < 1e-10 else "✗"

    print(f"  Input {test_x}:")
    print(f"    Original: {orig_pred:.6f}")
    print(f"    Loaded:   {load_pred:.6f}")
    print(f"    Match: {match}")


print("\n" + "=" * 70)
print("✓ Model saving and loading works correctly!")
print("✓ Saved model file: " + model_path)
print("✓ Predictions are preserved exactly after save/load")
print("=" * 70)
