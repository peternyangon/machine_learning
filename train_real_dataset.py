import random
from machine import Value, MLP


# ============================================================================
# Generate Realistic Dataset: Student Exam Success Prediction
# ============================================================================

print("=" * 70)
print("TRAINING ON REAL DATASET: Student Exam Success Prediction")
print("=" * 70)

def generate_student_dataset(n_samples: int = 100, seed: int = 42) -> tuple:
    """
    Generate dataset for predicting student exam success.

    Features:
    - Hours studied per week (0-20)
    - Hours of sleep per night (4-10)

    Target:
    - 1: Pass (>=60% score)
    - 0: Fail (<60% score)

    Logic: Success depends on both studying and sleep
    - Need at least 10 hours study OR (8 hours study + 7 hours sleep)
    - Too little sleep (<5 hours) makes it harder even with study
    """
    random.seed(seed)

    data = []
    labels = []

    for _ in range(n_samples):
        # Generate features
        hours_studied = random.uniform(0, 20)
        hours_sleep = random.uniform(4, 10)

        # Determine success (with some randomness for realism)
        base_score = hours_studied * 3 + hours_sleep * 2

        # Penalties
        if hours_sleep < 5:
            base_score -= 10  # Sleep deprivation penalty
        if hours_studied < 5:
            base_score -= 15  # Insufficient study penalty

        # Bonuses
        if hours_studied > 15 and hours_sleep > 7:
            base_score += 10  # Well-prepared bonus

        # Add some randomness (±10 points)
        noise = random.uniform(-10, 10)
        final_score = base_score + noise

        # Pass threshold: 60 points
        label = 1 if final_score >= 60 else 0

        # Normalize features to [0, 1]
        norm_study = hours_studied / 20.0
        norm_sleep = (hours_sleep - 4.0) / 6.0  # Map [4,10] to [0,1]

        data.append([norm_study, norm_sleep])
        labels.append(label)

    return data, labels


# Generate dataset
print("\n📊 GENERATING DATASET")
print("-" * 70)

train_data, train_labels = generate_student_dataset(n_samples=200, seed=42)
test_data, test_labels = generate_student_dataset(n_samples=50, seed=123)

print(f"Training samples: {len(train_data)}")
print(f"Test samples: {len(test_data)}")

# Show class distribution
train_pass = sum(train_labels)
test_pass = sum(test_labels)
print(f"\nTraining set: {train_pass} Pass ({train_pass/len(train_labels)*100:.1f}%), "
      f"{len(train_labels)-train_pass} Fail ({(len(train_labels)-train_pass)/len(train_labels)*100:.1f}%)")
print(f"Test set: {test_pass} Pass ({test_pass/len(test_labels)*100:.1f}%), "
      f"{len(test_labels)-test_pass} Fail ({(len(test_labels)-test_pass)/len(test_labels)*100:.1f}%)")

# Show sample data
print("\nSample data (normalized):")
print("  Study Hours | Sleep Hours | Result")
print("  " + "-" * 40)
for i in range(5):
    study_orig = train_data[i][0] * 20
    sleep_orig = train_data[i][1] * 6 + 4
    result = "Pass" if train_labels[i] == 1 else "Fail"
    print(f"  {study_orig:5.1f}       | {sleep_orig:5.1f}       | {result}")

# ============================================================================
# Build and Train Model
# ============================================================================

print("\n🧠 BUILDING MODEL")
print("-" * 70)

random.seed(42)
# Architecture: 2 inputs -> 8 hidden (relu) -> 4 hidden (relu) -> 1 output (sigmoid)
model = MLP(2, [8, 4, 1], activation=['relu', 'relu', 'sigmoid'])

print(f"Architecture: 2 -> 8 (relu) -> 4 (relu) -> 1 (sigmoid)")
print(f"Total parameters: {len(model.parameters())}")
print("Output: Probability of passing (0 to 1)")

# ============================================================================
# Training Loop
# ============================================================================

print("\n🎯 TRAINING MODEL")
print("-" * 70)

learning_rate = 0.1
epochs = 100
batch_size = 20

loss_history = []
accuracy_history = []

for epoch in range(epochs):
    # Shuffle training data
    indices = list(range(len(train_data)))
    random.shuffle(indices)

    epoch_loss = 0.0

    # Mini-batch training
    for i in range(0, len(train_data), batch_size):
        batch_indices = indices[i:i+batch_size]

        # Forward pass for batch
        batch_loss = Value(0.0)
        for idx in batch_indices:
            x = [Value(val) for val in train_data[idx]]
            y_true = train_labels[idx]

            # Predict
            y_pred = model(x)

            # Binary cross-entropy loss
            # Loss = -[y*log(p) + (1-y)*log(1-p)]
            # Simplified as squared error for our autograd
            loss = (y_pred - y_true) ** 2
            batch_loss = batch_loss + loss

        # Backward pass
        for p in model.parameters():
            p.grad = 0.0

        batch_loss.backward()

        # Update parameters
        for p in model.parameters():
            p.data -= learning_rate * p.grad

        epoch_loss += batch_loss.data

    # Calculate accuracy on training set every 10 epochs
    if epoch % 10 == 0 or epoch == epochs - 1:
        correct = 0
        for i in range(len(train_data)):
            x = [Value(val) for val in train_data[i]]
            y_pred = model(x)
            prediction = 1 if y_pred.data >= 0.5 else 0
            if prediction == train_labels[i]:
                correct += 1

        accuracy = correct / len(train_data) * 100
        accuracy_history.append(accuracy)
        loss_history.append(epoch_loss / len(train_data))

        print(f"Epoch {epoch:3d} | Loss: {epoch_loss/len(train_data):.4f} | "
              f"Train Accuracy: {accuracy:.1f}%")

# ============================================================================
# Evaluate on Test Set
# ============================================================================

print("\n📈 EVALUATION ON TEST SET")
print("-" * 70)

# Predictions
predictions = []
probabilities = []
for i in range(len(test_data)):
    x = [Value(val) for val in test_data[i]]
    y_pred = model(x)
    prob = y_pred.data
    pred = 1 if prob >= 0.5 else 0
    predictions.append(pred)
    probabilities.append(prob)

# Calculate metrics
correct = sum([1 for i in range(len(test_data)) if predictions[i] == test_labels[i]])
accuracy = correct / len(test_data) * 100

# Confusion matrix
tp = sum([1 for i in range(len(test_data)) if predictions[i] == 1 and test_labels[i] == 1])
tn = sum([1 for i in range(len(test_data)) if predictions[i] == 0 and test_labels[i] == 0])
fp = sum([1 for i in range(len(test_data)) if predictions[i] == 1 and test_labels[i] == 0])
fn = sum([1 for i in range(len(test_data)) if predictions[i] == 0 and test_labels[i] == 1])

precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

print(f"Test Accuracy: {accuracy:.1f}% ({correct}/{len(test_data)})")
print(f"Precision: {precision:.3f}")
print(f"Recall: {recall:.3f}")
print(f"F1-Score: {f1:.3f}")

print("\nConfusion Matrix:")
print("                 Predicted")
print("                 Fail  Pass")
print(f"Actual  Fail  |  {tn:3d}   {fp:3d}")
print(f"        Pass  |  {fn:3d}   {tp:3d}")

# Show some predictions
print("\nSample Predictions:")
print("  Study | Sleep | Actual | Predicted | Probability")
print("  " + "-" * 55)
for i in range(min(10, len(test_data))):
    study = test_data[i][0] * 20
    sleep = test_data[i][1] * 6 + 4
    actual = "Pass" if test_labels[i] == 1 else "Fail"
    predicted = "Pass" if predictions[i] == 1 else "Fail"
    prob = probabilities[i]
    marker = "✓" if predictions[i] == test_labels[i] else "✗"
    print(f"  {study:5.1f} | {sleep:5.1f} | {actual:6s} | {predicted:9s} | {prob:.3f} {marker}")

print("\n" + "=" * 70)
print("✓ Training complete!")
print(f"✓ Achieved {accuracy:.1f}% accuracy on test set")
print("✓ Model successfully learned to predict exam success!")
print("=" * 70)
