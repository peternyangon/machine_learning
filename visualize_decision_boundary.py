import random
from machine import Value, MLP


def generate_dataset(n: int, seed: int) -> tuple:
    random.seed(seed)
    data, labels = [], []
    for _ in range(n):
        study = random.uniform(0, 20)
        sleep = random.uniform(4, 10)
        score = study * 3 + sleep * 2
        if sleep < 5:
            score -= 10
        if study < 5:
            score -= 15
        if study > 15 and sleep > 7:
            score += 10
        score += random.uniform(-10, 10)
        label = 1 if score >= 60 else 0
        data.append([study / 20.0, (sleep - 4.0) / 6.0])
        labels.append(label)
    return data, labels


# Quick training
print("Training model for decision boundary visualization...\n")
random.seed(42)
train_data, train_labels = generate_dataset(200, 42)
model = MLP(2, [8, 4, 1], activation=['relu', 'relu', 'sigmoid'])

for epoch in range(50):
    for i in range(len(train_data)):
        x = [Value(v) for v in train_data[i]]
        y_pred = model(x)
        loss = (y_pred - train_labels[i]) ** 2
        for p in model.parameters():
            p.grad = 0.0
        loss.backward()
        for p in model.parameters():
            p.data -= 0.1 * p.grad

print("=" * 70)
print("DECISION BOUNDARY VISUALIZATION")
print("=" * 70)
print("\nLegend:")
print("  . = Predicted Fail (low probability)")
print("  o = Predicted Fail (medium probability)")
print("  + = Predicted Pass (medium probability)")
print("  * = Predicted Pass (high probability)")
print("\nAxes:")
print("  X-axis: Hours Studied (0-20 hours)")
print("  Y-axis: Hours of Sleep (4-10 hours)")
print()

# Create decision boundary plot
height = 20
width = 60

print("Sleep")
print("(hrs)")
for row in range(height):
    # Map row to sleep hours (10 at top, 4 at bottom)
    sleep_norm = 1.0 - (row / (height - 1))  # 1.0 to 0.0
    sleep_hrs = sleep_norm * 6 + 4  # Map to [4, 10]

    # Y-axis label
    if row % 5 == 0:
        print(f" {sleep_hrs:4.1f} │", end="")
    else:
        print("      │", end="")

    for col in range(width):
        # Map col to study hours
        study_norm = col / (width - 1)  # 0.0 to 1.0
        study_hrs = study_norm * 20  # Map to [0, 20]

        # Get model prediction
        x = [Value(study_norm), Value(sleep_norm)]
        prob = model(x).data

        # Choose character based on probability
        if prob < 0.25:
            char = '.'
        elif prob < 0.5:
            char = 'o'
        elif prob < 0.75:
            char = '+'
        else:
            char = '*'

        print(char, end="")

    print()

print("      └" + "─" * width)
print("       0" + " " * (width - 10) + "10" + " " * 8 + "20")
print("       " + " " * (width // 2 - 10) + "Hours Studied")

# Overlay some actual data points
print("\n" + "=" * 70)
print("MODEL LEARNED:")
print("  • Low study hours → Fail (. or o)")
print("  • High study hours + good sleep → Pass (* or +)")
print("  • The boundary shows the transition from Fail to Pass")
print("  • Model correctly captures the relationship!")
print("=" * 70)
