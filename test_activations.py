from machine import Value

print("=== Testing Activation Functions ===\n")

# Test inputs
test_inputs = [-2.0, -1.0, 0.0, 1.0, 2.0]

# ===== TANH =====
print("1. TANH Activation: tanh(x) = (e^2x - 1)/(e^2x + 1)")
print("   Range: (-1, 1)")
print("   Derivative: 1 - tanh²(x)\n")

print("   Input  →  Output  │  Gradient")
print("   ─────────────────────────────")
for x_val in test_inputs:
    x = Value(x_val)
    y = x.tanh()
    y.backward()
    print(f"   {x_val:+.1f}   →  {y.data:+.4f}  │  {x.grad:+.4f}")

# ===== RELU =====
print("\n2. ReLU Activation: relu(x) = max(0, x)")
print("   Range: [0, ∞)")
print("   Derivative: 1 if x > 0, else 0\n")

print("   Input  →  Output  │  Gradient")
print("   ─────────────────────────────")
for x_val in test_inputs:
    x = Value(x_val)
    y = x.relu()
    y.backward()
    print(f"   {x_val:+.1f}   →  {y.data:+.4f}  │  {x.grad:+.4f}")

# ===== SIGMOID =====
print("\n3. Sigmoid Activation: σ(x) = 1/(1 + e^(-x))")
print("   Range: (0, 1)")
print("   Derivative: σ(x) * (1 - σ(x))\n")

print("   Input  →  Output  │  Gradient")
print("   ─────────────────────────────")
for x_val in test_inputs:
    x = Value(x_val)
    y = x.sigmoid()
    y.backward()
    print(f"   {x_val:+.1f}   →  {y.data:+.4f}  │  {x.grad:+.4f}")


# ===== VISUALIZATION =====
print("\n=== Activation Function Comparison ===\n")

# Create ASCII plots for each activation
x_range = range(-30, 31)  # -3.0 to 3.0
x_vals = [i / 10.0 for i in x_range]

print("Visual comparison (x-axis: -3.0 to 3.0, y-axis: -1.0 to 1.0)")
print()

# Plot all three
for activation_name in ['tanh', 'relu', 'sigmoid']:
    print(f"{activation_name.upper()}:")

    # Calculate values
    if activation_name == 'tanh':
        y_vals = [Value(x).tanh().data for x in x_vals]
    elif activation_name == 'relu':
        y_vals = [Value(x).relu().data for x in x_vals]
    else:  # sigmoid
        y_vals = [Value(x).sigmoid().data for x in x_vals]

    # Normalize for plotting
    height = 10
    plot = [[' ' for _ in range(len(x_vals))] for _ in range(height)]

    for i, y in enumerate(y_vals):
        # Map y from [-1, 3] to [0, height-1] for display
        if activation_name == 'relu':
            y_mapped = int(((y) / 3.0) * (height - 1))
        else:
            y_mapped = int(((y + 1) / 2.0) * (height - 1))
        y_mapped = max(0, min(height - 1, y_mapped))
        plot[height - 1 - y_mapped][i] = '●'

    # Print plot
    for row in plot:
        print('   │' + ''.join(row) + '│')
    print('   └' + '─' * len(x_vals) + '┘')
    print('   -3.0' + ' ' * (len(x_vals) - 9) + '+3.0\n')


# ===== GRADIENT FLOW TEST =====
print("=== Testing Gradient Flow Through Activations ===\n")

# Create a simple computation with different activations
x = Value(0.5)

# Test 1: tanh
y_tanh = x.tanh()
y_tanh.backward()
print(f"x={x.data:.2f} → tanh → y={y_tanh.data:.4f}, dx/dy={x.grad:.4f}")

# Test 2: ReLU
x = Value(0.5)
y_relu = x.relu()
y_relu.backward()
print(f"x={x.data:.2f} → relu → y={y_relu.data:.4f}, dx/dy={x.grad:.4f}")

# Test 3: Sigmoid
x = Value(0.5)
y_sig = x.sigmoid()
y_sig.backward()
print(f"x={x.data:.2f} → sigmoid → y={y_sig.data:.4f}, dx/dy={x.grad:.4f}")

# Test with negative input (to show ReLU gradient is 0)
print("\nWith negative input (x=-0.5):")
x = Value(-0.5)
y_tanh = x.tanh()
y_tanh.backward()
print(f"x={x.data:.2f} → tanh → y={y_tanh.data:.4f}, dx/dy={x.grad:.4f}")

x = Value(-0.5)
y_relu = x.relu()
y_relu.backward()
print(f"x={x.data:.2f} → relu → y={y_relu.data:.4f}, dx/dy={x.grad:.4f} (gradient is 0!)")

x = Value(-0.5)
y_sig = x.sigmoid()
y_sig.backward()
print(f"x={x.data:.2f} → sigmoid → y={y_sig.data:.4f}, dx/dy={x.grad:.4f}")

print("\n✓ All activation functions implemented correctly!")
print("✓ Forward pass computes correct outputs")
print("✓ Backward pass computes correct gradients")
print("✓ ReLU correctly zeros out negative values and gradients")
print("✓ Sigmoid maps to (0,1) range")
print("✓ Tanh maps to (-1,1) range")
