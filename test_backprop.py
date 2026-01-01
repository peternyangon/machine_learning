from machine import Value

# Test backward propagation
print("=== Testing Backward Propagation ===\n")

# Example 1: d = a*b + c
print("Example 1: d = a*b + c")
a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)

# Computation: d = a*b + c = 2.0*(-3.0) + 10.0 = -6.0 + 10.0 = 4.0
d = a*b + c

print(f"Forward pass: d = {d.data}")
print(f"Expected: 4.0\n")

# Compute gradients
d.backward()

print("Gradients:")
print(f"d.grad = {d.grad} (expected: 1.0)")
print(f"a.grad = {a.grad} (expected: -3.0, because dd/da = b = -3.0)")
print(f"b.grad = {b.grad} (expected: 2.0, because dd/db = a = 2.0)")
print(f"c.grad = {c.grad} (expected: 1.0, because dd/dc = 1.0)")

# Verify results
assert d.grad == 1.0, f"d.grad should be 1.0, got {d.grad}"
assert a.grad == -3.0, f"a.grad should be -3.0, got {a.grad}"
assert b.grad == 2.0, f"b.grad should be 2.0, got {b.grad}"
assert c.grad == 1.0, f"c.grad should be 1.0, got {c.grad}"

print("\n✓ All gradients are correct!\n")

# Example 2: More complex expression: e = (a + b) * c
print("Example 2: e = (a + b) * c")
a = Value(3.0)
b = Value(-2.0)
c = Value(5.0)

# Computation: e = (a + b) * c = (3.0 + (-2.0)) * 5.0 = 1.0 * 5.0 = 5.0
e = (a + b) * c

print(f"Forward pass: e = {e.data}")
print(f"Expected: 5.0\n")

# Compute gradients
e.backward()

print("Gradients:")
print(f"e.grad = {e.grad} (expected: 1.0)")
print(f"a.grad = {a.grad} (expected: 5.0, because de/da = c = 5.0)")
print(f"b.grad = {b.grad} (expected: 5.0, because de/db = c = 5.0)")
print(f"c.grad = {c.grad} (expected: 1.0, because de/dc = a+b = 1.0)")

# Verify results
assert e.grad == 1.0, f"e.grad should be 1.0, got {e.grad}"
assert a.grad == 5.0, f"a.grad should be 5.0, got {a.grad}"
assert b.grad == 5.0, f"b.grad should be 5.0, got {b.grad}"
assert c.grad == 1.0, f"c.grad should be 1.0, got {c.grad}"

print("\n✓ All gradients are correct!\n")

print("=== All tests passed! ===")
