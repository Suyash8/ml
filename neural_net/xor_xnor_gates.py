def threshold(x):
    return 1 if x > 0 else 0

def perceptron(x1, x2, w1, w2, b):
    linear_combination = w1 * x1 + w2 * x2 + b
    return threshold(linear_combination)

inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]

print("XOR Gate")
for x1, x2 in inputs:
    # XOR needs two perceptrons (NAND-style or similar layout)
    output = perceptron(x1, x2, w1=1, w2=1, b=-0.5) ^ perceptron(x1, x2, w1=1, w2=1, b=-1.5)
    print(f"Input: ({x1}, {x2}) => Output: {output}")

print("\nXNOR Gate")
for x1, x2 in inputs:
    output = not (perceptron(x1, x2, w1=1, w2=1, b=-0.5) ^ perceptron(x1, x2, w1=1, w2=1, b=-1.5))
    print(f"Input: ({x1}, {x2}) => Output: {int(output)}")