
import numpy as np


def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


# Four tokens, each represented by four dimensions
X = np.array([
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [1, 1, 0, 0],
    [0, 0, 1, 1]
], dtype=float)

np.random.seed(42)

# Single-head attention
WQ = np.random.randn(4, 4)
WK = np.random.randn(4, 4)
WV = np.random.randn(4, 4)

Q = X @ WQ
K = X @ WK
V = X @ WV

scores = Q @ K.T / np.sqrt(4)

attention_weights = softmax(scores)

output = attention_weights @ V

print("SINGLE HEAD ATTENTION")
print("Attention matrix:")
print(np.round(attention_weights, 4))

print("\nRow sums:")
print(attention_weights.sum(axis=1))

print("\nAttention output:")
print(np.round(output, 4))


# Multi-head attention: 2 heads
head_outputs = []

for head in range(2):

    start = head * 2
    end = start + 2

    q = Q[:, start:end]
    k = K[:, start:end]
    v = V[:, start:end]

    head_scores = q @ k.T / np.sqrt(2)

    weights = softmax(head_scores)

    head_output = weights @ v

    head_outputs.append(head_output)

# Concatenate two heads
concatenated = np.concatenate(head_outputs, axis=1)

# Output projection
WO = np.random.randn(4, 4)

final_output = concatenated @ WO

print("\nMULTI-HEAD ATTENTION")
print("Concatenated output:")
print(np.round(concatenated, 4))

print("\nProjected output:")
print(np.round(final_output, 4))

# Verify attention rows
assert np.allclose(attention_weights.sum(axis=1), 1.0)
print("\nVerification successful!")
