
import numpy as np
import matplotlib.pyplot as plt


def positional_encoding(max_position, dimension):

    encoding = np.zeros((max_position, dimension))

    for pos in range(max_position):

        for i in range(0, dimension, 2):

            angle = pos / (
                10000 ** (i / dimension)
            )

            encoding[pos, i] = np.sin(angle)

            encoding[pos, i + 1] = np.cos(angle)

    return encoding


pe = positional_encoding(10, 8)

print("Positional Encoding:")
print(np.round(pe, 4))

plt.figure(figsize=(9, 5))

plt.imshow(pe, cmap="viridis", aspect="auto")

plt.colorbar(label="Encoding Value")

plt.xlabel("Embedding Dimension")
plt.ylabel("Position")

plt.title("Sinusoidal Positional Encoding")

plt.savefig("positional_encoding.png")

plt.show()
