import matplotlib.pyplot as plt
import mplcursors

# Example data
x = [1, 2, 3, 4, 5]
y = [5, 4, 3, 2, 1]
labels = [(i, j) for i, j in zip(x, y)]  # Create labels based on coordinates

fig, ax = plt.subplots()
scatter = ax.scatter(x, y)

# Use mplcursors to make the plot interactive
mplcursors.cursor(scatter, hover=False).connect("add", lambda sel: sel.annotation.set_text(f"({x[sel.index]}, {y[sel.index]})"))

plt.show()

