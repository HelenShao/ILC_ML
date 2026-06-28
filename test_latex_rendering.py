import matplotlib.pyplot as plt
import numpy as np

# Configure LaTeX
plt.rcParams['text.usetex'] = True
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'

# Create a figure with multiple subplots to test different LaTeX expressions
fig, axs = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('LaTeX Rendering Test', fontsize=16)

# Test 1: Simple mathematical expression
x = np.linspace(0, 10, 100)
y = np.sin(x)
axs[0, 0].plot(x, y)
axs[0, 0].set_title(r'$y = \sin(x)$')
axs[0, 0].set_xlabel(r'$x$')
axs[0, 0].set_ylabel(r'$y$')

# Test 2: Complex mathematical expression
axs[0, 1].text(0.5, 0.5, r'$\frac{\partial f}{\partial x} = \int_0^\infty e^{-x^2} dx$',
               fontsize=14, ha='center', va='center')
axs[0, 1].set_title('Complex Expression')

# Test 3: Greek letters and symbols
axs[1, 0].text(0.5, 0.5, r'$\alpha, \beta, \gamma, \delta, \epsilon$',
               fontsize=14, ha='center', va='center')
axs[1, 0].set_title('Greek Letters')

# Test 4: Very simple matrix notation
axs[1, 1].text(0.5, 0.5, r'$\begin{bmatrix} a & b \\ c & d \end{bmatrix}$',
               fontsize=14, ha='center', va='center')
axs[1, 1].set_title('Matrix')

# Adjust layout and display
plt.tight_layout()
plt.show() 