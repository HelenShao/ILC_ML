import numpy as np
import matplotlib.pyplot as plt

# Set up LaTeX rendering
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"]
})

# Create a simple plot
x = np.linspace(-2*np.pi, 2*np.pi, 1000)
y = np.sin(x)

plt.figure(figsize=(10, 6))
plt.plot(x, y)
plt.title(r'$\sin(x)$ with $LaTeX$ rendering')
plt.xlabel(r'$x$ (radians)')
plt.ylabel(r'$\sin(x)$')
plt.grid(True)

# # Add some equations as text
plt.text(0, 0.5, r'$\mathcal{L} = \frac{1}{2} \rho v^2 S C_L$', fontsize=15)
plt.text(0, -0.5, r'$E = mc^2$', fontsize=15)

# Save the figure
plt.savefig('latex_test.png')
plt.show() 