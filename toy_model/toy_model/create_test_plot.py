#!/usr/bin/env python
"""
Create a test plot using plot_params.py to demonstrate the scientific journal font.
"""

import plot_params
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

# Apply plot parameters
matplotlib.rcParams.update(plot_params.params)

# Create test data
x = np.linspace(0, 2*np.pi, 200)
y1 = np.sin(x)
y2 = np.cos(x)
y3 = np.sin(2*x) * 0.5

# Create figure with subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# First subplot: Simple line plot
ax1.plot(x, y1, label='sin(x)', linewidth=2.5)
ax1.plot(x, y2, label='cos(x)', linewidth=2.5, linestyle='--')
ax1.set_xlabel('Angle (radians)', fontsize=19)
ax1.set_ylabel('Amplitude', fontsize=19)
ax1.set_title('Trigonometric Functions', fontsize=18, fontweight='normal')
ax1.legend(fontsize=17)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 2*np.pi)

# Second subplot: Multiple functions
ax2.plot(x, y1, label=r'$\sin(x)$', linewidth=2.5)
ax2.plot(x, y3, label=r'$\frac{1}{2}\sin(2x)$', linewidth=2.5, linestyle=':')
ax2.fill_between(x, y1, y3, alpha=0.2, label='Area between')
ax2.set_xlabel('Angle (radians)', fontsize=19)
ax2.set_ylabel('Amplitude', fontsize=19)
ax2.set_title('Mathematical Expressions', fontsize=18, fontweight='normal')
ax2.legend(fontsize=17)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 2*np.pi)

plt.tight_layout()
output_file = 'test_plot_scientific_font.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight')
plt.close()

print(f"✓ Test plot created: {output_file}")
print(f"✓ Font family: {matplotlib.rcParams['font.serif'][0]}")
print(f"✓ Font size: {matplotlib.rcParams['font.size']}")

