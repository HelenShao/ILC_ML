import matplotlib.pyplot as plt
import numpy as np

# Generate some sample data
x = np.logspace(0, 3, 100)  # 100 points from 10^0 to 10^3
y = x**2  # Simple quadratic relationship

# Create the figure and axis
fig, ax = plt.subplots(figsize=(10, 6))

# Plot the data
ax.plot(x, y, 'b-', label='y = x²')

# Set log scale for both axes
ax.set_xscale('log')
ax.set_yscale('log')

# Set axis labels
ax.set_xlabel('X values (log scale)', fontsize=12)
ax.set_ylabel('Y values (log scale)', fontsize=12)
ax.set_title('Log-Log Plot Example', fontsize=14)

# Customize tick marks
ax.tick_params(axis='both', which='major', labelsize=10)
ax.tick_params(axis='both', which='minor', labelsize=8)

# Add grid
ax.grid(True, which='both', linestyle='--', alpha=0.7)

# Add legend
ax.legend(fontsize=10)

# Adjust layout to prevent label cutoff
plt.tight_layout()

# Show the plot
plt.show() 