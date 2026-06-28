import matplotlib.pyplot as plt
import numpy as np

# Create simple data
x = np.loadtxt('experiment_full_dataset/results_DustFilaments/target_squared_vs_mse_train.txt')[:,0]
y = np.loadtxt('experiment_full_dataset/results_DustFilaments/target_squared_vs_mse_train.txt')[:,1]

# Create the simplest hexbin plot
plt.figure(figsize=(8, 6))
plt.hexbin(x, y, gridsize=50, cmap='Blues', alpha=0.8, mincnt=1)
plt.colorbar(label='Count')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Simple Hexbin Test')

# Save the figure
plt.savefig('simple_hexbin_test.png', dpi=300, bbox_inches='tight')
print("Figure saved as 'simple_hexbin_test.png'")

plt.show()

print("Hexbin plot created!")
print(f"Data points: {len(x)}")
print(f"X range: {x.min():.3f} to {x.max():.3f}")
print(f"Y range: {y.min():.3f} to {y.max():.3f}") 