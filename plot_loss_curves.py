import numpy as np
import matplotlib.pyplot as plt

# Load the data
data_file = "1_freq_scale/220_dust_only/d12/ell_200_no_norm_cmb/with_gal/slurm5/singleFreq_ML_1.txt" #/rm_gal/singleFreq_ML_15.txt
data = np.loadtxt(data_file)

# Extract columns
epochs = data[:, 0]
train_loss = data[:, 1]
valid_loss = data[:, 2]
min_valid_history = data[:, 3]  # This is the column tracking minimum validation loss

# Create the plot
plt.figure(figsize=(10, 6))
plt.plot(epochs, train_loss, 'b-', label='Training Loss')
plt.plot(epochs, valid_loss, 'r-', label='Validation Loss')
plt.plot(epochs, min_valid_history, 'c-', label='Min Validation Loss History')
plt.xlabel('Epochs')
plt.ylabel('Loss (log scale)')
plt.title('Training and Validation Loss Curves')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)

# Add min_valid as a horizontal line
min_valid = np.min(valid_loss)
plt.axhline(y=min_valid, color='g', linestyle='--', label=f'Min Valid Loss: {min_valid:.5f}')

# Set y-axis to log scale
plt.yscale('log')

# Add text annotation for minimum validation loss point
min_valid_epoch = epochs[np.argmin(valid_loss)]
plt.text(min_valid_epoch, min_valid * 1.1, f'Epoch: {int(min_valid_epoch)}', 
         bbox=dict(facecolor='white', alpha=0.7))

plt.savefig('loss_curves.png', dpi=300, bbox_inches='tight')
plt.show() 