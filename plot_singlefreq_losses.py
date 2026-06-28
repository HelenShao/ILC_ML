import glob
import os
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({"text.usetex": False})

# Get current directory name
current_dir = os.path.basename(os.getcwd())

# Find all singleFreq_ML_*.txt files
files = glob.glob('singleFreq_ML_*.txt')

# Process each file
for file in files:
    # Extract the number from filename
    file_num = file.split('_')[-1].split('.')[0]
    
    # Create figure for this file
    plt.figure(figsize=(10, 6))
    
    # Read data
    data = np.loadtxt(file)
    epochs = data[:, 0]
    train_loss = data[:, 1]
    valid_loss = data[:, 2]
    min_valid_loss = data[:, 3]
    
    # Find epoch with minimum validation loss
    min_loss_epoch = epochs[np.argmin(valid_loss)]
    min_loss_value = np.min(valid_loss)
    
    # Plot curves
    plt.loglog(epochs, train_loss, 'b-', label='Train Loss')
    plt.loglog(epochs, valid_loss, 'r-', label='Valid Loss')
    
    # Mark minimum validation loss point
    plt.plot(min_loss_epoch, min_loss_value, 'ko', markersize=8)
    plt.annotate(f'Min: {min_loss_value:.2e}\nEpoch: {min_loss_epoch}',
                xy=(min_loss_epoch, min_loss_value),
                xytext=(10, 10),
                textcoords='offset points')

    # Add labels and title
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Loss Curves - {current_dir} (File {file_num})')
    plt.legend()
    plt.grid(True, which="both", ls="-")

    # Save the plot
    plt.savefig(f'singlefreq_loss_curves_{file_num}.png', dpi=300, bbox_inches='tight')
    plt.close() 