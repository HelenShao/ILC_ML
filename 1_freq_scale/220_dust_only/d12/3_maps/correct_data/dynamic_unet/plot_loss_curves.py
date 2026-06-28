import sys
sys.path.append("/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq")
from common_imports import *
plt.rcParams.update({"text.usetex": False})
import os
import numpy as np
import matplotlib.pyplot as plt
import re
import traceback
import sqlite3
import glob

# Base directory where the slurm folders are located
base_dir = "."  # Current directory (rm_gal)

# Regular expression to match model files (singleFreq_ML_X.txt)
file_pattern = re.compile(r'singleFreq_ML_(\d+)\.txt')

# Function to extract train and validation losses from a file with the new format
def extract_losses(file_path):
    plt.rcParams.update({"text.usetex": False})
    epochs = []
    train_losses = []
    valid_losses = []
    min_valid_losses = []
    
    try:
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                # Skip empty lines or comments
                if not line or line.startswith('#'):
                    continue
                    
                # Parse the columns
                parts = line.split()
                if len(parts) >= 4:  # We need at least 4 columns
                    try:
                        epoch = int(parts[0])
                        train_loss = float(parts[1])
                        valid_loss = float(parts[2])
                        min_valid_loss = float(parts[3])
                        
                        epochs.append(epoch)
                        train_losses.append(train_loss)
                        valid_losses.append(valid_loss)
                        min_valid_losses.append(min_valid_loss)
                    except (ValueError, IndexError) as e:
                        print(f"  Warning: Could not parse line: {line} - {e}")
                        continue
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return np.array([]), np.array([]), np.array([]), np.array([])
    
    return np.array(epochs), np.array(train_losses), np.array(valid_losses), np.array(min_valid_losses)

# Function to find and extract learning rate from optuna database
def extract_learning_rate(slurm_path, trial_num):
    plt.rcParams.update({"text.usetex": False})
    try:
        # Look for sqlite db files in the directory
        db_files = glob.glob(os.path.join(slurm_path, "*.db"))
        
        if not db_files:
            print(f"  Warning: No database files found in {slurm_path}")
            return None
        
        # Use the first database file found
        db_file = db_files[0]
        print(f"  Using database: {db_file}")
        
        # Connect to the database
        conn = sqlite3.connect(db_file)
        cursor = conn.cursor()
        
        # Look for learning rate parameter
        cursor.execute("SELECT param_name, param_value FROM trial_params WHERE trial_id = ? AND param_name LIKE '%lr%'", (trial_num,))
        
        lr_params = cursor.fetchall()
        conn.close()
        
        if not lr_params:
            print(f"  No learning rate parameter found for trial {trial_num}")
            return None
        
        # Return the first matching learning rate parameter
        param_name, param_value = lr_params[0]
        try:
            # Try to convert to float
            return float(param_value)
        except:
            return param_value
            
    except Exception as e:
        print(f"  Error extracting learning rate for trial {trial_num}: {e}")
        traceback.print_exc()
        return None

# Find all slurm directories
slurm_dirs = [d for d in os.listdir(base_dir) if d.startswith("slurm") and os.path.isdir(os.path.join(base_dir, d))]
print(f"Found {len(slurm_dirs)} slurm directories: {slurm_dirs}")

for slurm_dir in slurm_dirs:
    plt.rcParams.update({"text.usetex": False})
    try:
        slurm_path = os.path.join(base_dir, slurm_dir)
        
        # Find all model files in this directory
        model_files = []
        for file in os.listdir(slurm_path):
            match = file_pattern.match(file)
            if match:
                trial_num = int(match.group(1))
                model_files.append((trial_num, file))
        
        # Sort by trial number
        model_files.sort()
        
        if not model_files:
            print(f"No model files found in {slurm_dir}")
            continue
        
        print(f"Found {len(model_files)} model files in {slurm_dir}")
        
        # Create a plots directory for this slurm folder
        plots_dir = os.path.join(slurm_path, "loss_plots")
        os.makedirs(plots_dir, exist_ok=True)
        
        # Process each model file
        for trial_num, filename in model_files:
            try:
                file_path = os.path.join(slurm_path, filename)
                epochs, train_losses, valid_losses, min_valid_losses = extract_losses(file_path)
                
                if len(train_losses) == 0 or len(epochs) == 0:
                    print(f"  No data found for {filename}, skipping")
                    continue
                
                # Extract learning rate
                learning_rate = extract_learning_rate(slurm_path, trial_num)
                plt.rcParams.update({"text.usetex": False})
                plt.figure(figsize=(10, 6))
                
                # Plot training loss
                plt.plot(epochs, train_losses, 'b-', label="Train Loss")
                
                # Plot validation loss 
                plt.plot(epochs, valid_losses, 'g-', label="Valid Loss")
                
                # Get initial losses
                initial_train_loss = train_losses[0] if len(train_losses) > 0 else None
                initial_valid_loss = valid_losses[0] if len(valid_losses) > 0 else None
                
                # Calculate percentage difference between initial train and valid losses
                pct_diff = None
                if initial_train_loss is not None and initial_valid_loss is not None:
                    # Calculate percentage difference relative to train loss
                    pct_diff = ((initial_valid_loss - initial_train_loss) / initial_train_loss) * 100
                
                # Use the recorded minimum validation loss
                if len(min_valid_losses) > 0:
                    # Get the final minimum validation loss
                    final_min_valid = min_valid_losses[-1]
                    
                    # Find where this minimum was first achieved
                    min_valid_indices = np.where(valid_losses == final_min_valid)[0]
                    if len(min_valid_indices) > 0:
                        min_valid_epoch = epochs[min_valid_indices[0]]
                    else:
                        # If we can't find the exact match (possibly due to floating point issues),
                        # find the closest value
                        min_valid_index = np.argmin(np.abs(valid_losses - final_min_valid))
                        min_valid_epoch = epochs[min_valid_index]
                    
                    # Plot the minimum validation loss line
                    plt.axhline(y=final_min_valid, color='r', linestyle='--', 
                                label=f"Min Valid Loss: {final_min_valid:.4f}")
                    
                    # Highlight the minimum validation point
                    plt.plot(min_valid_epoch, final_min_valid, 'ro')
                    
                    # Add text with the minimum validation loss details at the top
                    plt.text(0.02, 0.95, f"Min Valid Loss: {final_min_valid:.6f} at Epoch {min_valid_epoch}", 
                             transform=plt.gca().transAxes, bbox=dict(facecolor='white', alpha=0.8))
                
                # Add initial loss information in the middle left
                initial_text = "Initial Losses:\n"
                if initial_train_loss is not None:
                    initial_text += f"Train: {initial_train_loss:.6f}\n"
                if initial_valid_loss is not None:
                    initial_text += f"Valid: {initial_valid_loss:.6f}"
                
                # Position the initial losses text in the middle-left to avoid overlap
                plt.text(0.02, 0.30, initial_text, 
                         transform=plt.gca().transAxes, bbox=dict(facecolor='white', alpha=0.8))
                
                # Add learning rate information if available (right side)
                if learning_rate is not None:
                    if isinstance(learning_rate, (int, float)):
                        lr_text = f"Learning Rate: {learning_rate:.1e}"
                    else:
                        lr_text = f"Learning Rate: {learning_rate}"
                    
                    plt.text(0.65, 0.95, lr_text, 
                             transform=plt.gca().transAxes, bbox=dict(facecolor='white', alpha=0.8))
                
                # Create title with percentage difference included
                if pct_diff is not None:
                    plt.title(f"{slurm_dir} - Trial {trial_num} - Initial % Diff: {pct_diff:.2f}%")
                else:
                    plt.title(f"{slurm_dir} - Trial {trial_num}")
                    
                plt.xlabel("Epoch")
                plt.ylabel("Loss (log scale)")
                plt.legend()
                plt.grid(True)
                
                # Set y-axis to log scale
                plt.yscale('log')
                
                # Save as PNG
                png_path = os.path.join(plots_dir, f"trial_{trial_num}_loss.png")
                plt.savefig(png_path, dpi=150, bbox_inches='tight')
                plt.close()
                
                print(f"  Saved plot for trial {trial_num} to {png_path}")
                
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                traceback.print_exc()
                plt.close()
                continue
        
        # Try a simple approach with PdfPages as a last resort
        try:
            from matplotlib.backends.backend_pdf import PdfPages
            plt.rcParams.update({"text.usetex": False})
            pdf_path = os.path.join(slurm_path, f"{slurm_dir}_loss_curves.pdf")
            
            # Create a single figure with subfigures for all trials (limited by memory/size)
            n_trials = len(model_files)
            max_per_pdf = 20  # Limit plots per PDF to avoid memory issues
            
            for batch_start in range(0, n_trials, max_per_pdf):
                batch_end = min(batch_start + max_per_pdf, n_trials)
                batch_size = batch_end - batch_start
                
                if batch_size > 0:
                    batch_pdf_path = pdf_path
                    if batch_start > 0:
                        # If we have multiple batches, add batch number to filename
                        base, ext = os.path.splitext(pdf_path)
                        batch_pdf_path = f"{base}_batch{batch_start//max_per_pdf+1}{ext}"
                    
                    print(f"Creating PDF batch {batch_start//max_per_pdf+1} at {batch_pdf_path}")
                    
                    with PdfPages(batch_pdf_path) as pdf:
                        for i in range(batch_start, batch_end):
                            trial_num, filename = model_files[i]
                            
                            # Create an individual plot for each trial
                            file_path = os.path.join(slurm_path, filename)
                            epochs, train_losses, valid_losses, min_valid_losses = extract_losses(file_path)
                            
                            if len(train_losses) == 0 or len(epochs) == 0:
                                continue
                            
                            # Extract learning rate
                            learning_rate = extract_learning_rate(slurm_path, trial_num)
                            
                            # Get initial losses
                            initial_train_loss = train_losses[0] if len(train_losses) > 0 else None
                            initial_valid_loss = valid_losses[0] if len(valid_losses) > 0 else None
                            
                            # Calculate percentage difference between initial train and valid losses
                            pct_diff = None
                            if initial_train_loss is not None and initial_valid_loss is not None:
                                # Calculate percentage difference relative to train loss
                                pct_diff = ((initial_valid_loss - initial_train_loss) / initial_train_loss) * 100
                            
                            fig = plt.figure(figsize=(10, 6))
                            
                            # Plot training loss
                            plt.plot(epochs, train_losses, 'b-', label="Train Loss")
                            
                            # Plot validation loss 
                            plt.plot(epochs, valid_losses, 'g-', label="Valid Loss")
                            
                            # Use the recorded minimum validation loss
                            if len(min_valid_losses) > 0:
                                final_min_valid = min_valid_losses[-1]
                                
                                min_valid_indices = np.where(valid_losses == final_min_valid)[0]
                                if len(min_valid_indices) > 0:
                                    min_valid_epoch = epochs[min_valid_indices[0]]
                                else:
                                    min_valid_index = np.argmin(np.abs(valid_losses - final_min_valid))
                                    min_valid_epoch = epochs[min_valid_index]
                                
                                plt.axhline(y=final_min_valid, color='r', linestyle='--', 
                                            label=f"Min Valid Loss: {final_min_valid:.4f}")
                                
                                plt.plot(min_valid_epoch, final_min_valid, 'ro')
                                
                                plt.text(0.02, 0.95, f"Min Valid Loss: {final_min_valid:.6f} at Epoch {min_valid_epoch}", 
                                        transform=plt.gca().transAxes, bbox=dict(facecolor='white', alpha=0.8))
                            
                            # Add initial loss information in the middle left
                            initial_text = "Initial Losses:\n"
                            if initial_train_loss is not None:
                                initial_text += f"Train: {initial_train_loss:.6f}\n"
                            if initial_valid_loss is not None:
                                initial_text += f"Valid: {initial_valid_loss:.6f}"
                            
                            # Position the initial losses text in the middle-left to avoid overlap
                            plt.text(0.02, 0.30, initial_text, 
                                     transform=plt.gca().transAxes, bbox=dict(facecolor='white', alpha=0.8))
                            
                            # Add learning rate information if available (right side)
                            if learning_rate is not None:
                                if isinstance(learning_rate, (int, float)):
                                    lr_text = f"Learning Rate: {learning_rate:.1e}"
                                else:
                                    lr_text = f"Learning Rate: {learning_rate}"
                                
                                plt.text(0.65, 0.95, lr_text, 
                                         transform=plt.gca().transAxes, bbox=dict(facecolor='white', alpha=0.8))
                            
                            # Create title with percentage difference included
                            if pct_diff is not None:
                                plt.title(f"{slurm_dir} - Trial {trial_num} - Initial Percent Diff: {pct_diff:.2f}%")
                            else:
                                plt.title(f"{slurm_dir} - Trial {trial_num}")
                                
                            plt.xlabel("Epoch")
                            plt.ylabel("Loss (log scale)")
                            plt.legend()
                            plt.grid(True)
                            
                            # Set y-axis to log scale
                            plt.yscale('log')
                            
                            pdf.savefig(fig)
                            plt.close(fig)
            
            print(f"Successfully created PDF(s) for {slurm_dir}")
            
        except Exception as e:
            plt.rcParams.update({"text.usetex": False})
            print(f"Error creating PDF for {slurm_dir}: {e}")
            traceback.print_exc()
                
        print(f"All plots for {slurm_dir} saved to {plots_dir}")
            
    except Exception as e:
        plt.rcParams.update({"text.usetex": False})
        print(f"Error processing directory {slurm_dir}: {e}")
        traceback.print_exc()

print("Script completed!")