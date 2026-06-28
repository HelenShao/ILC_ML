import torch
import numpy as np
import os
import sys
import argparse

# Import shared utilities
from dustfilaments_utils import (
    load_model_and_config, 
    organize_numpy_arrays, 
    SimpleDataset, 
    calculate_metrics
)

# Add the path of unet_vanilla_4_freq to the system path
files_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(files_dir)
import architecture
import data
from cmb_tools_main import calculate_2d_spectrum

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Compute and save cross spectrum statistics for dataset')
    parser.add_argument('--model_path', type=str, default=None,
                      help='Path to the trained model checkpoint')
    parser.add_argument('--output_dir', type=str, default='experiment_full_dataset/results_DustFilaments',
                      help='Directory to save output files')
    parser.add_argument('--dataset_split', type=str, choices=['train', 'val', 'test'], default='test',
                      help='Which dataset split to analyze: train, val, or test (default: test)')
    parser.add_argument('--delta_ell', type=int, default=50,
                      help='Delta ell for power spectrum calculation')
    parser.add_argument('--ell_cutoff', type=int, default=200,
                      help='Ell cutoff for power spectrum calculation')
    parser.add_argument('--nside', type=int, default=1024,
                      help='Nside for power spectrum calculation')
    parser.add_argument('--stamp_size_pixels', type=int, default=128,
                      help='Stamp size in pixels for power spectrum calculation')
    return parser.parse_args()

def main():
    # Parse command line arguments
    args = parse_args()
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Define experiment directory
    experiment_dir = "experiment_full_dataset"
    
    # Load DustFilaments data
    input_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy"
    target_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy"
    
    print(f"Loading DustFilaments data...")
    print(f"Input file: {input_file}")
    print(f"Target file: {target_file}")
    
    # Load the data
    input_patches = np.load(input_file)
    target_patches = np.load(target_file)
    
    print(f"Input patches shape: {input_patches.shape}")
    print(f"Target patches shape: {target_patches.shape}")
    
    # Organize the data
    image_dict = organize_numpy_arrays(
        input_data=input_patches,
        target_data=target_patches,
        train_ratio=0.8,
        val_ratio=0.1, 
        test_ratio=0.1,
        random_state=42
    )
    
    # Determine model path
    if args.model_path:
        model_path = args.model_path
    else:
        # Default model path based on experiment structure
        model_path = os.path.join(experiment_dir, "results_DustFilaments/checkpoint_153600_19200.pt")
    
    print(f"Loading model from: {model_path}")
    print(f"File exists: {os.path.exists(model_path)}")
    
    # Load model and config
    model, config = load_model_and_config(model_path)
    print(f"Model config: {config}")
    
    # Create dataset based on split
    split_name = args.dataset_split
    if split_name == 'val':
        dataset_type = 'valid'  # Note: the data dict uses 'valid' not 'val'
    else:
        dataset_type = split_name
    
    print(f"Creating {split_name} dataset...")
    dataset = SimpleDataset(
        toy_model="DustFilaments",
        normalize=config.get("normalize", False),
        dataset_type=dataset_type,
        image_dict=image_dict
    )
    
    print(f"{split_name.capitalize()} dataset length: {len(dataset)}")
    
    # Create data loader for the dataset
    from torch.utils.data import DataLoader
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    # Calculate metrics (this includes cross spectrum calculation)
    print(f"Calculating cross spectrum statistics for {split_name} dataset...")
    metrics = calculate_metrics(
        model, 
        dataloader, 
        device, 
        delta_ell=args.delta_ell, 
        ell_cutoff=args.ell_cutoff, 
        nside=args.nside, 
        stamp_size_pixels=args.stamp_size_pixels,
        dataset_split=split_name,
        output_dir=args.output_dir
    )
    
    # Extract the cross spectrum data
    mean_cross_spectrum = metrics['mean cross-spectrum (across patches)']
    std_cross_spectrum = metrics['std cross-spectrum (across patches)']
    lower_percentile_band = metrics.get('lower_percentile_band', None)
    upper_percentile_band = metrics.get('upper_percentile_band', None)
    
    # Calculate the ell array (multipoles)
    import healpy as hp
    res_arcmin = int(hp.nside2resol(args.nside, arcmin=True))
    
    # We need to calculate the ell array - let's do this by processing one sample
    print("Calculating ell array...")
    model.eval()
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            
            # Get 2D arrays
            pred_2d = np.squeeze(pred.cpu().numpy())
            target_2d = np.squeeze(y.cpu().numpy())
            
            # Calculate power spectrum to get ell array
            ell_array, _ = calculate_2d_spectrum(
                pred_2d, 
                target_2d, 
                delta_ell=args.delta_ell, 
                ell_max=args.ell_cutoff,
                pix_size=res_arcmin, 
                N=args.stamp_size_pixels, 
                lib_mode='NumPy'
            )
            break  # Only need one sample to get the ell array
    
    print(f"Ell array shape: {ell_array.shape}")
    print(f"Mean cross spectrum shape: {mean_cross_spectrum.shape}")
    print(f"Std cross spectrum shape: {std_cross_spectrum.shape}")
    
    # Create output directory
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # Save the arrays
    print(f"Saving results to {output_dir}...")
    
    # Create filenames with dataset split
    split_suffix = f"_{split_name}"
    
    # Save ell array
    ell_file = os.path.join(output_dir, f'ell_array{split_suffix}.txt')
    np.savetxt(ell_file, ell_array, header='Multipole values (ell)', comments='# ')
    print(f"Saved ell array to: {ell_file}")
    
    # Save mean cross spectrum
    mean_file = os.path.join(output_dir, f'mean_cross_spectrum{split_suffix}.txt')
    np.savetxt(mean_file, mean_cross_spectrum, header='Mean normalized cross power spectrum', comments='# ')
    print(f"Saved mean cross spectrum to: {mean_file}")
    
    # Save standard deviation
    std_file = os.path.join(output_dir, f'std_cross_spectrum{split_suffix}.txt')
    np.savetxt(std_file, std_cross_spectrum, header='Standard deviation of normalized cross power spectrum', comments='# ')
    print(f"Saved standard deviation to: {std_file}")
    
    # Save percentile bands
    if lower_percentile_band is not None and upper_percentile_band is not None:
        upper_file = os.path.join(output_dir, f'upper_percentile_band{split_suffix}.txt')
        np.savetxt(upper_file, upper_percentile_band, header='Upper percentile band (84th percentile)', comments='# ')
        print(f"Saved upper percentile band to: {upper_file}")
        
        lower_file = os.path.join(output_dir, f'lower_percentile_band{split_suffix}.txt')
        np.savetxt(lower_file, lower_percentile_band, header='Lower percentile band (16th percentile)', comments='# ')
        print(f"Saved lower percentile band to: {lower_file}")
    else:
        # Fallback to std bands for backward compatibility
        upper_band = mean_cross_spectrum + std_cross_spectrum
        lower_band = mean_cross_spectrum - std_cross_spectrum
        
        upper_file = os.path.join(output_dir, f'upper_1sigma_band{split_suffix}.txt')
        np.savetxt(upper_file, upper_band, header='Upper 1-sigma band (mean + std)', comments='# ')
        print(f"Saved upper 1-sigma band to: {upper_file}")
        
        lower_file = os.path.join(output_dir, f'lower_1sigma_band{split_suffix}.txt')
        np.savetxt(lower_file, lower_band, header='Lower 1-sigma band (mean - std)', comments='# ')
        print(f"Saved lower 1-sigma band to: {lower_file}")
    
    # Save summary statistics
    summary_file = os.path.join(output_dir, f'cross_spectrum_summary{split_suffix}.txt')
    with open(summary_file, 'w') as f:
        f.write("Cross Spectrum Analysis Summary\n")
        f.write("="*40 + "\n\n")
        f.write(f"Model path: {model_path}\n")
        f.write(f"Dataset split: {split_name}\n")
        f.write(f"Dataset size: {len(dataset)}\n")
        f.write(f"Delta ell: {args.delta_ell}\n")
        f.write(f"Ell cutoff: {args.ell_cutoff}\n")
        f.write(f"Nside: {args.nside}\n")
        f.write(f"Stamp size pixels: {args.stamp_size_pixels}\n\n")
        f.write(f"Number of ell bins: {len(ell_array)}\n")
        f.write(f"Ell range: {ell_array[0]:.1f} to {ell_array[-1]:.1f}\n\n")
        f.write(f"Mean cross spectrum statistics:\n")
        f.write(f"  Mean: {np.mean(mean_cross_spectrum):.6f}\n")
        f.write(f"  Std: {np.std(mean_cross_spectrum):.6f}\n")
        f.write(f"  Min: {np.min(mean_cross_spectrum):.6f}\n")
        f.write(f"  Max: {np.max(mean_cross_spectrum):.6f}\n\n")
        f.write(f"Standard deviation statistics:\n")
        f.write(f"  Mean: {np.mean(std_cross_spectrum):.6f}\n")
        f.write(f"  Std: {np.std(std_cross_spectrum):.6f}\n")
        f.write(f"  Min: {np.min(std_cross_spectrum):.6f}\n")
        f.write(f"  Max: {np.max(std_cross_spectrum):.6f}\n")
    
    print(f"Saved summary to: {summary_file}")
    
    # Print summary
    print("\nCross Spectrum Analysis Complete!")
    print("="*50)
    print(f"Dataset split: {split_name}")
    print(f"Dataset size: {len(dataset)} patches")
    print(f"Number of ell bins: {len(ell_array)}")
    print(f"Ell range: {ell_array[0]:.1f} to {ell_array[-1]:.1f}")
    print(f"Mean cross spectrum: {np.mean(mean_cross_spectrum):.6f} ± {np.std(mean_cross_spectrum):.6f}")
    print(f"Files saved to: {output_dir}")
    print("\nSaved files:")
    print(f"  - ell_array{split_suffix}.txt: Multipole values")
    print(f"  - mean_cross_spectrum{split_suffix}.txt: Mean normalized cross power spectrum")
    print(f"  - std_cross_spectrum{split_suffix}.txt: Standard deviation")
    if lower_percentile_band is not None and upper_percentile_band is not None:
        print(f"  - upper_percentile_band{split_suffix}.txt: 84th percentile")
        print(f"  - lower_percentile_band{split_suffix}.txt: 16th percentile")
    else:
        print(f"  - upper_1sigma_band{split_suffix}.txt: Mean + 1σ")
        print(f"  - lower_1sigma_band{split_suffix}.txt: Mean - 1σ")
    print(f"  - cross_spectrum_summary{split_suffix}.txt: Analysis summary")

if __name__ == "__main__":
    main() 