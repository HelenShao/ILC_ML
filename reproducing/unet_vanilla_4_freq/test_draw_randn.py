import torch
import time
import os
from architecture import draw_randn_cmb

def test_disk_cached_approach(batch_size=32, num_epochs=3):
    """
    Test the performance of the disk-cached approach over multiple epochs.
    """
    print(f"\nTesting disk-cached draw_randn_cmb with batch_size={batch_size} for {num_epochs} epochs")
    print(f"Each epoch will make 24 calls (matching training scenario)")
    
    # Clear the current_idx to start fresh
    if hasattr(draw_randn_cmb, 'current_idx'):
        delattr(draw_randn_cmb, 'current_idx')
    
    # Check if pre-generated file exists
    cache_dir = "/scratch/gpfs/hshao/ILC_ML/cmb_patches_cache"
    patch_file = os.path.join(cache_dir, f"cmb_patches_{batch_size}.npy")
    
    if os.path.exists(patch_file):
        file_size_gb = os.path.getsize(patch_file) / (1024**3)
        print(f"Found pre-generated patch file: {patch_file} ({file_size_gb:.2f} GB)")
    else:
        print(f"Pre-generated patch file will be created: {patch_file}")
    
    # Time the first batch which might involve generating the file
    print("\nFirst batch (might include file generation):")
    start_time = time.time()
    _ = draw_randn_cmb(input_batch_size=batch_size)
    first_batch_time = time.time() - start_time
    print(f"Time taken: {first_batch_time:.4f} seconds")
    
    # Now test performance over epochs
    total_time_per_epoch = []
    
    for epoch in range(num_epochs):
        print(f"\n=== Epoch {epoch+1} ===")
        epoch_start = time.time()
        
        for batch in range(24):
            batch_start = time.time()
            _ = draw_randn_cmb(input_batch_size=batch_size)
            batch_time = time.time() - batch_start
            print(f"  Batch {batch+1}/24: {batch_time:.4f} seconds")
        
        epoch_time = time.time() - epoch_start
        total_time_per_epoch.append(epoch_time)
        print(f"Epoch {epoch+1} total time: {epoch_time:.4f} seconds")
        print(f"Average time per batch in epoch {epoch+1}: {epoch_time/24:.4f} seconds")
    
    print(f"\n=== Summary ===")
    avg_epoch_time = sum(total_time_per_epoch) / num_epochs
    print(f"Average time per epoch: {avg_epoch_time:.4f} seconds")
    print(f"Average time per batch: {avg_epoch_time/24:.4f} seconds")
    
    # Compare to original approach (assuming 5.3920 seconds per call)
    original_epoch_time = 24 * 5.3920
    original_total_time = 700 * original_epoch_time
    
    new_total_time = 700 * avg_epoch_time
    
    print(f"\n=== Training Time Comparison ===")
    print(f"Original approach per epoch: {original_epoch_time:.2f} seconds")
    print(f"New approach per epoch: {avg_epoch_time:.2f} seconds")
    print(f"Speedup per epoch: {original_epoch_time/avg_epoch_time:.2f}x")
    
    print(f"\nOriginal approach (700 epochs): {original_total_time:.2f} seconds")
    print(f"                                = {original_total_time/60:.2f} minutes")
    print(f"                                = {original_total_time/3600:.2f} hours")
    
    print(f"\nNew approach (700 epochs): {new_total_time:.2f} seconds")
    print(f"                           = {new_total_time/60:.2f} minutes")
    print(f"                           = {new_total_time/3600:.2f} hours")
    
    print(f"Overall speedup: {original_total_time/new_total_time:.2f}x")

if __name__ == "__main__":
    # Test with batch size 32
    test_disk_cached_approach(batch_size=32, num_epochs=3)
