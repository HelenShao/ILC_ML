import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from diffusers import DDPMScheduler
from accelerate import Accelerator

# Add the training script to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from diffusion_overfitting_test import ClassConditionedUnet, SimpleDataset, get_global_statistics

def create_noise_scheduler():
    """Create the same noise scheduler used during training"""
    return DDPMScheduler(
        num_train_timesteps=1000,
        beta_schedule="squaredcos_cap_v2",
        beta_start=0.0001,
        beta_end=0.02,
        thresholding=False,
        dynamic_thresholding_ratio=0.995,
        prediction_type="epsilon",
        variance_type="fixed_small",
        clip_sample=False,
    )

def denoise_sample(model, noise_scheduler, x, num_inference_steps=50, device='cuda'):
    """Denoise a sample using the diffusion model"""
    model.eval()
    
    # Start with pure noise
    noisy = torch.randn_like(x, device=device)
    
    # Set the number of inference steps
    noise_scheduler.set_timesteps(num_inference_steps)
    timesteps = noise_scheduler.timesteps
    
    # Denoising loop
    with torch.no_grad():
        for i, t in enumerate(timesteps):
            # Prepare timestep
            timestep = torch.full((x.shape[0],), t, device=device, dtype=torch.long)
            
            # Predict noise
            noise_pred = model(noisy, timestep, x)
            
            # Denoise step
            noisy = noise_scheduler.step(noise_pred, t, noisy).prev_sample
    
    return noisy

def test_condition_usage(model_path, train_size=1000, num_tests=5):
    """Test whether the model actually uses the condition"""
    
    print(f"Testing condition usage for model: {model_path}")
    print(f"Train size: {train_size}")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(model_path, map_location='cpu')
    config = checkpoint['config']
    
    model = ClassConditionedUnet(
        num_cond=1, 
        sample_size=256, 
        target_mean=0.0 if config.get("normalize", True) else None
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Create noise scheduler
    noise_scheduler = create_noise_scheduler()
    
    # Get global statistics
    input_mean, input_std, target_mean, target_std = get_global_statistics(config)
    
    # Create test dataset
    test_dataset = SimpleDataset(
        num_samples=num_tests,
        toy_model=config["toy_model"],
        normalize=config["normalize"],
        input_mean=input_mean,
        input_std=input_std,
        target_mean=target_mean,
        target_std=target_std,
        seeds=[i for i in range(num_tests)]
    )
    
    # Test with different inputs
    print("\nTesting with different input conditions...")
    
    all_predictions = []
    all_inputs = []
    all_targets = []
    
    for i in range(num_tests):
        x, y = test_dataset[i]
        x = x.unsqueeze(0).to(device)  # Add batch dimension
        y = y.unsqueeze(0).to(device)
        
        # Get prediction
        pred = denoise_sample(model, noise_scheduler, x, num_inference_steps=50, device=device)
        
        all_predictions.append(pred.cpu().numpy())
        all_inputs.append(x.cpu().numpy())
        all_targets.append(y.cpu().numpy())
        
        print(f"Sample {i+1}:")
        print(f"  Input mean: {x.mean().item():.6f}, std: {x.std().item():.6f}")
        print(f"  Target mean: {y.mean().item():.6f}, std: {y.std().item():.6f}")
        print(f"  Prediction mean: {pred.mean().item():.6f}, std: {pred.std().item():.6f}")
    
    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_inputs = np.array(all_inputs)
    all_targets = np.array(all_targets)
    
    # Calculate statistics
    pred_means = np.mean(all_predictions, axis=(2, 3, 4))
    pred_stds = np.std(all_predictions, axis=(2, 3, 4))
    input_means = np.mean(all_inputs, axis=(2, 3, 4))
    input_stds = np.std(all_inputs, axis=(2, 3, 4))
    
    print("\n" + "="*60)
    print("CONDITION USAGE ANALYSIS")
    print("="*60)
    
    print(f"\nPrediction Statistics:")
    print(f"Mean of predictions: {np.mean(pred_means):.6f} ± {np.std(pred_means):.6f}")
    print(f"Std of predictions: {np.mean(pred_stds):.6f} ± {np.std(pred_stds):.6f}")
    
    print(f"\nInput Statistics:")
    print(f"Mean of inputs: {np.mean(input_means):.6f} ± {np.std(input_means):.6f}")
    print(f"Std of inputs: {np.mean(input_stds):.6f} ± {np.std(input_stds):.6f}")
    
    # Check if predictions are identical
    pred_flat = all_predictions.reshape(num_tests, -1)
    pred_correlations = []
    for i in range(num_tests):
        for j in range(i+1, num_tests):
            corr = np.corrcoef(pred_flat[i], pred_flat[j])[0, 1]
            pred_correlations.append(corr)
    
    print(f"\nPrediction Similarity:")
    print(f"Average correlation between predictions: {np.mean(pred_correlations):.6f}")
    print(f"Max correlation between predictions: {np.max(pred_correlations):.6f}")
    
    # Check if model is ignoring condition
    if np.mean(pred_correlations) > 0.95:
        print("\n⚠️  WARNING: Model appears to be ignoring the condition!")
        print("   All predictions are nearly identical regardless of input.")
        print("   This suggests the model is not properly using the condition.")
    elif np.mean(pred_correlations) > 0.8:
        print("\n⚠️  WARNING: Model may be partially ignoring the condition!")
        print("   Predictions are very similar across different inputs.")
    else:
        print("\n✅ Model appears to be using the condition properly.")
        print("   Predictions vary significantly with different inputs.")
    
    # Visualize results
    fig, axes = plt.subplots(num_tests, 3, figsize=(15, 5*num_tests))
    if num_tests == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_tests):
        # Input
        axes[i, 0].imshow(all_inputs[i, 0, 0], cmap='RdYlBu')
        axes[i, 0].set_title(f'Input {i+1}')
        axes[i, 0].set_xticks([])
        axes[i, 0].set_yticks([])
        
        # Prediction
        axes[i, 1].imshow(all_predictions[i, 0, 0], cmap='RdYlBu')
        axes[i, 1].set_title(f'Prediction {i+1}')
        axes[i, 1].set_xticks([])
        axes[i, 1].set_yticks([])
        
        # Target
        axes[i, 2].imshow(all_targets[i, 0, 0], cmap='RdYlBu')
        axes[i, 2].set_title(f'Target {i+1}')
        axes[i, 2].set_xticks([])
        axes[i, 2].set_yticks([])
    
    plt.tight_layout()
    plt.savefig(f'condition_test_{train_size}.png', bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"\nVisualization saved to: condition_test_{train_size}.png")
    
    return {
        'pred_correlation_mean': np.mean(pred_correlations),
        'pred_correlation_max': np.max(pred_correlations),
        'pred_mean': np.mean(pred_means),
        'pred_std': np.mean(pred_stds),
        'input_mean': np.mean(input_means),
        'input_std': np.mean(input_stds)
    }

def main():
    # Test multiple models
    train_sizes = [100, 1000, 5000]
    
    results = {}
    
    for train_size in train_sizes:
        model_path = f"experiment_{train_size}/results_scale_mod_diffusion/best_model_{train_size}.pt"
        
        if os.path.exists(model_path):
            print(f"\n{'='*60}")
            print(f"TESTING MODEL: {train_size} samples")
            print(f"{'='*60}")
            
            try:
                result = test_condition_usage(model_path, train_size, num_tests=5)
                results[train_size] = result
            except Exception as e:
                print(f"Error testing model {train_size}: {e}")
        else:
            print(f"\nModel not found: {model_path}")
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    
    for train_size, result in results.items():
        print(f"\nTrain size {train_size}:")
        print(f"  Prediction correlation: {result['pred_correlation_mean']:.6f}")
        print(f"  Max correlation: {result['pred_correlation_max']:.6f}")
        
        if result['pred_correlation_mean'] > 0.95:
            print(f"  ❌ CONDITION IGNORED")
        elif result['pred_correlation_mean'] > 0.8:
            print(f"  ⚠️  CONDITION PARTIALLY IGNORED")
        else:
            print(f"  ✅ CONDITION USED PROPERLY")

if __name__ == "__main__":
    main() 