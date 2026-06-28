import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import sys
import pickle
import json
from datetime import datetime
import logging

# Add the path of unet_vanilla_4_freq to the system path
files_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(files_dir)
import architecture
import data

# Add parent directory to path for relative imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import the existing functions from unet.py using relative import
from unet import (
    filter_patch, generate_map_pair, calculate_dataset_statistics,
    get_global_statistics, organize_numpy_arrays, SimpleDataset,
    get_gpu_memory_usage, get_system_memory_usage
)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OptunaUNetObjective:
    """
    Optuna objective class for U-Net hyperparameter optimization.
    This class encapsulates the training process and defines the objective function.
    
    TWO-STEP TRAINING PROCESS:
    =========================
    
    PHASE 1: OPTIMIZATION PHASE (Fast Training)
    - Used during Optuna trials to quickly evaluate hyperparameters
    - Each trial trains for n_epochs (default: 50) epochs
    - Features: Early stopping, pruning, fast evaluation
    - Goal: Identify which hyperparameters work well
    
    PHASE 2: FULL TRAINING PHASE (Complete Training)
    - Used after finding best hyperparameters
    - Trains the best model for full_epochs (default: 100) epochs
    - Features: Complete training, proper convergence
    - Goal: Ensure the best model reaches full potential
    
    This approach balances speed (Phase 1) with quality (Phase 2).
    """
    
    def __init__(self, 
                 train_size, 
                 val_size, 
                 toy_model="DustFilaments",
                 image_dict=None,
                 init_weights_stats=None,
                 n_epochs=50,  # Reduced for faster optimization
                 max_trials=100,
                 study_name="unet_optimization"):
        
        self.train_size = train_size
        self.val_size = val_size
        self.toy_model = toy_model
        self.image_dict = image_dict
        self.init_weights_stats = init_weights_stats
        self.n_epochs = n_epochs
        self.max_trials = max_trials
        self.study_name = study_name
        
        # Create output directory for optimization results
        self.output_dir = f"optuna_results_{toy_model}"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Get global statistics for normalization
        self.input_mean = None
        self.input_std = None
        self.target_mean = None
        self.target_std = None
        
        # NOTE: We are pre-normalizing the data before creating image_dict, so set normalize=False
        # The data is already z-score standardized using global statistics
        config = {"toy_model": toy_model, "normalize": False}
        if config.get("normalize", True):
            logger.info("Computing/Loading normalization statistics...")
            self.input_mean, self.input_std, self.target_mean, self.target_std = get_global_statistics(config)
    
    def suggest_hyperparameters(self, trial):
        """
        Suggest hyperparameters using Optuna trial.
        This is where you define the search space for each hyperparameter.
        """
        # Architecture hyperparameters
        n_layers = trial.suggest_int("n_layers", 3, 6)
        base_channels = trial.suggest_int("base_channels", 16, 64, step=16)
        negative_slope = trial.suggest_float("negative_slope", 0.01, 0.2, log=True)
        
        # Training hyperparameters
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
        
        # Optimizer choice
        optimizer_name = trial.suggest_categorical("optimizer", ["Adam", "AdamW", "SGD"])
        
        # Learning rate scheduler parameters
        scheduler_factor = trial.suggest_float("scheduler_factor", 0.1, 0.9)
        scheduler_patience = trial.suggest_int("scheduler_patience", 3, 10)
        
        # Data augmentation (if applicable)
        use_augmentation = trial.suggest_categorical("use_augmentation", [True, False])
        
        # Dropout rate
        dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.5)
        
        # Feature dimensions based on n_layers and base_channels
        feature_dims = [base_channels * (2 ** i) for i in range(n_layers)]
        
        return {
            "n_layers": n_layers,
            "base_channels": base_channels,
            "feature_dims": feature_dims,
            "negative_slope": negative_slope,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "optimizer": optimizer_name,
            "scheduler_factor": scheduler_factor,
            "scheduler_patience": scheduler_patience,
            "use_augmentation": use_augmentation,
            "dropout_rate": dropout_rate
        }
    
    def create_model(self, hyperparams):
        """Create U-Net model with given hyperparameters"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Use the dynamic UNET class that supports variable layers
        model = architecture.UNET_dynamic(
            in_channels=1,
            out_channels=1,
            n_layers=hyperparams["n_layers"],
            base_channels=hyperparams["base_channels"],
            negative_slope=hyperparams["negative_slope"]
        ).to(device)
        
        return model, device
    
    def create_optimizer(self, model, hyperparams):
        """Create optimizer with given hyperparameters"""
        if hyperparams["optimizer"] == "Adam":
            optimizer = optim.Adam(
                model.parameters(),
                lr=hyperparams["learning_rate"],
                weight_decay=hyperparams["weight_decay"]
            )
        elif hyperparams["optimizer"] == "AdamW":
            optimizer = optim.AdamW(
                model.parameters(),
                lr=hyperparams["learning_rate"],
                weight_decay=hyperparams["weight_decay"]
            )
        elif hyperparams["optimizer"] == "SGD":
            optimizer = optim.SGD(
                model.parameters(),
                lr=hyperparams["learning_rate"],
                weight_decay=hyperparams["weight_decay"],
                momentum=0.9
            )
        
        return optimizer
    
    def create_scheduler(self, optimizer, hyperparams):
        """Create learning rate scheduler"""
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=hyperparams["scheduler_factor"],
            patience=hyperparams["scheduler_patience"],
            verbose=False
        )
        return scheduler
    
    def create_datasets(self, hyperparams):
        """Create train and validation datasets"""
        # Generate seeds for reproducibility (only for synthetic data models)
        train_seeds = None
        val_seeds = None
        
        if self.toy_model in ["scale_mod", "simple_scaling"]:
            train_seeds = [np.random.randint(0, 1000000) for _ in range(self.train_size)]
            val_seeds = [np.random.randint(0, 1000000) for _ in range(self.val_size)]
        
        # NOTE: normalize=False because data is pre-normalized before creating image_dict
        train_dataset = SimpleDataset(
            num_samples=self.train_size if self.toy_model in ["scale_mod", "simple_scaling"] else None,
            toy_model=self.toy_model,
            normalize=False,  # Data already normalized
            input_mean=self.input_mean,
            input_std=self.input_std,
            target_mean=self.target_mean,
            target_std=self.target_std,
            seeds=train_seeds,
            dataset_type="train",
            image_dict=self.image_dict
        )
        
        val_dataset = SimpleDataset(
            num_samples=self.val_size if self.toy_model in ["scale_mod", "simple_scaling"] else None,
            toy_model=self.toy_model,
            normalize=False,  # Data already normalized
            input_mean=self.input_mean,
            input_std=self.input_std,
            target_mean=self.target_mean,
            target_std=self.target_std,
            seeds=val_seeds,
            dataset_type="valid",
            image_dict=self.image_dict
        )
        
        return train_dataset, val_dataset
    
    def train_model(self, model, train_loader, val_loader, optimizer, scheduler, device, hyperparams):
        """Train the model and return validation loss"""
        model.train()
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        
        # Progress bar for epochs
        epoch_pbar = tqdm(range(self.n_epochs), desc=f"Trial {trial.number if 'trial' in locals() else 'Training'}", leave=False)
        
        for epoch in epoch_pbar:
            # Training phase
            model.train()
            batch_train_losses = []
            
            # Progress bar for training batches
            train_pbar = tqdm(train_loader, desc=f"Train Epoch {epoch+1}", leave=False)
            for x, y in train_pbar:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                
                pred = model(x)
                loss = nn.functional.mse_loss(pred, y)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                batch_train_losses.append(loss.item())
                train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_train_loss = np.mean(batch_train_losses)
            train_losses.append(avg_train_loss)
            
            # Validation phase
            model.eval()
            batch_val_losses = []
            
            with torch.no_grad():
                # Progress bar for validation batches
                val_pbar = tqdm(val_loader, desc=f"Val Epoch {epoch+1}", leave=False)
                for x, y in val_pbar:
                    x, y = x.to(device), y.to(device)
                    pred = model(x)
                    loss = nn.functional.mse_loss(pred, y)
                    batch_val_losses.append(loss.item())
                    val_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_val_loss = np.mean(batch_val_losses)
            val_losses.append(avg_val_loss)
            
            # Update epoch progress bar with current losses
            epoch_pbar.set_postfix({
                'train_loss': f'{avg_train_loss:.4f}',
                'val_loss': f'{avg_val_loss:.4f}',
                'best_val': f'{best_val_loss:.4f}'
            })
            
            # Update best validation loss
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
            
            # Update learning rate scheduler
            scheduler.step(avg_val_loss)
            
            # Early stopping if validation loss doesn't improve for too long
            if epoch > 10 and avg_val_loss > best_val_loss * 1.1:
                logger.info(f"Early stopping at epoch {epoch}")
                break
        
        return best_val_loss, train_losses, val_losses
    
    def __call__(self, trial):
        """
        Main objective function for Optuna optimization.
        This is what Optuna will call to evaluate each trial.
        """
        try:
            # Suggest hyperparameters for this trial
            hyperparams = self.suggest_hyperparameters(trial)
            
            # Create model, optimizer, and scheduler
            model, device = self.create_model(hyperparams)
            optimizer = self.create_optimizer(model, hyperparams)
            scheduler = self.create_scheduler(optimizer, hyperparams)
            
            # Create datasets and data loaders
            train_dataset, val_dataset = self.create_datasets(hyperparams)
            train_loader = DataLoader(train_dataset, batch_size=hyperparams["batch_size"], shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=hyperparams["batch_size"], shuffle=False)
            
            # Train the model
            best_val_loss, train_losses, val_losses = self.train_model(
                model, train_loader, val_loader, optimizer, scheduler, device, hyperparams
            )
            
            # Log trial results
            logger.info(f"Trial {trial.number}: Best val loss = {best_val_loss:.6f}")
            
            # Report intermediate values (useful for pruning)
            for epoch, (train_loss, val_loss) in enumerate(zip(train_losses, val_losses)):
                trial.report(val_loss, epoch)
                
                # Prune if the trial is not promising
                if trial.should_prune():
                    raise optuna.TrialPruned()
            
            return best_val_loss
            
        except optuna.TrialPruned:
            # Re-raise pruning exceptions (these are expected)
            raise
        except Exception as e:
            logger.error(f"Trial {trial.number} failed with parameters: {trial.params if hasattr(trial, 'params') else 'N/A'} because of the following error: {str(e)}")
            # Return a high value instead of infinity to avoid breaking the optimization
            return 1000.0

def run_optuna_optimization(train_size, val_size, toy_model="DustFilaments", 
                           image_dict=None, init_weights_stats=None, n_trials=100):
    """
    Run Optuna hyperparameter optimization for U-Net.
    
    Args:
        train_size: Number of training samples
        val_size: Number of validation samples
        toy_model: Type of toy model ("DustFilaments", "scale_mod", etc.)
        image_dict: Pre-loaded data dictionary (for DustFilaments)
        init_weights_stats: Initialization statistics
        n_trials: Number of optimization trials
    """
    
    # Create objective function
    objective = OptunaUNetObjective(
        train_size=train_size,
        val_size=val_size,
        toy_model=toy_model,
        image_dict=image_dict,
        init_weights_stats=init_weights_stats,
        n_epochs=50,  # Reduced for faster optimization
        max_trials=n_trials,
        study_name=f"unet_optimization_{toy_model}"
    )
    
    # Create Optuna study with SQLite storage
    storage_path = 'sqlite:///./database.db'
    study = optuna.create_study(
        direction="minimize",  # Minimize validation loss
        study_name=objective.study_name,
        storage=storage_path,  # Use SQLite database storage
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=10,
            interval_steps=1
        )
    )
    
    # Run optimization with progress bar
    logger.info(f"Starting Optuna optimization with {n_trials} trials...")
    
    # Create a progress bar for trials
    with tqdm(total=n_trials, desc="Optuna Trials", unit="trial") as pbar:
        def objective_with_progress(trial):
            result = objective(trial)
            pbar.update(1)
            
            # Safely get best value - handle case when no successful trials exist yet
            try:
                if study.trials and any(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials):
                    best_loss = f'{study.best_value:.6f}'
                else:
                    best_loss = 'N/A'
            except (ValueError, AttributeError):
                best_loss = 'N/A'
            
            pbar.set_postfix({'best_loss': best_loss})
            return result
        
        study.optimize(objective_with_progress, n_trials=n_trials, timeout=None)
    
    # Print best results
    logger.info("Optimization completed!")
    logger.info(f"Best trial: {study.best_trial.number}")
    logger.info(f"Best validation loss: {study.best_trial.value:.6f}")
    logger.info("Best hyperparameters:")
    for key, value in study.best_trial.params.items():
        logger.info(f"  {key}: {value}")
    
    # Save results
    save_optimization_results(study, objective.output_dir, toy_model)
    
    return study, objective

def save_optimization_results(study, output_dir, toy_model):
    """Save optimization results to files"""
    
    # Save best parameters
    best_params_file = os.path.join(output_dir, f"best_params_{toy_model}.json")
    with open(best_params_file, 'w') as f:
        json.dump(study.best_trial.params, f, indent=2)
    
    # Save all trials
    trials_file = os.path.join(output_dir, f"all_trials_{toy_model}.json")
    trials_data = []
    for trial in study.trials:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            trials_data.append({
                "number": trial.number,
                "value": trial.value,
                "params": trial.params,
                "duration": trial.duration.total_seconds()
            })
    
    with open(trials_file, 'w') as f:
        json.dump(trials_data, f, indent=2)
    
    # Create optimization plots
    create_optimization_plots(study, output_dir, toy_model)
    
    logger.info(f"Results saved to {output_dir}")

def create_optimization_plots(study, output_dir, toy_model):
    """Create visualization plots for optimization results"""
    
    # Plot optimization history
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Optimization history
    plt.subplot(2, 2, 1)
    optuna.visualization.matplotlib.plot_optimization_history(study)
    plt.title("Optimization History")
    
    # Plot 2: Parameter importance
    plt.subplot(2, 2, 2)
    try:
        optuna.visualization.matplotlib.plot_param_importances(study)
        plt.title("Parameter Importance")
    except:
        plt.text(0.5, 0.5, "Parameter importance not available", 
                ha='center', va='center', transform=plt.gca().transAxes)
    
    # Plot 3: Parameter relationships
    plt.subplot(2, 2, 3)
    try:
        optuna.visualization.matplotlib.plot_parallel_coordinate(study)
        plt.title("Parameter Relationships")
    except:
        plt.text(0.5, 0.5, "Parallel coordinate plot not available", 
                ha='center', va='center', transform=plt.gca().transAxes)
    
    # Plot 4: Parameter contour
    plt.subplot(2, 2, 4)
    try:
        # Plot the two most important parameters
        param_names = list(study.best_trial.params.keys())
        if len(param_names) >= 2:
            optuna.visualization.matplotlib.plot_contour(study, 
                                                       params=[param_names[0], param_names[1]])
            plt.title(f"Contour: {param_names[0]} vs {param_names[1]}")
    except:
        plt.text(0.5, 0.5, "Contour plot not available", 
                ha='center', va='center', transform=plt.gca().transAxes)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"optimization_plots_{toy_model}.png"), dpi=300)
    plt.close()

def train_best_model(study, objective, train_size, val_size, toy_model, 
                    image_dict=None, init_weights_stats=None, full_epochs=200):
    """
    Train the best model found by Optuna with full training.
    
    This is PHASE 2 of the two-step training process:
    - PHASE 1: Optimization phase (fast trials with 50 epochs each)
    - PHASE 2: Full training phase (complete training with 100+ epochs)
    
    This function implements PHASE 2, taking the best hyperparameters
    found during the optimization phase and training the model to completion.
    
    Args:
        study: Optuna study object containing optimization results
        objective: OptunaUNetObjective object
        train_size: Training dataset size
        val_size: Validation dataset size
        toy_model: Type of toy model
        image_dict: Pre-loaded data
        init_weights_stats: Initialization statistics
        full_epochs: Number of epochs for full training (default: 200)
    """
    
    logger.info("Training best model with full training...")
    
    # Get best hyperparameters
    best_params = study.best_trial.params
    
    # Create model with best parameters
    model, device = objective.create_model(best_params)
    optimizer = objective.create_optimizer(model, best_params)
    scheduler = objective.create_scheduler(optimizer, best_params)
    
    # Create datasets
    train_dataset, val_dataset = objective.create_datasets(best_params)
    train_loader = DataLoader(train_dataset, batch_size=best_params["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=best_params["batch_size"], shuffle=False)
    
    # Train with full epochs (override n_epochs for full training)
    original_n_epochs = objective.n_epochs
    objective.n_epochs = full_epochs
    
    logger.info(f"Training best model for {full_epochs} epochs...")
    best_val_loss, train_losses, val_losses = objective.train_model(
        model, train_loader, val_loader, optimizer, scheduler, device, best_params
    )
    
    # Restore original n_epochs
    objective.n_epochs = original_n_epochs
    
    # Save the best model
    model_save_path = os.path.join(objective.output_dir, f"best_optimized_model_{toy_model}.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'best_val_loss': best_val_loss,
        'hyperparameters': best_params,
        'train_losses': train_losses,
        'val_losses': val_losses
    }, model_save_path)
    
    logger.info(f"Best optimized model saved to {model_save_path}")
    logger.info(f"Final validation loss: {best_val_loss:.6f}")
    
    return model, best_val_loss, train_losses, val_losses

if __name__ == "__main__":
    # Example usage for DustFilaments
    input_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/calibrated_all_patches_small.npy"
    target_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/calibrated_all_patches_large.npy"
    init_weights_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/dust_filaments_statistics.npz"
    
    # Load data
    input_patches = np.load(input_file)
    target_patches = np.load(target_file)
    
    # Organize data
    image_dict = organize_numpy_arrays(
        input_data=input_patches,
        target_data=target_patches,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        random_state=42
    )
    
    # Load initialization statistics
    npz_data = np.load(init_weights_file)
    stats_dict = {
        "train_x_mean": float(npz_data['train_x_mean']),
        "train_x_std": float(npz_data['train_x_std']),
        "train_y_mean": float(npz_data['train_y_mean']),
        "train_y_std": float(npz_data['train_y_std'])
    }
    
    # Save as pickle
    pickle_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/dust_filaments_statistics.pkl"
    with open(pickle_file, 'wb') as f:
        pickle.dump(stats_dict, f)
    
    # Run optimization
    study, objective = run_optuna_optimization(
        train_size="full_dataset",
        val_size="full_dataset", 
        toy_model="DustFilaments",
        image_dict=image_dict,
        init_weights_stats=pickle_file,
        n_trials=50  # Adjust based on your computational budget
    )
    
    # Train best model with full training
    best_model, final_loss, train_losses, val_losses = train_best_model(
        study, objective, "full_dataset", "full_dataset", "DustFilaments",
        image_dict=image_dict, init_weights_stats=pickle_file, full_epochs=200
    ) 