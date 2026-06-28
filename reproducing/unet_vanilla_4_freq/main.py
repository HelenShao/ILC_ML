from common_vars import *
import os
import pickle
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.loggers import TensorBoardLogger
from model import LightningUNET
from data import CMBDataModule, organize_data_4

######################## wandb ########################
from pytorch_lightning.loggers.wandb import WandbLogger  
import wandb 
os.environ["WANDB_API_KEY"] = "d6b7ac1eb1ac8cbae44c29df085b35e6ac3b339e"
os.environ["WANDB_MODE"] = "offline"

CHECKPOINT_PATH = "./checkpoints"
PROJECT_NAME = "unet_vanilla"

# Directory name
directory = f'/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq'
check_mkdir(directory)

def train_unet(config, use_wandb=True):
    # Logger setup
    logger = TensorBoardLogger(f"{directory}/tb_logs", name=PROJECT_NAME)

    if use_wandb:
        # Initialize Wandb logger only if the flag is True
        wandb_logger = WandbLogger(project=PROJECT_NAME)  
        wandb_logger.log_hyperparams(config)  # Log hyperparameters to Wandb
        logger = [wandb_logger, logger]  # Log to both TensorBoard and Wandb
    else:
        logger = [logger]  # Only use TensorBoard logger

    # Load data
    dataset_path = config["dataset_path"]
    try:
        with open(dataset_path, 'rb') as file:
            X_Y_dataset = pickle.load(file)
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file not found at {dataset_path}")

    data_splits = organize_data_4(freq_names, X_Y_dataset, train_ratio=0.8)

    # Initialize DataModule
    data_module = CMBDataModule(data_splits=data_splits, batch_size=config["batch_size"])

    checkpoint_callback = ModelCheckpoint(
        monitor='val_loss',  # Metric to monitor for saving checkpoints
        dirpath='checkpoints',  # Directory to save checkpoints
        filename='{epoch:02d}-{val_loss:.2f}',  # Filename format
        save_top_k=3,  # Save the top 3 models based on monitored metric
        mode='min'  # Minimize the validation loss
    )

    # Create a PyTorch Lightning trainer
    trainer = pl.Trainer(
        default_root_dir=os.path.join(CHECKPOINT_PATH, PROJECT_NAME),
        accelerator="auto",
        devices=1,
        max_epochs=config["max_epochs"],
        logger=logger,  # Log using the selected logger(s)
        callbacks=[
            checkpoint_callback,
            LearningRateMonitor("epoch"),
        ],
    )

    # Initialize model
    model = LightningUNET(
        in_channels=config["in_channels"],
        out_channels=config["out_channels"],
        feature_dims=config["feature_dims"],
    )

    # Configure the optimizer with tunable hyperparameters
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
        return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": "val_loss"}

    model.configure_optimizers = configure_optimizers.__get__(model)

    # Train the model
    trainer.fit(model, data_module)

    # Evaluate the model
    test_results = trainer.test(model, datamodule=data_module)

    return model, test_results

if __name__ == "__main__":
    config = {
        "batch_size": 32,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "max_epochs": 500,
        "in_channels": 4,
        "out_channels": 1,
        "feature_dims": [32, 64, 128, 256, 512, 1024],
        "dataset_path": f'{directory}/X_Y_dataset_nside_2048.pkl',
    }

    # Set use_wandb flag (True to use Wandb, False to disable it)
    use_wandb = False  # Change to False if you want to disable Wandb logging

    model, results = train_unet(config, use_wandb)

    print("Training complete. Results:", results)
