import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchmetrics.functional import accuracy, f1_score
import torch_optimizer as optim
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

class DoubleConv(nn.Module):
    """Double Convolutional block in UNET"""

    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.model(x)
        
class UNET(nn.Module):
    def __init__(self, in_channels, out_channels, feature_dims=[32, 64, 128, 256, 512, 1024]):
        super(UNET, self).__init__()
        self.downsamplings = nn.ModuleList()
        self.upsamplings = nn.ModuleList()
        self.transposes = nn.ModuleList()
        self.pooling = nn.AvgPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConv(feature_dims[-1], feature_dims[-1] * 2)
        self.final = nn.Conv2d(feature_dims[0], out_channels, kernel_size=1)

        # downward part
        for feature_dim in feature_dims:
            self.downsamplings.append(DoubleConv(in_channels, feature_dim))
            in_channels = feature_dim

        # upward part, reverse feature_dims
        for feature_dim in feature_dims[::-1]:
            self.transposes.append(
                nn.ConvTranspose2d(
                    feature_dim * 2, feature_dim, kernel_size=2, stride=2
                )
            )
            self.upsamplings.append(DoubleConv(feature_dim * 2, feature_dim))

    def forward(self, x):
        skip_connections = []

        for downsampling in self.downsamplings:
            x = downsampling(x)
            skip_connections.append(x)
            x = self.pooling(x)

        x = self.bottleneck(x)

        skip_connections = skip_connections[::-1]

        for idx, (transpose, upsampling) in enumerate(
            zip(self.transposes, self.upsamplings)
        ):
            x = transpose(x)

            # to handle odd size after pooling
            if x.shape != skip_connections[idx].shape:
                x = TF.resize(x, size=skip_connections[idx].shape[2:])

            x = torch.concat((skip_connections[idx], x), dim=1)
            x = upsampling(x)

        return self.final(x)

class LightningUNET(pl.LightningModule):
    def __init__(self, in_channels, out_channels, feature_dims):
        super(LightningUNET, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.feature_dims = feature_dims
        self.model = UNET(self.in_channels, self.out_channels, self.feature_dims)

        # Example input array needed for visualizing the graph of the network
        self.example_input_array = torch.zeros(1, in_channels, 256, 256, dtype=torch.float32)

    def forward(self, x):
        return self.model(x)

    def log_input_images(self, inputs, epoch):
        # Assuming inputs have shape (batch_size, 4, H, W)
        for channel_idx in range(4):
            # Log each channel separately
            channel_image = inputs[:, channel_idx, :, :].unsqueeze(1)  # Extract one channel
            grid = make_grid(channel_image)  # Create a grid of the channel images
            self.logger.experiment.add_image(f'input_channel_{channel_idx+1}', grid, epoch)

    def log_output_images(self, outputs, targets, epoch):
        # Assuming outputs and targets have shape (batch_size, 1, H, W)
        output_grid = make_grid(outputs)  # Create grid for output (single-channel)
        self.logger.experiment.add_image('predicted_output', output_grid, epoch)

        target_grid = make_grid(targets)  # Create grid for target (single-channel)
        self.logger.experiment.add_image('target_output', target_grid, epoch)

    def loss_func(self, true, pred_residuals):
        epsilon = 1e-6
        N = torch.abs(torch.sum(true, dim=(2, 3))) + epsilon # this normalization could lead to large neg. values
        pixel_sum = torch.sum((true - pred_residuals)**2, dim=(2,3))
        #loss = torch.sum(pixel_sum/N, dim=0)
        #return loss#.mean()
        per_sample_loss = torch.sum(pixel_sum / N, dim=1)  # Compute loss for each sample
        mean_loss = per_sample_loss.mean()  # Average across samples in batch
        return mean_loss
        
    def evaluate(self, batch, stage=None):
        # x = (batch_size, in_channels, height, width)
        x, y = batch
        x = x.to(self.device) 
        y = y.to(self.device)
        pred_residuals = self.forward(x)
        loss = self.loss_func(y, pred_residuals)

        if stage is not None:
            self.log(f"{stage}_loss", loss, prog_bar=True)
            #self.log(f"{stage}_acc", acc, prog_bar=True)
            #self.log(f"{stage}_f1", f1, prog_bar=True)

    def training_step(self, batch, batch_idx):
        x, y = batch
        x = x.to(self.device)  
        y = y.to(self.device)
        pred_residuals = self.forward(x)
        loss = self.loss_func(y, pred_residuals)
        
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        # Log the first image in the batch
        # if batch_idx == 0:  # Log only the first batch
        #     grid = torchvision.utils.make_grid(x)
        #     self.logger.experiment.add_image('input_images', grid, self.current_epoch)

        # Log input images (individual channels) and output images
        self.log_input_images(x, self.current_epoch)
        self.log_output_images(pred_residuals, y, self.current_epoch)
    
        return loss

    def validation_step(self, batch, batch_idx):
        self.evaluate(batch, "val")

    def test_step(self, batch, batch_idx):
        self.evaluate(batch, "test")

    def predict_step(self, batch, batch_idx):
        x, y = batch
        x = x.to(self.device)  
        y = y.to(self.device)
        pred_residuals = self.forward(x)
        return pred_residuals

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)
        # optim.Shampoo(self.parameters(), lr=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50) # T_max = max number of epochs
        return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": "val_loss"}

# trainer = pl.Trainer(gradient_clip_val=1.0, callbacks=[pl.callbacks.EarlyStopping(monitor="val_loss", patience=5)])