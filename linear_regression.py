import argparse
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="librosa")
import lightning as L

class SyntheticRegressionData(L.LightningDataModule):
    def __init__(self, overfit: bool = False, noise: float = 0.01):
        super().__init__()
        self.save_hyperparameters()
        self.overfit = overfit
        
        if overfit:
            self.num_train = 20
            self.num_val = 100
            self.batch_size = 10
            self.num_features = 200
            # High-dimensional sparse weights
            self.true_w = torch.zeros(self.num_features, 1)
            self.true_w[:4] = torch.tensor([[5.0], [-3.4], [2.6], [8.0]])
        else:
            self.num_train = 3000
            self.num_val = 1000
            self.batch_size = 32
            self.num_features = 10
            # Standard weights
            self.true_w = torch.tensor([[2.0], [-3.4], [5.6], [34.0], [-1.5], [8.2], [-0.9], [12.1], [4.4], [-7.3]])
            
        self.true_b = 4.2
        
        n = self.num_train + self.num_val
        self.x = torch.randn(n, self.num_features)
        noise_tensor = torch.randn(n, 1) * noise
        self.y = self.x @ self.true_w + self.true_b + noise_tensor

    def get_dataloader(self, train):
        if train:
            x_subset = self.x[:self.num_train]
            y_subset = self.y[:self.num_train]
        else:
            x_subset = self.x[self.num_train:]
            y_subset = self.y[self.num_train:]
        
        dataset = TensorDataset(x_subset, y_subset)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=train)

    
    def train_dataloader(self):
        return self.get_dataloader(train=True)
    
    def val_dataloader(self):
        return self.get_dataloader(train=False)
        

class LinearRegression(L.LightningModule):
    def __init__(self, in_features: int, lr: float, sigma: float = 0.01):
        super().__init__()
        self.save_hyperparameters()
        self.w = nn.Parameter(torch.normal(0, sigma, (in_features, 1)))
        self.b = nn.Parameter(torch.zeros(1))
        
    
    def forward(self, x):
        return x @ self.w + self.b

    
    def loss(self, y_hat, y):
        return nn.functional.mse_loss(y_hat, y)
    
    def training_step(self, batch):
        x, y = batch
        return self.loss(self(x), y)

    def validation_step(self, batch):
        x, y = batch
        return self.loss(self(x), y)
    
    def configure_optimizers(self):
        return SGD([self.w, self.b], self.hparams.lr)
    
    
class SGD:
    
    def __init__(self, params, lr):
        self.params = list(params)
        self.lr = lr

    def step(self):
        with torch.no_grad():
            for param in self.params:
                if param.grad is not None:
                    param -= self.lr * param.grad

    def zero_grad(self):
        for param in self.params:
            if param.grad is not None:
                param.grad.zero_()


class Trainer:
    def __init__(self, max_epochs:int):
        self.max_epochs = max_epochs

    def fit_epoch(self, model, train_dataloader, val_dataloader, optim):
        model.train()
        train_loss_total = 0.0
        num_train_batches = 0
        
        for batch in train_dataloader:
            loss = model.training_step(batch)
            optim.zero_grad()
            loss.backward()
            optim.step()
            train_loss_total += loss.item()
            num_train_batches += 1
            
        avg_train_loss = train_loss_total / num_train_batches
        
        avg_val_loss = None
        if val_dataloader is None:
            return avg_train_loss, avg_val_loss
        
        model.eval()
        val_loss_total = 0.0
        num_val_batches = 0
        
        for batch in val_dataloader:
            with torch.no_grad():
                val_loss = model.validation_step(batch)
                val_loss_total += val_loss.item()
                num_val_batches += 1
                
        avg_val_loss = val_loss_total / num_val_batches
        return avg_train_loss, avg_val_loss
                
    def fit(self, model, datamodule):
        train_dataloader = datamodule.train_dataloader()
        val_dataloader = datamodule.val_dataloader()
        optim = model.configure_optimizers()        
        
        train_losses, val_losses = [], []
        for epoch in range(self.max_epochs):
            train_loss, val_loss = self.fit_epoch(model, train_dataloader, val_dataloader, optim)
            train_losses.append(train_loss)
            if val_loss is not None:
                val_losses.append(val_loss)
            print(f"Epoch {epoch + 1:03d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            
        return train_losses, val_losses
            

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a custom linear regression model.")
    parser.add_argument("--overfit", action="store_true", help="Run the model in overfit mode (small dataset, high features).")
    parser.add_argument("--weight_decay", action="store_true", help = "use weight decay")
    args = parser.parse_args()
    

    OVERFIT_MODE = args.overfit
    WEIGHT_DECAY = args.weight_decay
    
    data = SyntheticRegressionData(overfit=OVERFIT_MODE)
    print('features:', data.x[0],'\nlabel:', data.y[0])
    X, y = next(iter(data.train_dataloader()))
    print(X.shape, y.shape)
    
    lr = 1e-4
    max_epochs = 300
    
    model = LinearRegression(in_features=data.num_features, lr=lr)
    trainer = Trainer(max_epochs=max_epochs)
    train_losses, val_losses = trainer.fit(model, data)
    print(f"\nTrue w (first 5): {data.true_w[:5].squeeze().numpy()}")
    print(f"Est w (first 5):  {model.w[:5].detach().squeeze().numpy()}")
    
    if OVERFIT_MODE:
        print(f"Est w (last 5):   {model.w[-5:].detach().squeeze().numpy()} <-- Notice how high the noise weights are!")
    print(f"\nTrue b: {data.true_b}, Estimated b: {model.b.detach().item():.4f}")

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, trainer.max_epochs + 1), train_losses, label='Train Loss', marker='o')
    plt.plot(range(1, trainer.max_epochs + 1), val_losses, label='Validation Loss', marker='x')
    plt.xlabel('Epochs')
    plt.ylabel('MSE Loss')
    plt.title('Training and Validation Loss Curve')
    plt.legend()
    plt.grid(True)
    plt.show()
