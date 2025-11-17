import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os # Import os module
import matplotlib.pyplot as plt # Import for visualization
import numpy as np # Import numpy
import argparse # Import argparse for command-line arguments
# from mpl_toolkits.mplot3d import Axes3D # Potentially for 3D latent space, but not used now

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
latent_dim = 10
num_epochs = 2 # Base epochs for initial training
batch_size = 128
learning_rate = 1e-3

# Parse command-line arguments
parser = argparse.ArgumentParser(description='MNIST Autoencoder Training')
parser.add_argument('--additional-epochs', type=int, default=0,
                    help='Number of additional epochs to train the model (default: 0)')
args = parser.parse_args()

# MNIST dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(root='./mnist_data', train=True, transform=transform, download=True)
test_dataset = datasets.MNIST(root='./mnist_data', train=False, transform=transform, download=True)

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

# Autoencoder model
class Autoencoder(nn.Module):
    def __init__(self, latent_dim):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, latent_dim),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 28 * 28),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

model = Autoencoder(latent_dim).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Check if a saved model exists
model_path = 'autoencoder_model.pth'
current_epochs = 0

if os.path.exists(model_path):
    print(f"Loading pre-trained model from {model_path}")
    model.load_state_dict(torch.load(model_path))
    model.eval() # Set model to evaluation mode
    if args.additional_epochs > 0:
        print(f"Training for an additional {args.additional_epochs} epochs.")
        current_epochs = args.additional_epochs
else:
    print("No pre-trained model found, starting initial training.")
    current_epochs = num_epochs

if current_epochs > 0:
    for epoch in range(current_epochs):
        for batch_idx, (data, _) in enumerate(train_loader):
            data = data.to(device)
            
            # Forward pass
            outputs = model(data)
            loss = criterion(outputs, data.view(-1, 28 * 28))
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if (batch_idx + 1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{current_epochs}], Batch [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}')

    print(f"Training finished ({current_epochs} epochs).")
    # Save the model checkpoint after (re)training
    torch.save(model.state_dict(), model_path)
else:
    print("No training performed (model loaded and no additional epochs specified).")

# Visualize hidden vectors, input and reconstructed images on a single plot
model.eval() # Ensure model is in eval mode for inference
sampled_data_for_viz = {i: {'input': None, 'encoded': None, 'reconstructed': None} for i in range(10)}

with torch.no_grad():
    for data, labels in test_loader:
        data = data.to(device)
        labels = labels.to(device)
        
        # Get encoded and reconstructed outputs
        encoded = model.encoder(data.view(-1, 28 * 28))
        reconstructed = model(data)
        
        # Sample one example for each digit 0-9
        for i in range(10):
            if sampled_data_for_viz[i]['input'] is None:
                mask = (labels == i)
                if mask.any():
                    idx = torch.where(mask)[0][0]
                    sampled_data_for_viz[i]['input'] = data[idx].cpu().numpy()
                    sampled_data_for_viz[i]['encoded'] = encoded[idx].cpu().numpy()
                    sampled_data_for_viz[i]['reconstructed'] = reconstructed[idx].cpu().numpy()
        
        # Break if we have samples for all digits
        if all(sampled_data_for_viz[i]['input'] is not None for i in range(10)):
            break

# Create a single plot with 3 rows (input, hidden, reconstructed) and 10 columns (digits 0-9)
fig, axes = plt.subplots(3, 10, figsize=(20, 6))
fig.suptitle('Autoencoder Visualization: Input, Latent Vector, and Reconstruction', fontsize=16)

for i in range(10): # Iterate through digits 0-9
    input_img = sampled_data_for_viz[i]['input']
    encoded_vec = sampled_data_for_viz[i]['encoded']
    reconstructed_img = sampled_data_for_viz[i]['reconstructed']

    if input_img is not None:
        # Input Image (Row 0)
        axes[0, i].imshow(input_img.reshape(28, 28), cmap='gray')
        axes[0, i].set_title(f'Input {i}', fontsize=8)
        axes[0, i].axis('off')

        # Hidden Vector (Row 1)
        axes[1, i].bar(np.arange(latent_dim), encoded_vec, color='skyblue')
        axes[1, i].set_title(f'Latent {i}', fontsize=8)
        axes[1, i].axis('off')
        
        # Reconstructed Image (Row 2)
        axes[2, i].imshow(reconstructed_img.reshape(28, 28), cmap='gray')
        axes[2, i].set_title(f'Recon {i}', fontsize=8)
        axes[2, i].axis('off')
    else:
        # Handle cases where a digit might not be found (unlikely for MNIST test set)
        axes[0, i].set_title(f'Input {i} (N/A)', fontsize=8)
        axes[0, i].axis('off')
        axes[1, i].set_title(f'Latent {i} (N/A)', fontsize=8)
        axes[1, i].axis('off')
        axes[2, i].set_title(f'Recon {i} (N/A)', fontsize=8)
        axes[2, i].axis('off')

plt.tight_layout(rect=[0, 0.03, 1, 0.9]) # Adjust rect to make space for suptitle
plt.savefig('autoencoder_visualization.png')
plt.show()