# 🔥 PyroGAN - Deep Convolutional GAN for Image Generation

## 📋 Project Overview
PyroGAN is a comprehensive and easy-to-use Deep Convolutional Generative Adversarial Network (DCGAN) implementation in PyTorch for high-quality image generation. Built with clean architecture and modular design, it includes generator and discriminator networks, real-time training visualization, multiple dataset support, and model persistence capabilities. The system supports both training from scratch and generating images from pre-trained models with extensive customization options.

## 🎯 Objectives
- Create realistic synthetic images from random noise using adversarial training
- Implement DCGAN architecture following best practices and stable training techniques
- Support multiple popular datasets (CIFAR-10, MNIST, CelebA) with flexible data loading
- Provide real-time training monitoring with loss visualization and image progression
- Enable model saving/loading functionality for reproducibility and deployment
- Offer configurable hyperparameters for different training scenarios and datasets

## 📊 Dataset Information
| Attribute | Details |
|-----------|---------|
| **Supported Datasets** | CIFAR-10, MNIST, CelebA (ImageFolder format) |
| **Input Format** | RGB images, automatic preprocessing and normalization |
| **Output Size** | 64x64 RGB images (configurable) |
| **Processing** | Automatic download (CIFAR-10, MNIST), batch processing |
| **Normalization** | Pixel values normalized to [-1, 1] range using (0.5, 0.5, 0.5) mean/std |

## 🔧 Technical Implementation

### 📌 Network Architectures
- **Generator Network**: Transposed convolutional layers with batch normalization and ReLU activations
- **Discriminator Network**: Convolutional layers with batch normalization and LeakyReLU activations
- **Latent Space**: 100-dimensional noise vectors as input to generator
- **Architecture**: Deep convolutional design without fully connected layers (except output)
- **Activation Functions**: Tanh for generator output, Sigmoid for discriminator output

### 🧹 Data Preprocessing
**Preprocessing Pipeline:**
- Automatic image resizing to 64x64 resolution
- Center cropping for consistent aspect ratios
- Tensor conversion with normalization to [-1, 1] range
- RGB channel handling for grayscale datasets (MNIST)
- Batch loading with configurable batch size and data shuffling

### ⚙️ Training Architecture
**Adversarial Training Process:**
1. **Discriminator Training**: Maximize log(D(x)) + log(1 - D(G(z)))
   - Train on real images with real labels
   - Train on fake images (from generator) with fake labels
   - Update discriminator weights

2. **Generator Training**: Maximize log(D(G(z)))
   - Generate fake images from random noise
   - Train to fool discriminator (fake images labeled as real)
   - Update generator weights

3. **Training Features**:
   - Binary cross-entropy loss for adversarial training
   - Adam optimizer with β1=0.5, β2=0.999
   - Proper weight initialization (Normal distribution)
   - Learning rate scheduling and monitoring

### 📏 Training Features
**Monitoring and Visualization:**
- Real-time loss tracking for both generator and discriminator
- Progressive image generation visualization during training
- Training statistics display (D(x), D(G(z)) values)
- Fixed noise vectors for consistent progress tracking

**Model Management:**
- Automatic model saving after training completion
- Load pre-trained models for inference
- Generate new images from saved generators
- Configurable hyperparameters and training settings

## 📊 Visualizations
- **Loss Curves**: Real-time generator and discriminator loss plotting
- **Training Progress**: Image quality progression throughout training epochs
- **Generated Samples**: Grid display of synthetic images with customizable count
- **Comparison View**: Side-by-side real vs generated image comparison

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Required libraries: PyTorch, torchvision, matplotlib, numpy

### Installation
1. Clone the repository:
```bash
git clone https://github.com/zubair-csc/PyroGAN.git
cd PyroGAN
```

2. Install required libraries:
```bash
pip install torch torchvision matplotlib numpy
```

### Dataset Setup
Datasets are automatically downloaded:
- **CIFAR-10**: Automatically downloaded to `./data` directory
- **MNIST**: Automatically downloaded and converted to 3-channel format
- **CelebA**: Requires manual download and placement in `./data` directory

### Running the Training
Execute the Python script:
```python
python dcgan_implementation.py
```

This will:
- Load CIFAR-10 dataset automatically
- Initialize generator and discriminator networks
- Train the DCGAN for specified epochs
- Display training progress and loss curves
- Save trained models and generate sample images

## 📈 Usage Examples

### Basic Training
```python
# Load dataset and train
dataloader = load_data('CIFAR10')
generator, discriminator, img_list, G_losses, D_losses = train_dcgan(dataloader, num_epochs=25)
```

### Generate New Images
```python
# Generate images from trained model
generate_new_images(generator, num_images=25)
```

### Custom Dataset Training
```python
# Train on MNIST dataset
dataloader = load_data('MNIST')
generator, discriminator, _, _, _ = train_dcgan(dataloader, num_epochs=30)
```

### Load Pre-trained Model
```python
# Load and use saved generator
loaded_generator = load_and_generate('generator.pth')
```

### Custom Hyperparameters
```python
# Modify hyperparameters before training
batch_size = 128
lr = 0.0001
num_epochs = 50

# Then run training with modified parameters
```

## 🔮 Future Enhancements
- Progressive GAN implementation for higher resolution images
- Conditional GAN support for class-specific generation
- Wasserstein GAN with gradient penalty (WGAN-GP) implementation
- Integration with Weights & Biases for advanced experiment tracking
- Multi-GPU training support for faster convergence
- Advanced data augmentation techniques during training
- FID and IS metrics for quantitative evaluation
- Web interface for interactive image generation

## 🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## 🙌 Acknowledgments
- **PyTorch** for the deep learning framework
- **torchvision** for dataset handling and image utilities
- **DCGAN Paper** by Radford et al. for the original architecture
- Open source community for continuous support and inspiration

## 📞 Contact
Zubair - [GitHub Profile](https://github.com/zubair-csc)

Project Link: [https://github.com/zubair-csc/016-PyroGAN](https://github.com/zubair-csc/016-PyroGAN)

⭐ Star this repository if you found it helpful!
