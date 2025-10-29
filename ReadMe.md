# Foundations of Deep Learning with PyTorch
![alt text](activations.png)

## Overview

This repository contains a series of Jupyter notebooks designed to provide a comprehensive, hands-on introduction to the fundamental concepts of deep learning using PyTorch. The project guides you from the absolute basics of tensors to building, training, and evaluating your first Multi-Layer Perceptron (MLP).

The entire learning journey is framed around a practical, real-world case study: **predicting the compressive strength of concrete**, using a well-known dataset from the UCI Machine Learning Repository.

## Key Concepts Covered

This project is structured as a step-by-step learning path, covering essential theory and practical implementation:

-   **PyTorch Fundamentals**: Tensors, basic operations, and broadcasting.
-   **Data Handling**: Loading, inspecting, and preparing real-world data with Pandas and Scikit-learn.
-   **Linear Regression**: Understanding the simplest form of a neural network (`y = WX + b`).
-   **Gradient Descent**: The core optimization algorithm that powers model training. We implement this manually to build a strong intuition.
-   **Activation Functions**: Discovering why non-linearity (e.g., ReLU, Sigmoid, Tanh) is crucial for a neural network's expressive power.
-   **Neural Network Building Blocks**:
    -   Using `nn.Sequential` for rapid prototyping.
    -   Creating custom, flexible models with `nn.Module`.
-   **The Full Training Pipeline**:
    -   Defining a model, loss function (`MSELoss`), and optimizer (`Adam`).
    -   Building a complete training loop.
    -   Visualizing loss curves to monitor training progress.
-   **Model Evaluation**:
    -   Assessing model performance on unseen test data.
    -   Understanding and identifying overfitting, underfitting, and good generalization.

![alt text](Activationimpact.png)
---

## Notebooks Overview

The repository is structured into four sequential notebooks, each building on the concepts of the previous one.

### 1. Deep Learning Context and PyTorch Basics
This notebook sets the stage. You will learn what deep learning is, explore the basic mathematical building blocks (scalars, vectors, matrices, and tensors), and get hands-on with PyTorch for the first time. It concludes by loading, inspecting, and visualizing the concrete dataset.

### 2. Linear Regression and Gradient Descent
Here, you will build and train your first model from scratch. By implementing a simple linear regression and a manual gradient descent loop, you will gain a deep, foundational understanding of how models "learn" by minimizing a loss function.

### 3. Non-linearity and Activation Functions
This notebook answers a critical question: "Why do we need activation functions?" Through a visual demonstration on a synthetic non-linear dataset, you will see the limitations of linear models and prove how activation functions like ReLU give neural networks the power to learn complex, curved patterns.

### 4. Multi-Layer Perceptron (MLP)
In the final notebook, everything comes together. You will graduate from manual implementations to using PyTorch's powerful `nn.Module` and `optim` libraries to build a complete Multi-Layer Perceptron. You will train this network on the concrete dataset and evaluate its performance, completing a full end-to-end machine learning project.

---

## Dataset

This project uses the **Concrete Compressive Strength** dataset, available from the UCI Machine Learning Repository. It contains 8 input features related to the composition and age of concrete mix, and one target variable: its compressive strength. This provides a tangible, real-world regression problem to solve.

**Features:**
1.  Cement
2.  Blast Furnace Slag
3.  Fly Ash
4.  Water
5.  Superplasticizer
6.  Coarse Aggregate
7.  Fine Aggregate
8.  Age (days)

**Target:**
*   Concrete Compressive Strength (MPa)
![alt text](concretestrngthhist.png)
---

## Requirements

To run these notebooks, you will need Python 3 and the following libraries:
-   `torch`
-   `pandas`
-   `scikit-learn`
-   `matplotlib`

You can install them using pip:
```bash
pip install torch pandas scikit-learn matplotlib
```

## How to Use

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    ```
2.  **Navigate to the project directory:**
    ```bash
    cd foundations-of-deep-learning-pytorch
    ```
3.  **Launch Jupyter Notebook or JupyterLab:**
    ```bash
    jupyter notebook
    ```
4.  **Open and run the notebooks in sequential order**, starting with `Project1...ipynb`.

## Example: Custom MLP Model

The final notebook culminates in building a custom MLP class, a standard practice for creating flexible and complex neural networks in PyTorch.

```python
import torch
import torch.nn as nn

class ConcreteMLP(nn.Module):
  def __init__(self, input_size=8, hidden_size=16, output_size=1):
    super(ConcreteMLP, self).__init__()
    
    self.fc1 = nn.Linear(input_size, hidden_size)  # First hidden layer
    self.relu = nn.ReLU()                         # Activation
    self.fc2 = nn.Linear(hidden_size, output_size) # Output layer
  
  def forward(self, x):
    x = self.fc1(x)   # Apply first linear layer
    x = self.relu(x)  # Apply ReLU activation
    x = self.fc2(x)   # Apply output layer
    return x

# Create model instance
model = ConcreteMLP()
print(model)
```

This structured approach using `nn.Module` allows for clear separation of layer definitions and the forward pass logic, making the model easy to read, debug, and extend.