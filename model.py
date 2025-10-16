# model.py
import torch
import torch.nn as nn
import numpy as np
from sympy import symbols, expand, Matrix, lambdify
import itertools

class PolynomialFeatures(nn.Module):
    """Custom layer to compute polynomial features up to a given degree"""
    def __init__(self, input_dim, degree):
        super().__init__()
        self.input_dim = input_dim
        self.degree = degree
        
        # Generate all possible exponent combinations
        exponents = []
        for d in range(degree + 1):
            exponents.extend(self.generate_exponents(input_dim, d))
        
        self.register_buffer('exponents', torch.tensor(exponents, dtype=torch.float32))
        
    def generate_exponents(self, dim, degree):
        """Generate all exponent combinations for given dimension and degree"""
        # if dim == 0:
        #     return []
        # if dim == 1:
        #     return [[degree]]
        
        # exponents = []
        # for i in range(degree + 1):
        #     for e in self.generate_exponents(dim - 1, degree - i):
        #         exponents.append([i] + e)
        # return exponents

        return [[1, 0], [0, 1]]
    
    def forward(self, x):
        # Ensure x has the right shape
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        batch_size = x.size(0)
        
        # Compute polynomial features: x₁^e₁ * x₂^e₂ * ... 
        # Use proper broadcasting
        exponents_expanded = self.exponents.unsqueeze(0).to(x.device)  # [1, num_terms, input_dim]
        x_expanded = x.unsqueeze(1)  # [batch_size, 1, input_dim]
        
        # Compute each term: x^exponent
        terms = x_expanded ** exponents_expanded
        
        # Multiply across the input dimension to get the polynomial features
        features = torch.prod(terms, dim=2)  # [batch_size, num_terms]
        
        return features

class PolynomialODE(nn.Module):
    """Polynomial Neural ODE"""
    def __init__(self, input_dim, hidden_dims, degree, output_dim=None):
        super().__init__()
        self.input_dim = input_dim
        self.degree = degree
        self.output_dim = output_dim if output_dim else input_dim
        
        # Polynomial feature expansion
        self.poly = PolynomialFeatures(input_dim, degree)
        poly_dim = len(self.poly.exponents)
        
        # Neural network to learn coefficients for polynomial terms
        layers = []
        prev_dim = poly_dim
        
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.GELU())
            prev_dim = h_dim
        
        layers.append(nn.Linear(prev_dim, self.output_dim))
        self.net = nn.Sequential(*layers)
        
        # For tracking function evaluations
        self.nfe = 0
        
    def forward(self, t, x):
        self.nfe += 1
        
        # Handle both single and batch inputs
        if x.dim() == 1:
            x = x.unsqueeze(0)
            was_1d = True
        else:
            was_1d = False
            
        # Compute polynomial features
        poly_features = self.poly(x)
        # Learn coefficients for polynomial terms
        result = self.net(poly_features)
        
        # Return to original shape if needed
        if was_1d:
            result = result.squeeze(0)
            
        return result
    
    def reset_nfe(self):
        self.nfe = 0
        
    def get_nfe(self):
        return self.nfe
    
    def get_symbolic_equation(self, var_names=None):
        """Extract symbolic equation from the trained model"""
        if var_names is None:
            var_names = [f'x{i}' for i in range(self.input_dim)]
        
        # Create symbols for variables
        vars = symbols(var_names)
        
        # Get the weights from the final layer
        final_layer = self.net[-1]
        weights = final_layer.weight.detach().cpu().numpy()
        bias = final_layer.bias.detach().cpu().numpy() if final_layer.bias is not None else np.zeros(self.output_dim)
        
        # Create symbolic expressions
        equations = []
        for i in range(self.output_dim):
            eq = 0
            for j, exp in enumerate(self.poly.exponents):
                term = weights[i, j]
                for k, e in enumerate(exp):
                    if e > 0:
                        term *= vars[k] ** int(e)
                eq += term
            eq += bias[i]
            equations.append(expand(eq))
        
        return equations
    
