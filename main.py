# main.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from torchdiffeq import odeint
import data
from model import PolynomialODE
from train import train_pnode

def main():
    # Set problem and device
    problem = data.rayleigh_oscillator
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Define initial conditions
    initial_conditions = [
        torch.tensor([2.0, 0.0]),
        torch.tensor([1.5, 0.5]),
        torch.tensor([-1.5, 0.0]),
        torch.tensor([0.0, 2.0]),
        torch.tensor([-2.0, -1.0]),
    ]
    y0s = torch.stack(initial_conditions).to(device)
    
    # Time grid
    t_train = torch.linspace(0.0, 6.28, 1000, device=device)
    
    # Generate true trajectories
    true_ys = []
    for y0 in y0s:
        _, y = data.gen_trajectory(
            t0=0.0, t1=6.28, steps=t_train.shape[0],
            y0=y0, device=device, problem=problem
        )
        true_ys.append(y)
    true_ys = torch.stack(true_ys, dim=0)
    
    # Create and train Polynomial Neural ODE
    model = PolynomialODE(
        input_dim=2, 
        hidden_dims=[32, 32], 
        degree=3, 
        output_dim=2
    ).to(device)
    
    print("Training Polynomial Neural ODE...")
    model, loss_history, nfe_history = train_pnode(
        model, y0s, t_train, true_ys, device=device, 
        lr=1e-2, epochs=1000
    )
    
    # Test on the first trajectory
    pred_y0 = y0s[0]
    pred_path = odeint(
        model, pred_y0, t_train, rtol=1e-5, atol=1e-6
    ).detach().cpu().numpy()
    true_path = true_ys[0].cpu().numpy()
    
    # Plot true vs predicted trajectory
    plt.figure(figsize=(10, 5))
    plt.plot(true_path[:, 0], true_path[:, 1], 'b-', label='True trajectory', linewidth=2)
    plt.plot(pred_path[:, 0], pred_path[:, 1], 'r--', label='PNODE prediction', linewidth=2)
    plt.xlabel('x')
    plt.ylabel('v')
    plt.legend()
    plt.title('True vs Predicted Trajectory')
    plt.grid(True)
    plt.show()
    
    # Plot training loss
    plt.figure(figsize=(10, 5))
    plt.semilogy(loss_history)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (log scale)')
    plt.title('Training Loss')
    plt.grid(True)
    plt.show()
    
    # Plot NFE over training
    plt.figure(figsize=(10, 5))
    plt.plot(nfe_history)
    plt.xlabel('Epoch')
    plt.ylabel('NFE')
    plt.title('Number of Function Evaluations During Training')
    plt.grid(True)
    plt.show()
    
    # Extract and print symbolic equation
    print("\nLearned Symbolic Equations:")
    equations = model.get_symbolic_equation(var_names=['x', 'v'])
    for i, eq in enumerate(equations):
        print(f"dx{i+1}/dt = {eq}")
    
    # Create a grid for vector field visualization
    x = torch.linspace(-2, 2, 20)
    v = torch.linspace(-2, 2, 20)
    X, V = torch.meshgrid(x, v, indexing='ij')
    points = torch.stack([X.flatten(), V.flatten()], dim=1).to(device)
    
    # Compute learned vector field
    with torch.no_grad():
        dydt_learned = model(None, points).cpu()
    U_learned, W_learned = dydt_learned[:, 0], dydt_learned[:, 1]
    
    # Compute true vector field
    with torch.no_grad():
        dydt_true = torch.stack([data.rayleigh_oscillator(None, p) for p in points.cpu()]).cpu()
    U_true, W_true = dydt_true[:, 0], dydt_true[:, 1]
    
    # Plot vector fields side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # True vector field
    ax1.quiver(X, V, U_true.view(X.shape), W_true.view(V.shape))
    ax1.set_title('True Vector Field')
    ax1.set_xlabel('x')
    ax1.set_ylabel('v')
    ax1.set_xlim(-2, 2)
    ax1.set_ylim(-2, 2)
    
    # Learned vector field
    ax2.quiver(X, V, U_learned.view(X.shape), W_learned.view(V.shape))
    ax2.set_title('Learned Vector Field')
    ax2.set_xlabel('x')
    ax2.set_ylabel('v')
    ax2.set_xlim(-2, 2)
    ax2.set_ylim(-2, 2)
    
    plt.tight_layout()
    plt.show()
    
    # Plot error magnitude
    error = torch.sqrt((U_learned - U_true.view(-1))**2 + (W_learned - W_true.view(-1))**2)
    error_grid = error.view(X.shape)
    
    plt.figure(figsize=(8, 6))
    contour = plt.contourf(X, V, error_grid, levels=50, cmap='viridis')
    plt.colorbar(contour, label='Error Magnitude')
    plt.xlabel('x')
    plt.ylabel('v')
    plt.title('Vector Field Error Magnitude')
    
    # Overlay training trajectories
    for traj in true_ys:
        traj_np = traj.cpu().numpy()
        plt.plot(traj_np[:, 0], traj_np[:, 1], 'w-', linewidth=1.5, alpha=0.7)
    
    plt.tight_layout()
    plt.show()
    
    # 3D plot of the learned polynomial function
    fig = plt.figure(figsize=(12, 5))
    
    # For the first output dimension (dx/dt)
    ax1 = fig.add_subplot(121, projection='3d')
    surf1 = ax1.plot_surface(X, V, U_learned.view(X.shape).numpy(), 
                            cmap=cm.viridis, alpha=0.8)
    ax1.set_title('Learned dx/dt')
    ax1.set_xlabel('x')
    ax1.set_ylabel('v')
    ax1.set_zlabel('dx/dt')
    
    # For the second output dimension (dv/dt)
    ax2 = fig.add_subplot(122, projection='3d')
    surf2 = ax2.plot_surface(X, V, W_learned.view(X.shape).numpy(), 
                            cmap=cm.viridis, alpha=0.8)
    ax2.set_title('Learned dv/dt')
    ax2.set_xlabel('x')
    ax2.set_ylabel('v')
    ax2.set_zlabel('dv/dt')
    plt.xlim(-2, 2)
    plt.ylim(-1.5, 1.5)

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
