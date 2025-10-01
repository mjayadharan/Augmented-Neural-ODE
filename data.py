# data.py
import torch
from torchdiffeq import odeint

def lin_oscillator(t, y):
    return torch.stack([y[1], -y[0]])

def damped_oscillator(t, y, omega=1.0, zeta=0.1):
    return torch.stack([y[1], -omega**2 * y[0] - 2*zeta*omega * y[1]])

def van_der_pol_oscillator(t, y, mu=1.0):
    x, v = y[0], y[1]
    dx = v
    dv = mu * (1 - x**2) * v - x
    return torch.stack([dx, dv])

def rayleigh_oscillator(t, y, epsilon=1.0):
    x, v = y[0], y[1]
    dx = v
    dv = -x - epsilon * (v**3 - v)
    return torch.stack([dx, dv])

def gen_trajectory(t0, t1, steps=1000, y0=None, device='cpu', problem=lin_oscillator):
    t = torch.linspace(t0, t1, steps, device=device)
    if y0 is None:
        y0 = torch.tensor([2., 0.], device=device)
    y = odeint(problem, y0, t)
    return t, y

def bistable_pitchfork(t, y):
    """
    Bistable pitchfork (double-well) system:
        dx/dt = x - x^3
        dy/dt = -y
    Fixed points: (-1, 0), (0, 0), (1, 0)
      - (-1, 0) and (1, 0) are stable attractors
      - (0, 0) is an unstable saddle along x
    """
    x, v = y[0], y[1]
    dx = x - x**3
    dv = -v
    return torch.stack([dx, dv])
