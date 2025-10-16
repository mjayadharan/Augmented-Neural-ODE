# configs.py
import torch
import data

problem_configs = {
    data.lorenz: dict(
        t0=0.0, t1=1.0, N=1000,
        input_dim=3, output_dim=3,
        method='dopri5',
        noise_level=0.00,
        to_normalize=True,
        degree=3,
        initial_conditions=[
            torch.tensor([ 1.0,  1.0,  1.0]),
            torch.tensor([-1.0, -1.0, 20.0]),
            torch.tensor([ 5.0,  5.0,  5.0]),
        ],
    ),

    data.van_der_pol: dict(
        t0=0.0, t1=10.0, N=2000,
        input_dim=2, output_dim=2,
        method='dopri5',
        noise_level=0.10,
        to_normalize=False,
        degree=3,
        initial_conditions=[
            torch.tensor([-2.0,  0.0]),
            torch.tensor([ 0.0,  1.0]),
            torch.tensor([ 0.0, -1.0]),
            torch.tensor([ 2.0,  0.0]),
        ],
    ),

    data.pitchfork: dict(
        t0=0.0, t1=1.57, N=1000,
        input_dim=2, output_dim=2,
        method='dopri5',
        noise_level=0.01,
        to_normalize=False,
        degree=3,
        initial_conditions = [
            torch.tensor([x, y])
            for x in torch.linspace(-1.5, 1.5, 4)
            for y in torch.linspace(-1.5, 1.5, 4)
        ]
    ),
}
