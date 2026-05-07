"""
World Model: MLP with SiLU activations

Provides:
- WorldModel(nn.Module): the learnable dynamics model f_theta(s, a) -> s'
- train_world_model(): training loop with validation and early stopping
- compute_jacobian(): action-Jacobian df/da
- compute_metric(): pushforward metric g = J @ J^T + eps * I
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


class WorldModel(nn.Module):
    """
    MLP world model: f_theta(s, a) -> s_hat_next

    Architecture: [s, a] -> Linear -> SiLU -> ... -> Linear -> s_hat_next
    """

    def __init__(self, state_dim: int = 2, action_dim: int = 2,
                 hidden_dims: list = None, activation: str = "silu"):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 64, 64]

        self.state_dim = state_dim
        self.action_dim = action_dim

        # Build layers
        layers = []
        in_dim = state_dim + action_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            if activation == "silu":
                layers.append(nn.SiLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            else:
                raise ValueError(f"Unknown activation: {activation}")
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, state_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            s: state, shape (..., state_dim)
            a: action, shape (..., action_dim)

        Returns:
            predicted next state, shape (..., state_dim)
        """
        x = torch.cat([s, a], dim=-1)
        return self.net(x)


def train_world_model(
    model: WorldModel,
    states: torch.Tensor,
    actions: torch.Tensor,
    next_states: torch.Tensor,
    epochs: int = 500,
    batch_size: int = 512,
    lr: float = 1e-3,
    val_fraction: float = 0.1,
    patience: int = 30,
    verbose: bool = True,
) -> dict:
    """
    Train the world model on transition data.

    Returns:
        Dictionary with 'train_losses', 'val_losses', 'best_epoch'.
    """
    device = next(model.parameters()).device

    # Train/val split
    n = states.shape[0]
    n_val = int(n * val_fraction)
    n_train = n - n_val

    perm = torch.randperm(n)
    train_idx, val_idx = perm[:n_train], perm[n_train:]

    s_train, a_train, ns_train = states[train_idx], actions[train_idx], next_states[train_idx]
    s_val, a_val, ns_val = states[val_idx], actions[val_idx], next_states[val_idx]

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=10)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0

    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        # --- Training ---
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        perm_train = torch.randperm(n_train)
        for i in range(0, n_train, batch_size):
            idx = perm_train[i:i + batch_size]
            s_b, a_b, ns_b = s_train[idx], a_train[idx], ns_train[idx]

            pred = model(s_b, a_b)
            loss = nn.functional.mse_loss(pred, ns_b)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_train_loss = epoch_loss / n_batches
        train_losses.append(avg_train_loss)

        # --- Validation ---
        model.eval()
        with torch.no_grad():
            val_pred = model(s_val, a_val)
            val_loss = nn.functional.mse_loss(val_pred, ns_val).item()
        val_losses.append(val_loss)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
            print(f"  Epoch {epoch:4d} | Train: {avg_train_loss:.2e} | Val: {val_loss:.2e} | Best: {best_val_loss:.2e} (ep {best_epoch})")

        if epochs_without_improvement >= patience:
            if verbose:
                print(f"  Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)

    return {"train_losses": train_losses, "val_losses": val_losses, "best_epoch": best_epoch}


from torch.func import vmap, vjp, jvp

def compute_jacobian(model: WorldModel, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """
    Compute the action-Jacobian J = df_theta/da at (s, a).
    """
    def f_a(a_input):
        return model(s.unsqueeze(0), a_input.unsqueeze(0)).squeeze(0)
    return torch.autograd.functional.jacobian(f_a, a)

def compute_metric(model: WorldModel, s: torch.Tensor, a: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """
    Compute the pushforward metric g = J @ J^T + eps * I at (s, a).
    """
    J = compute_jacobian(model, s, a)
    g = J @ J.T + eps * torch.eye(J.shape[0], device=J.device)
    return g

def compute_vjp(model: WorldModel, s: torch.Tensor, a: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Compute the vector-action-Jacobian product v^T @ J (or J^T @ v).
    """
    def f_a(a_input):
        return model(s.unsqueeze(0), a_input.unsqueeze(0)).squeeze(0)
    
    _, vjp_fn = vjp(f_a, a)
    return vjp_fn(v)[0]

def compute_jvp(model: WorldModel, s: torch.Tensor, a: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Compute the action-Jacobian-vector product J @ v.
    """
    def f_a(a_input):
        return model(s.unsqueeze(0), a_input.unsqueeze(0)).squeeze(0)
    
    _, jvp_val = jvp(f_a, (a,), (v,))
    return jvp_val

def batched_vjp(model: WorldModel, s: torch.Tensor, a: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Compute batched VJPs: v_i^T @ J(s_i, a_i).
    
    Args:
        s: (B, state_dim)
        a: (B, action_dim) or (action_dim,)
        v: (B, state_dim)
    """
    if a.dim() == 1:
        a = a.expand(s.shape[0], -1)
        
    def single_vjp(s_i, a_i, v_i):
        def f_a(a_in):
            return model(s_i.unsqueeze(0), a_in.unsqueeze(0)).squeeze(0)
        _, vjp_fn = vjp(f_a, a_i)
        return vjp_fn(v_i)[0]
    
    return vmap(single_vjp)(s, a, v)

def batched_jvp(model: WorldModel, s: torch.Tensor, a: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Compute batched JVPs: J(s_i, a_i) @ v_i.
    """
    if a.dim() == 1:
        a = a.expand(s.shape[0], -1)

    def single_jvp(s_i, a_i, v_i):
        def f_a(a_in):
            return model(s_i.unsqueeze(0), a_in.unsqueeze(0)).squeeze(0)
        _, jvp_val = jvp(f_a, (a_i,), (v_i,))
        return jvp_val
    
    return vmap(single_jvp)(s, a, v)

def compute_metric_batch(model: WorldModel, states: torch.Tensor, a_ref: torch.Tensor,
                         eps: float = 1e-4) -> torch.Tensor:
    """
    Compute the metric for a batch of states using vectorization.
    """
    B, D = states.shape
    device = states.device
    
    # We want J @ J.T. To get this via VJP/JVP without forming J:
    # (J @ J.T) @ v = J @ (J.T @ v) = JVP(VJP(v))
    # However, for metric visualization we often need the full matrix.
    # If the dimension is small (like 2D), forming J is fine.
    
    def get_J(s_i):
        def f_a(a_in):
            return model(s_i.unsqueeze(0), a_in.unsqueeze(0)).squeeze(0)
        return torch.autograd.functional.jacobian(f_a, a_ref)
        
    Js = vmap(get_J)(states) # (B, state_dim, action_dim)
    metrics = torch.bmm(Js, Js.transpose(1, 2))
    metrics += eps * torch.eye(D, device=device).unsqueeze(0)
    
    return metrics
