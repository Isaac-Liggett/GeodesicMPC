"""
Geodesic Computation via Discrete Waypoint Optimization and Neural Planners

Provides:
- GeodesicPlanner: Base class
- WaypointGeodesicPlanner: Optimizes waypoints to minimize Riemannian energy
- NeuralGeodesicPlanner: Global amortized network for instant geodesic retrieval
- straight_line_path(): linear interpolation baseline
"""

import torch
import torch.nn as nn
from typing import Tuple, List, Optional
from abc import ABC, abstractmethod

from world_model import WorldModel, compute_jacobian, compute_metric_batch, compute_vjp

def geodesic_energy(model: WorldModel, path: torch.Tensor, a_ref: torch.Tensor, device, eps: float = 1e-8) -> torch.Tensor:
    """
    Evaluate the discrete Riemannian energy of a path using VJP.

    Args:
        model: WorldModel
        path: (N+1, state_dim)
        a_ref: (action_dim,) reference action
        eps: small value to avoid numerical issues
    """

    path = path.to(device)
    a_ref = a_ref.to(device)

    N = path.shape[0] - 1
    energy = torch.tensor(0.0, device=device)
    for i in range(N):
        delta = path[i+1] - path[i]
        _, vjp_fn = torch.func.vjp(
            lambda s: model(s, torch.zeros_like(a_ref)),
            path[i]
        )
        vJ = vjp_fn(delta)[0]
        energy += torch.norm(vJ, 2) ** 2

    return energy

def straight_line_path(s_start: torch.Tensor, s_goal: torch.Tensor, N: int) -> torch.Tensor:
    """
    Create a straight-line path from s_start to s_goal with N+1 waypoints.
    """
    t = torch.linspace(0, 1, N + 1, device=s_start.device).unsqueeze(1)
    path = (1 - t) * s_start.unsqueeze(0) + t * s_goal.unsqueeze(0)
    return path

class GeodesicPlanner(ABC):
    """Base class for geodesic planners."""
    def __init__(self, model: WorldModel):
        self.model = model
        self.zero_action = torch.zeros(model.action_dim)
        
    @abstractmethod
    def plan_and_execute(self, s_start: torch.Tensor, s_goal: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, dict]:
        """
        Returns:
            action: optimised action to perform at the current step 
            info: dictionary containing additional info (actions, path, energy history, etc.)
        """
        pass

class WaypointGeodesicPlanner(GeodesicPlanner):
    """
    Computes a geodesic by optimizing discrete waypoints via gradient descent.

    Energy is computed as:
        E = (1/N) * Σ_i ||J(s_i, 0)^T δ_i||²

    where J is evaluated at zero action (passive dynamics). The metric is
    never explicitly materialised — VJP computes J^T δ without forming J.

    Waypoints are cached between calls and warm-started when the goal is
    stable. When the goal changes the cache is discarded.
    """
    def __init__(self, model: WorldModel):
        super().__init__(model)
        self._waypoints: Optional[torch.Tensor] = None
        self._current_goal: Optional[torch.Tensor] = None

    def evaluate_energy(self, path: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the discrete Riemannian energy of a path using VJP.

        Args:
            path: (N+1, state_dim)

        Returns:
            energy: scalar tensor
        """
        device = path.device
        N = path.shape[0] - 1
        zero_action = self.zero_action.to(device)
        energy = torch.tensor(0.0, device=device)

        for i in range(N):
            delta = path[i + 1] - path[i]
            _, vjp_fn = torch.func.vjp(
                lambda s: self.model(s, zero_action),
                path[i].detach()
            )
            Jt_delta = vjp_fn(delta)[0]
            energy = energy + (Jt_delta ** 2).sum()

        return energy / N

    def _action_from_waypoint(self, s: torch.Tensor, s_target: torch.Tensor) -> torch.Tensor:
        """
        Recover action via least squares: min_a ||f(s, a) - s_target||²

        Args:
            s:        (state_dim,) current state
            s_target: (state_dim,) target next state

        Returns:
            action: (action_dim,)
        """
        device = s.device
        a = torch.zeros(self.model.action_dim, device=device, requires_grad=True)
        optimizer = torch.optim.Adam([a], lr=1e-2)

        for _ in range(200):
            optimizer.zero_grad()
            loss = ((self.model(s, a) - s_target) ** 2).sum()
            loss.backward()
            optimizer.step()

        return a.detach()

    def plan_and_execute(
        self,
        s_start: torch.Tensor,
        s_goal: torch.Tensor,
        N: int = 20,
        n_steps: int = 1000,
        lr: float = 1e-3,
        lambda_goal: float = 10.0,
        tol: float = 1e-6,
        patience: int = 10,
        verbose: bool = False,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Optimize intermediate waypoints to find a geodesic, then recover
        the action that drives the world model toward the first waypoint.

        Returns:
            action: (action_dim,) action to execute at s_start
            info: dict with energy history, convergence diagnostics, and full path
        """
        device = s_start.device
        zero_action = self.zero_action.to(device)

        # Reset cache if goal has changed
        if self._current_goal is None or not torch.allclose(s_goal, self._current_goal):
            self._current_goal = s_goal.detach().clone()
            self._waypoints = None

        # Warm start from previous waypoints, shifting forward by one step,
        # otherwise fall back to linear initialisation
        if self._waypoints is not None:
            cached = self._waypoints[1:] if self._waypoints.shape[0] > 1 else self._waypoints
            waypoints = cached.clone().to(device).detach().requires_grad_(True)
        else:
            t = torch.linspace(0, 1, N + 1, device=device).unsqueeze(1)
            all_pts = (1 - t) * s_start.unsqueeze(0) + t * s_goal.unsqueeze(0)
            waypoints = all_pts[1:].clone().detach().requires_grad_(True)

        optimizer = torch.optim.Adam([waypoints], lr=lr)
        history = {"path_energy": [], "boundary_energy": [], "total": []}

        best_energy = float('inf')
        patience_counter = 0

        for step in range(n_steps):
            optimizer.zero_grad()

            pts = torch.cat([s_start.unsqueeze(0), waypoints], dim=0)  # (N+1, state_dim)

            # Energy term: (1/N) Σ_i ||J(s_i, 0)^T δ_i||²
            energy = torch.tensor(0.0, device=device)
            for i in range(N):
                delta = pts[i + 1] - pts[i]
                _, vjp_fn = torch.func.vjp(
                    lambda s: self.model(s, zero_action),
                    pts[i].detach()
                )
                vJ = vjp_fn(delta)[0]
                energy += torch.norm(vJ, 2) ** 2

            # Riemannian boundary term: λ ||J(s_N, 0)^T (s_N - s_goal)||²
            _, vjp_fn_T = torch.func.vjp(
                lambda s: self.model(s, zero_action),
                waypoints[-1].detach()
            )
            Jt_delta_T = vjp_fn_T(waypoints[-1] - s_goal)[0]
            boundary = lambda_goal * (torch.norm(Jt_delta_T, 2) ** 2)

            history["path_energy"].append(energy.item())
            history["boundary_energy"].append(boundary.item())

            loss = energy + boundary
            loss.backward()
            optimizer.step()

            current_energy = loss.item()
            history["total"].append(current_energy)

            if verbose and (step % 200 == 0 or step == n_steps - 1):
                print(f"    Step {step:4d} | Energy: {energy.item():.6f} | Boundary: {boundary.item():.6f}")

            if current_energy < best_energy - tol:
                best_energy = current_energy
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                if verbose:
                    print(f"    Converged at step {step} (Loss: {current_energy:.6f})")
                break

        with torch.no_grad():
            final_path = torch.cat([s_start.unsqueeze(0), waypoints], dim=0)

        self._waypoints = waypoints.detach().clone()
        action = self._action_from_waypoint(s_start, waypoints[0].detach())

        return action, {"history": history, "path": final_path}

# --- Neural Geodesic Planner ---

class GeodesicNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = [128, 128]):
        super().__init__()
        layers = []
        in_dim = state_dim * 2 # s_t and s_goal
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.SiLU())
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, action_dim))
        self.net = nn.Sequential(*layers)
        
    def forward(self, s: torch.Tensor, s_goal: torch.Tensor) -> torch.Tensor:
        unbatched = s.dim() == 1
        s = s.unsqueeze(0) if unbatched else s
        s_goal = s_goal.unsqueeze(0) if unbatched else s_goal
            
        x = torch.cat([s, s_goal], dim=-1)
        out = self.net(x)
        
        return out.squeeze(0) if unbatched else out


class NeuralGeodesicPlanner(GeodesicPlanner):
    """
    Global amortized network that learns a policy pi(s, s_goal) -> a
    to minimize the VJP-based Riemannian energy.
    """
    def __init__(self, model: WorldModel, hidden_dims: List[int] = [128, 128]):
        super().__init__(model)
        self.policy = GeodesicNetwork(model.state_dim, model.action_dim, hidden_dims)
        
    def plan_and_execute(
        self,
        s_start: torch.Tensor,
        s_goal: torch.Tensor,
        threshold: float = 1e-4,
        T: int = 10,
        n_steps: int = 500,
        lr: float = 1e-3,
        lambda_goal: float = 10.0,
        patience: int = 20,
        verbose: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, dict]:

        device = next(self.model.parameters()).device
        self.policy.to(device)
        self.model.eval()

        zero_action = self.zero_action.to(device)
        optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        history = {"total": [], "path_energy": [], "boundary_energy": []}

        best_loss = float('inf')
        patience_counter = 0

        path = []

        for step in range(n_steps):
            loss = torch.tensor(0.0, device=device)
            s_curr = s_start

            path = [s_start.detach().clone()]

            for t in range(T):
                a_curr = self.policy(s_curr, s_goal)
                s_next = self.model(s_curr, a_curr)
                path.append(s_next.detach().clone())
                delta_s = s_next - s_curr

                _, vjp_fn = torch.func.vjp(
                    lambda s: self.model(s, zero_action),
                    s_curr.detach()
                )
                vJ = vjp_fn(delta_s)[0]
                loss += torch.norm(vJ, 2) ** 2

                s_curr = s_next

            # Riemannian boundary term
            _, vjp_fn_T = torch.func.vjp(
                lambda s: self.model(s, zero_action),
                s_curr.detach()
            )
            Jt_delta_T = vjp_fn_T(s_curr - s_goal)[0]

            history["path_energy"].append(loss.item())

            loss += lambda_goal * torch.norm(Jt_delta_T, 2) ** 2

            history["boundary_energy"].append(lambda_goal * torch.norm(Jt_delta_T, 2) ** 2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            current_loss = loss.item()
            history["total"].append(current_loss)

            if verbose and (step % 50 == 0 or step == n_steps - 1):
                print(f"    Step {step:4d} | Loss: {current_loss:.6f}")

            if current_loss < best_loss - threshold:
                best_loss = current_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                if verbose:
                    print(f"    Converged at step {step}")
                break

        with torch.no_grad():
            action = self.policy(s_start, s_goal)

        return action, {"history": history, "path": torch.stack(path)}