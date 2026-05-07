"""
2D Navigation Environment with Cross-Coupled Sinusoidal Perturbation

Dynamics: s_{t+1} = s_t + a_t + alpha * [sin(s1+s2), sin(s1-s2)]

The cross-coupling creates genuine 2D curvature in the learned metric,
causing geodesics to visibly bend away from straight lines.

State space:  [-pi, pi]^2
Action space: [-0.5, 0.5]^2
"""

import torch
import numpy as np


class SimpleNav2D:
    """2D continuous navigation with cross-coupled sinusoidal perturbation."""

    def __init__(self, alpha: float = 0.3, state_bound: float = np.pi, action_bound: float = 0.5):
        self.alpha = alpha
        self.state_bound = state_bound
        self.action_bound = action_bound
        self.state_dim = 2
        self.action_dim = 2

    def step(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """
        Apply dynamics: s' = s + a + alpha * [sin(s1+s2), sin(s1-s2)]

        The cross-coupled perturbation means each state dimension is
        affected by BOTH dimensions, creating off-diagonal metric terms.

        Args:
            s: state tensor, shape (..., 2)
            a: action tensor, shape (..., 2)

        Returns:
            next_state: shape (..., 2), wrapped to [-pi, pi]
        """
        s1 = s[..., 0:1]
        s2 = s[..., 1:2]
        eta = torch.cat([torch.sin(s1 + s2), torch.sin(s1 - s2)], dim=-1)
        s_next = s + a + self.alpha * eta
        # Wrap to [-pi, pi]
        s_next = self._wrap(s_next)
        return s_next

    def _wrap(self, s: torch.Tensor) -> torch.Tensor:
        """Wrap states to [-state_bound, state_bound]."""
        return ((s + self.state_bound) % (2 * self.state_bound)) - self.state_bound

    def sample_transitions(self, n: int, device: str = "cpu") -> tuple:
        """
        Sample n random transitions uniformly over state and action spaces.

        Returns:
            states:      (n, 2)
            actions:     (n, 2)
            next_states: (n, 2)
        """
        states = (2 * self.state_bound) * torch.rand(n, 2, device=device) - self.state_bound
        actions = (2 * self.action_bound) * torch.rand(n, 2, device=device) - self.action_bound
        next_states = self.step(states, actions)
        return states, actions, next_states

    def sample_state(self, n: int = 1, device: str = "cpu") -> torch.Tensor:
        """Sample n random states uniformly."""
        return (2 * self.state_bound) * torch.rand(n, 2, device=device) - self.state_bound
