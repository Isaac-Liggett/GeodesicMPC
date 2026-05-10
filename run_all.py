"""
Riemannian Geometry from Neural World Models — Full Pipeline

Runs:
  1. Train world model on 2D navigation environment
  2. Test 1: Metric sanity check (ellipse visualization)
  3. Test 2: Geodesic vs straight line energy comparison
  4. Test 3: Metric consistency (smoothness check)
  5. Test 4: Geodesic-guided planning vs Euclidean planning
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.collections import PatchCollection
import matplotlib.colors as mcolors

from environment import SimpleNav2D
from world_model import WorldModel, train_world_model, compute_jacobian, compute_metric
from geodesic import geodesic_energy, straight_line_path, NeuralGeodesicPlanner, WaypointGeodesicPlanner

from torch.utils.tensorboard import SummaryWriter
import time

# ──────────────────────────── Configuration ────────────────────────────

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

# Environment
ALPHA = 0.8
STATE_BOUND = np.pi
ACTION_BOUND = 0.5
PERTURBATION = "cross-coupled"  # η(s) = α·[sin(s₁+s₂), sin(s₁-s₂)]
ENV_INFO = f"α={ALPHA}, η={PERTURBATION}, domain=[−π,π]²"

# World model training
N_TRANSITIONS = 50_000
HIDDEN_DIMS = [64, 64, 64]
EPOCHS = 500
BATCH_SIZE = 512
LR = 1e-3

# Waypoint Planner
N_WAYPOINTS = 20
WP_STEPS = 1000
WP_LR = 1e-3
EPS = 1e-4

# Neural Planner
N_GEO_TRAIN_SAMPLES = 2048
GEO_EPOCHS = 20

LAMBDA = 0.5

# ──────────────────────────── Utilities ────────────────────────────────

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

def make_figure_style():
    """Apply a clean, modern matplotlib style."""
    plt.rcParams.update({
        "figure.facecolor": "#1a1a2e",
        "axes.facecolor": "#16213e",
        "axes.edgecolor": "#e0e0e0",
        "axes.labelcolor": "#e0e0e0",
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "text.color": "#e0e0e0",
        "xtick.color": "#e0e0e0",
        "ytick.color": "#e0e0e0",
        "grid.color": "#2a2a5a",
        "grid.alpha": 0.5,
        "figure.titlesize": 16,
        "font.family": "sans-serif",
        "lines.linewidth": 2,
    })

# TensorBoard

writer = SummaryWriter(log_dir=f'runs/{time.strftime("%Y%m%d_%H%M%S")}_seed{SEED}_lambda{LAMBDA:.3f}_{ENV_INFO.replace(",", "-")}')

# ──────────────────────────── Training ────────────────────────────────

def train(env, device):
    """Train the world model and display the loss curve."""
    print("=" * 60)
    print("TRAINING WORLD MODEL")
    print("=" * 60)

    states, actions, next_states = env.sample_transitions(N_TRANSITIONS, device=device)
    model = WorldModel(state_dim=2, action_dim=2, hidden_dims=HIDDEN_DIMS).to(device)

    history = train_world_model(
        model, states, actions, next_states,
        epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR, verbose=True,
    )

    # Plot loss curves
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle(f"World Model Training — {ENV_INFO}", fontweight="bold")
    ax.semilogy(history["train_losses"], label="Train", color="#00d2ff", alpha=0.8)
    ax.semilogy(history["val_losses"], label="Validation", color="#ff6b6b", alpha=0.8)
    ax.axvline(history["best_epoch"], color="#ffd93d", ls="--", alpha=0.6, label=f"Best epoch ({history['best_epoch']})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend(facecolor="#16213e", edgecolor="#e0e0e0")
    ax.grid(True)
    plt.tight_layout()
    plt.show()

    return model

# ──────────────────────────── Test 1: Metric Sanity ──────────────────

def test1_metric_sanity(model, device):
    """Visualize metric ellipses across state space."""
    print("\n" + "=" * 60)
    print("TEST 1: METRIC SANITY CHECK — Ellipse Visualization")
    print("=" * 60)

    a_ref = torch.zeros(2, device=device)
    grid_n = 15
    xs = np.linspace(-STATE_BOUND * 0.9, STATE_BOUND * 0.9, grid_n)
    ys = np.linspace(-STATE_BOUND * 0.9, STATE_BOUND * 0.9, grid_n)

    fig, ax = plt.subplots(figsize=(10, 10))
    fig.suptitle(f"Test 1: Pushforward Metric Ellipses — {ENV_INFO}\n$\\{{v : v^T g(s) v = 1\\}}$ at each grid point",
                 fontweight="bold")

    # Compute metric at each grid point and draw ellipses
    ellipses = []
    colors = []

    model.eval()
    for xi in xs:
        for yi in ys:
            s = torch.tensor([xi, yi], dtype=torch.float32, device=device)
            g = compute_metric(model, s, a_ref, eps=EPS)

            # Eigendecomposition for ellipse parameters (pure torch to avoid numpy issues)
            eigvals, eigvecs = torch.linalg.eigh(g.detach().cpu())
            # Ellipse semi-axes are 1/sqrt(eigenvalue)
            # (the unit ellipse v^T g v = 1 has axes 1/sqrt(lambda_i))
            widths = 2.0 / torch.sqrt(torch.clamp(eigvals, min=1e-8))
            angle = float(torch.rad2deg(torch.atan2(eigvecs[1, 0], eigvecs[0, 0])))

            # Scale ellipses for visibility
            scale = 0.15
            ell = Ellipse(xy=(xi, yi), width=float(widths[0]) * scale, height=float(widths[1]) * scale,
                          angle=angle, linewidth=1.5)
            ellipses.append(ell)
            # Color by condition number (anisotropy)
            condition = float(eigvals[1]) / max(float(eigvals[0]), 1e-8)
            colors.append(condition)

    colors = np.array(colors)
    colors = np.log1p(colors)  # log scale for better contrast
    norm = mcolors.Normalize(vmin=colors.min(), vmax=colors.max())

    for ell, c in zip(ellipses, colors):
        ax.add_patch(ell)
        ell.set_facecolor(plt.cm.plasma(norm(c)))
        ell.set_edgecolor("#ffffff")
        ell.set_alpha(0.8)

    sm = plt.cm.ScalarMappable(cmap="plasma", norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.8, label="log(1 + condition number)")

    ax.set_xlim(-STATE_BOUND, STATE_BOUND)
    ax.set_ylim(-STATE_BOUND, STATE_BOUND)
    ax.set_xlabel("$s_1$")
    ax.set_ylabel("$s_2$")
    ax.set_aspect("equal")
    ax.grid(True)
    plt.tight_layout()
    plt.show()

# ──────────────────────────── Test 2: Geodesic vs Straight ────────────

def test2_geodesic_vs_straight(model: WorldModel, waypoint_planner: WaypointGeodesicPlanner, neural_planner: NeuralGeodesicPlanner, device):
    """Compare geodesics with straight lines in high-curvature regions."""
    print("\n" + "=" * 60)
    print("TEST 2: GEODESIC vs STRAIGHT LINE")
    print("=" * 60)

    a_ref = torch.zeros(2, device=device)

    # Test pairs — chosen to cross regions of varying curvature
    test_pairs = [
        (torch.tensor([-2.5, -2.5], device=device), torch.tensor([2.5, 2.5], device=device)),
        (torch.tensor([-2.0, 1.0], device=device), torch.tensor([2.0, -1.0], device=device)),
        (torch.tensor([0.0, -2.5], device=device), torch.tensor([0.0, 2.5], device=device)),
        (torch.tensor([-2.5, 0.0], device=device), torch.tensor([2.5, 0.0], device=device)),
        (torch.tensor([-1.5, -2.0], device=device), torch.tensor([1.5, 2.0], device=device)),
        (torch.tensor([-2.0, -2.0], device=device), torch.tensor([1.0, 1.0], device=device)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(f"Test 2: Geodesic (colored) vs Straight Line (dashed white) — {ENV_INFO}",
                 fontweight="bold", fontsize=13)

    path_colors = ["#00d2ff", "#ff6b6b", "#ffd93d", "#7bed9f", "#e056fd", "#ff9f43"]

    all_pass = True

    for idx, ((s_start, s_goal), ax, color) in enumerate(zip(test_pairs, axes.flat, path_colors)):
        print(f"\n  Pair {idx+1}: {s_start.tolist()} -> {s_goal.tolist()}")

        import time
        # Compute waypoint geodesic
        t0 = time.perf_counter()
        wp_action, wp_info = waypoint_planner.plan_and_execute(s_start, s_goal, lambda_goal=LAMBDA)
        t_wp = time.perf_counter() - t0

        # Compute neural geodesic
        t0 = time.perf_counter()
        n_action, n_info = neural_planner.plan_and_execute(s_start, s_goal, lambda_goal=LAMBDA)
        t_nn = time.perf_counter() - t0

        # tensorboard logging
        writer.add_scalar(f"test2/pair{idx+1}/waypoint_loss_total", torch.tensor([wp_info['history']['total']]), idx)
        writer.add_scalar(f"test2/pair{idx+1}/waypoint_loss_path", torch.tensor([wp_info['history']['path_loss']]), idx)
        writer.add_scalar(f"test2/pair{idx+1}/waypoint_loss_boundary", torch.tensor([wp_info['history']['boundary_loss']]), idx)

        writer.add_scalar(f"test2/pair{idx+1}/neural_loss_total", torch.tensor([n_info['history']['total']]), idx)
        writer.add_scalar(f"test2/pair{idx+1}/neural_loss_path", torch.tensor([n_info['history']['path_loss']]), idx)
        writer.add_scalar(f"test2/pair{idx+1}/neural_loss_boundary", torch.tensor([n_info['history']['boundary_loss']]), idx)

        # Straight line
        sl_path = straight_line_path(s_start, s_goal, N_WAYPOINTS)

        # Evaluate energies
        with torch.no_grad():
            wp_energy = geodesic_energy(model, wp_info['path'], a_ref, device=DEVICE, eps=EPS).item()
            n_energy = geodesic_energy(model, n_info['path'], a_ref, device=DEVICE, eps=EPS).item()
            sl_energy = geodesic_energy(model, sl_path, a_ref, device=DEVICE, eps=EPS).item()

        passed = wp_energy < sl_energy and n_energy < sl_energy
        all_pass = all_pass and passed

        print(f"    Straight energy: {sl_energy:.6f}")
        print(f"    Waypoint energy: {wp_energy:.6f}  ({t_wp:.3f}s)")
        print(f"    Neural energy:   {n_energy:.6f}  ({t_nn*1000:.1f}ms)")

        # Plot
        wp_np = wp_info['path'].detach().cpu()
        n_np = n_info['path'].detach().cpu()
        sl_np = sl_path.detach().cpu()

        ax.plot(wp_np[:, 0].tolist(), wp_np[:, 1].tolist(), "-o", color=color, markersize=3, linewidth=2,
                label=f"Waypoint (E={wp_energy:.4f}, {t_wp:.2f}s)")
        ax.plot(n_np[:, 0].tolist(), n_np[:, 1].tolist(), "-x", color="#7bed9f", markersize=4, linewidth=2,
                label=f"Neural (E={n_energy:.4f}, {t_nn*1000:.1f}ms)")
        ax.plot(sl_np[:, 0].tolist(), sl_np[:, 1].tolist(), "--", color="white", alpha=0.6, linewidth=1.5,
                label=f"Straight (E={sl_energy:.4f})")
        ax.plot(*s_start.tolist(), "s", color="#00ff88", markersize=10, zorder=5)
        ax.plot(*s_goal.tolist(), "*", color="#ff4757", markersize=14, zorder=5)

        ax.set_xlim(-STATE_BOUND, STATE_BOUND)
        ax.set_ylim(-STATE_BOUND, STATE_BOUND)
        ax.set_aspect("equal")
        ax.legend(fontsize=8, facecolor="#16213e", edgecolor="#e0e0e0", loc="upper left")
        ax.set_title(f"Pair {idx+1} — {'PASS' if passed else 'FAIL'}", fontsize=11)
        ax.grid(True)

    plt.tight_layout()
    plt.show()

    print(f"\n  Overall: {'ALL PASSED' if all_pass else 'SOME FAILED'}")


# ──────────────────────────── Test 3: Metric Consistency ──────────────

def test3_metric_consistency(model, device):
    """Check that the metric varies smoothly (finite derivative)."""
    print("\n" + "=" * 60)
    print("TEST 3: METRIC CONSISTENCY — Smoothness Check")
    print("=" * 60)

    a_ref = torch.zeros(2, device=device)
    epsilons = np.logspace(-5, -1, 30)

    # Test at several states
    test_states = [
        torch.tensor([0.5, 0.5], device=device),
        torch.tensor([1.5, -1.0], device=device),
        torch.tensor([-2.0, 2.0], device=device),
        torch.tensor([0.0, 0.0], device=device),
        torch.tensor([2.5, 1.5], device=device),
    ]

    # Random perturbation direction (unit vector)
    v = torch.tensor([1.0, 1.0], device=device)
    v = v / v.norm()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"Test 3: Metric Consistency — {ENV_INFO}\n$\\|g(s+\\epsilon v) - g(s)\\|_F / \\epsilon$ vs $\\epsilon$",
                 fontweight="bold")

    state_colors = ["#00d2ff", "#ff6b6b", "#ffd93d", "#7bed9f", "#e056fd"]

    model.eval()
    for s, color in zip(test_states, state_colors):
        g_base = compute_metric(model, s, a_ref, eps=EPS).detach()
        ratios = []

        for ep in epsilons:
            s_pert = s + ep * v
            g_pert = compute_metric(model, s_pert, a_ref, eps=EPS).detach()
            diff_norm = torch.norm(g_pert - g_base, p="fro").item()
            ratios.append(diff_norm / ep)

        label = f"s=({s[0]:.1f}, {s[1]:.1f})"
        ax1.loglog(epsilons, ratios, "o-", color=color, markersize=4, label=label, alpha=0.8)
        ax2.semilogx(epsilons, ratios, "o-", color=color, markersize=4, label=label, alpha=0.8)

    ax1.set_xlabel("$\\epsilon$")
    ax1.set_ylabel("$\\|g(s+\\epsilon v) - g(s)\\|_F / \\epsilon$")
    ax1.set_title("Log-log scale")
    ax1.legend(facecolor="#16213e", edgecolor="#e0e0e0")
    ax1.grid(True)

    ax2.set_xlabel("$\\epsilon$")
    ax2.set_ylabel("$\\|g(s+\\epsilon v) - g(s)\\|_F / \\epsilon$")
    ax2.set_title("Semi-log scale (convergence check)")
    ax2.legend(facecolor="#16213e", edgecolor="#e0e0e0")
    ax2.grid(True)

    plt.tight_layout()
    plt.show()

    print("  If curves flatten as eps -> 0, the metric has a well-defined derivative -> PASS")


# ──────────────────────────── Test 4: Planning ────────────────────────

def select_action(model, s, target, action_bound=0.5, n_candidates=256):
    """
    Sample candidate actions, predict outcomes with world model, return the
    action whose predicted next state is closest to target (Euclidean).
    """
    device = s.device
    candidates = (2 * action_bound) * torch.rand(n_candidates, 2, device=device) - action_bound
    with torch.no_grad():
        predicted = model(s.unsqueeze(0).expand(n_candidates, -1), candidates)
    dists = torch.norm(predicted - target.unsqueeze(0), dim=1)
    best = dists.argmin()
    return candidates[best]


def greedy_planner_euclidean(env, model, s_start, s_goal, max_steps=200,
                             n_waypoints=15):
    """
    Greedy planner using Euclidean (straight-line) waypoints.
    Follows intermediate waypoints along a straight line from start to goal,
    using the world model to select actions that move toward the next waypoint.
    """
    s = s_start.clone()
    trajectory = [s.clone()]

    # Compute straight-line waypoints
    sl_path = straight_line_path(s_start, s_goal, n_waypoints)
    wp_idx = 1

    for _ in range(max_steps):
        dist = (s_goal - s).norm()
        if dist < 0.1:
            break

        # Advance waypoint if close to current target
        while wp_idx < sl_path.shape[0] - 1 and (sl_path[wp_idx] - s).norm() < 0.15:
            wp_idx += 1

        target = sl_path[min(wp_idx, sl_path.shape[0] - 1)]
        action = select_action(model, s, target, env.action_bound)
        s = env.step(s, action)
        trajectory.append(s.clone())

    return torch.stack(trajectory)


def neural_planner_geodesic(env, neural_planner, s_start, s_goal, max_steps=200):
    """
    Geodesic-guided planner using the amortized Neural Geodesic Planner.
    Directly predicts actions from the policy network in a closed-loop fashion.
    """
    s = s_start.clone()
    trajectory = [s.clone()]

    for _ in range(max_steps):
        dist = (s_goal - s).norm()
        if dist < 0.1:
            break

        # Instantly select action from the trained global policy
        with torch.no_grad():
            action = neural_planner.policy(s, s_goal)
            
        s = env.step(s, action)
        trajectory.append(s.clone())

    return torch.stack(trajectory)


def test4_planning(model, env, neural_planner, device):
    """Compare Euclidean vs geodesic-guided planning."""
    print("\n" + "=" * 60)
    print("TEST 4: PLANNING — Euclidean vs Geodesic-Guided")
    print("=" * 60)

    a_ref = torch.zeros(2, device=device)

    # Test scenarios — pairs in high-curvature regions
    scenarios = [
        (torch.tensor([-2.5, -2.0], device=device), torch.tensor([2.5, 2.0], device=device)),
        (torch.tensor([-2.0, 2.5], device=device), torch.tensor([2.0, -2.5], device=device)),
        (torch.tensor([0.5, -2.5], device=device), torch.tensor([-0.5, 2.5], device=device)),
        (torch.tensor([-2.5, 0.0], device=device), torch.tensor([2.5, 0.0], device=device)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle(f"Test 4: Euclidean (red) vs Geodesic-Guided (cyan) Planning — {ENV_INFO}",
                 fontweight="bold", fontsize=13)

    for idx, ((s_start, s_goal), ax) in enumerate(zip(scenarios, axes.flat)):
        print(f"\n  Scenario {idx+1}: {s_start.tolist()} -> {s_goal.tolist()}")

        # Euclidean planner
        import time
        t0 = time.perf_counter()
        traj_euc = greedy_planner_euclidean(env, model, s_start, s_goal)
        t_euc = time.perf_counter() - t0
        n_euc = len(traj_euc)
        print(f"    Euclidean: {n_euc} steps  ({t_euc:.2f}s)")

        # Geodesic planner (Neural)
        t0 = time.perf_counter()
        traj_geo = neural_planner_geodesic(env, neural_planner, s_start, s_goal)
        t_geo = time.perf_counter() - t0
        n_geo = len(traj_geo)
        print(f"    Neural Geo: {n_geo} steps  ({t_geo*1000:.1f}ms)")

        # Compute path lengths (sum of step distances)
        def path_length(traj):
            return sum(torch.norm(traj[i+1] - traj[i]).item() for i in range(len(traj)-1))

        len_euc = path_length(traj_euc)
        len_geo = path_length(traj_geo)
        print(f"    Euclidean path length: {len_euc:.3f}")
        print(f"    Geodesic  path length: {len_geo:.3f}")

        # Plot (use .tolist() to avoid numpy __str__ issues)
        traj_euc_t = traj_euc.detach().cpu()
        traj_geo_t = traj_geo.detach().cpu()

        ax.plot(traj_euc_t[:, 0].tolist(), traj_euc_t[:, 1].tolist(), "-", color="#ff6b6b", linewidth=2,
                alpha=0.8, label=f"Euclidean ({n_euc} steps)")
        ax.plot(traj_geo_t[:, 0].tolist(), traj_geo_t[:, 1].tolist(), "-", color="#00d2ff", linewidth=2,
                alpha=0.8, label=f"Geodesic ({n_geo} steps)")

        ax.plot(*s_start.tolist(), "s", color="#00ff88", markersize=12, zorder=5, label="Start")
        ax.plot(*s_goal.tolist(), "*", color="#ffd93d", markersize=16, zorder=5, label="Goal")

        # Mark final positions
        ax.plot(traj_euc_t[-1, 0].item(), traj_euc_t[-1, 1].item(), "x", color="#ff6b6b",
                markersize=10, markeredgewidth=3, zorder=5)
        ax.plot(traj_geo_t[-1, 0].item(), traj_geo_t[-1, 1].item(), "x", color="#00d2ff",
                markersize=10, markeredgewidth=3, zorder=5)

        ax.set_xlim(-STATE_BOUND, STATE_BOUND)
        ax.set_ylim(-STATE_BOUND, STATE_BOUND)
        ax.set_aspect("equal")
        ax.legend(fontsize=9, facecolor="#16213e", edgecolor="#e0e0e0", loc="upper left")
        ax.set_title(f"Scenario {idx+1}", fontsize=12)
        ax.grid(True)
        ax.set_xlabel("$s_1$")
        ax.set_ylabel("$s_2$")

    plt.tight_layout()
    plt.show()


# ──────────────────────────── Main ────────────────────────────────────

def main():
    set_seed(SEED)
    make_figure_style()

    print(f"Device: {DEVICE}")
    env = SimpleNav2D(alpha=ALPHA, state_bound=STATE_BOUND, action_bound=ACTION_BOUND)

    # Step 1: Train
    model = train(env, DEVICE)
    model.eval()

    # model = WorldModel(state_dim=2, action_dim=2, hidden_dims=HIDDEN_DIMS).to(DEVICE)

    # Step 2: Test 1 — Metric Sanity
    # test1_metric_sanity(model, DEVICE)

    # Step 3: Test 2 — Geodesic vs Straight Line
    neural_planner = NeuralGeodesicPlanner(model, hidden_dims=[64, 64, 64])
    waypoint_planner = WaypointGeodesicPlanner(model)
    test2_geodesic_vs_straight(model, waypoint_planner, neural_planner, DEVICE)

    # # Step 4: Test 3 — Metric Consistency
    # test3_metric_consistency(model, DEVICE)

    # # Step 5: Test 4 — Planning
    # test4_planning(model, env, neural_planner, DEVICE)

    print("\n" + "=" * 60)
    print("ALL TESTS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
