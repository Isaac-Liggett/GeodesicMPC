import sys
import os
sys.path.append(os.getcwd())
import torch
from world_model import WorldModel
from geodesic import WaypointGeodesicPlanner, NeuralGeodesicPlanner, geodesic_energy

def test_geodesic_planners():
    print("Testing Geodesic Planners...")
    device = torch.device("cpu")
    state_dim = 4
    action_dim = 2
    model = WorldModel(state_dim=state_dim, action_dim=action_dim).to(device)
    model.eval()

    s_start = torch.randn(state_dim).to(device)
    s_goal = torch.randn(state_dim).to(device)

    print("\n1. Testing WaypointGeodesicPlanner...")
    waypoint_planner = WaypointGeodesicPlanner(model)
    path, info = waypoint_planner.plan(s_start, s_goal, N=10, n_steps=50, verbose=True, patience=5)
    print(f"Path shape: {path.shape}")
    print(f"Energy: {geodesic_energy(model, path, torch.zeros(action_dim)).item():.4f}")
    assert path.shape == (11, state_dim), "Path shape mismatch"
    print("WaypointGeodesicPlanner works.")

    print("\n2. Testing NeuralGeodesicPlanner...")
    neural_planner = NeuralGeodesicPlanner(model)
    
    # Create dummy dataset
    starts = torch.randn(32, state_dim).to(device)
    goals = torch.randn(32, state_dim).to(device)
    
    print("Training Neural Geodesic Planner for 5 epochs...")
    history = neural_planner.train_policy(starts, goals, epochs=5, verbose=True)
    
    print("Generating path with trained planner...")
    n_path, n_info = neural_planner.plan(s_start, s_goal, T=10)
    print(f"Neural Path shape: {n_path.shape}")
    print(f"Neural Actions shape: {n_info['actions'].shape}")
    assert n_path.shape == (11, state_dim), "Neural path shape mismatch"
    assert n_info['actions'].shape == (10, action_dim), "Neural actions shape mismatch"
    print("NeuralGeodesicPlanner works.")

if __name__ == "__main__":
    test_geodesic_planners()
