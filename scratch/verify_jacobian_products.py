import sys
import os
sys.path.append(os.getcwd())
import torch
from world_model import WorldModel, compute_jacobian, compute_jvp, compute_vjp

def verify_jacobian_products():
    device = torch.device("cpu")
    state_dim = 4
    action_dim = 2
    model = WorldModel(state_dim=state_dim, action_dim=action_dim).to(device)
    model.eval()

    s = torch.randn(state_dim).to(device)
    a = torch.randn(action_dim).to(device)
    
    # 1. Compute full Jacobian
    J = compute_jacobian(model, s, a)
    print(f"Jacobian shape: {J.shape}") # (state_dim, action_dim)

    # 2. Verify JVP
    v_a = torch.randn(action_dim).to(device)
    Jv_expected = (J @ v_a).detach()
    Jv_actual = compute_jvp(model, s, a, v_a).detach()
    
    print(f"JVP verification:")
    print(f"  Expected: {Jv_expected}")
    print(f"  Actual:   {Jv_actual}")
    assert torch.allclose(Jv_expected, Jv_actual, atol=1e-6), "JVP mismatch!"
    print("  JVP OK")

    # 3. Verify VJP (v^T @ J)
    v_s = torch.randn(state_dim).to(device)
    vJ_expected = (v_s @ J).detach()
    vJ_actual = compute_vjp(model, s, a, v_s).detach()
    
    print(f"VJP verification:")
    print(f"  Expected: {vJ_expected}")
    print(f"  Actual:   {vJ_actual}")
    assert torch.allclose(vJ_expected, vJ_actual, atol=1e-6), "VJP mismatch!"
    print("  VJP OK")

if __name__ == "__main__":
    verify_jacobian_products()
