import torch
import sys, os
sys.path.append(os.getcwd())
from torch.func import vmap
from world_model import WorldModel, compute_vjp
from world_model import WorldModel, compute_vjp

def test_vmap_vjp():
    model = WorldModel(state_dim=4, action_dim=2)
    s = torch.randn(32, 4)
    a = torch.randn(32, 2)
    v = torch.randn(32, 4)
    
    batched_vjp = vmap(
        lambda s_i, a_i, v_i: compute_vjp(model, s_i, a_i, v_i, create_graph=True),
        in_dims=(0, 0, 0)
    )
    
    try:
        vJ = batched_vjp(s, a, v)
        print(f"Success! Shape: {vJ.shape}")
    except Exception as e:
        print(f"Failed with vmap: {e}")

if __name__ == "__main__":
    test_vmap_vjp()
