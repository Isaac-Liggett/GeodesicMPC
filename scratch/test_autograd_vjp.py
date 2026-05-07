import torch
from world_model import WorldModel

def test_autograd_vjp():
    model = WorldModel(state_dim=4, action_dim=2)
    s = torch.randn(32, 4)
    a = torch.randn(32, 2, requires_grad=True)
    v = torch.randn(32, 4)
    
    # Standard batched autograd
    y = model(s, a)
    # dot product over state_dim, then sum over batch
    dot = (y * v).sum()
    
    vJ = torch.autograd.grad(dot, a, create_graph=True)[0]
    print(f"vJ shape: {vJ.shape}")
    
    # Compare with loop-based functional VJP to be sure
    from world_model import compute_vjp
    vJ_loop = []
    for i in range(32):
        vJ_loop.append(compute_vjp(model, s[i], a[i], v[i], create_graph=True))
    vJ_loop = torch.stack(vJ_loop)
    
    print(f"Match: {torch.allclose(vJ, vJ_loop, atol=1e-5)}")

if __name__ == "__main__":
    test_autograd_vjp()
