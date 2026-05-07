import torch
import torch.nn as nn

def test_jvp():
    def f(x):
        return x**2
    
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    v = torch.tensor([1.0, 1.0])
    
    res = torch.autograd.functional.jvp(f, x, v)
    print(f"JVP result type: {type(res)}")
    print(f"JVP result: {res}")

def test_vjp():
    def f(x):
        return x**2
    
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    v = torch.tensor([1.0, 1.0])
    
    res = torch.autograd.functional.vjp(f, x, v)
    print(f"VJP result type: {type(res)}")
    print(f"VJP result: {res}")

if __name__ == "__main__":
    test_jvp()
    test_vjp()
