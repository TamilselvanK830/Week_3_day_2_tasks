import torch
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

loss = (w * 2 + b - 10) ** 2

loss.backward()
print("w.grad =", w.grad.item())
print("b.grad =", b.grad.item())
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

learning_rate = 0.01

for i in range(30):
    loss = (w * 2 + b - 10) ** 2

    loss.backward()

    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad

    w.grad.zero_()
    b.grad.zero_()

print("\nAfter Gradient Descent:")
print("Weight:", w.item())
print("Bias:", b.item())
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

for i in range(3):
    loss = (w * 2 + b - 10) ** 2
    loss.backward()

    print("\nStep:", i + 1)
    print("w.grad:", w.grad.item())
    print("b.grad:", b.grad.item())

print("\nExplanation:")
print("1. requires_grad=True tells PyTorch to track operations.")
print("2. backward() calculates gradients automatically.")
print("3. detach() separates a tensor from its computation graph.")