import torch
import numpy as np

a = torch.tensor([[1, 2, 3], [4, 5, 6]])
b = torch.zeros(2, 3)
c = torch.ones(2, 3)
d = torch.arange(0, 10)
e = torch.randn(3, 4)
print("Tensor A:")
print(a)

print("\nZeros:")
print(b)

print("\nOnes:")
print(c)

print("\nArange:")
print(d)

print("\nRandom Tensor:")
print(e)

print("\nTensor Details:")
print("Shape:", a.shape)
print("Dtype:", a.dtype)
print("Device:", a.device)
print("\nSlicing:")
print("First Row:", a[0, :])
print("First Column:", a[:, 0])

x = torch.arange(12)
print("\nView:")
print(x.view(3, 4))
print("\nReshape:")
print(x.reshape(2, 6))
print("\nTranspose:")
print(e.T)

m1 = torch.randn(3, 4)
m2 = torch.randn(4, 2)

result1 = m1 @ m2
result2 = torch.matmul(m1, m2)

print("\nMatrix Multiplication using @:")
print(result1)

print("\nMatrix Multiplication using torch.matmul:")
print(result2)

print("\nResult Shape:", result1.shape)
arr = np.array([1, 2, 3, 4])
tensor = torch.from_numpy(arr)
print("\nNumPy to Tensor:")
print(tensor)
new_arr = tensor.numpy()
print("\nTensor to NumPy:")
print(new_arr)

if torch.cuda.is_available():
    device = torch.device("cuda")
    print("\nGPU Available")
else:
    device = torch.device("cpu")
    print("\nGPU Not Available")

print("\n",result1.shape)
new_tensor = a.to(device)
print("Device:", new_tensor.device)