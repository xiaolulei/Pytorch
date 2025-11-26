import torch
import matplotlib.pyplot as plt

x = torch.linspace(-3,3,1000,requires_grad=True)
y = torch.sin(x)
y.sum().backward()
z = x.grad

plt.figure(figsize=(10,6))
plt.plot(x.detach(),y.detach(),'b-',label = 'sin(x)')
plt.plot(x.detach(),z.detach(),'r-',label = 'df(x)/dx')

plt.grid(alpha = 0.3)

plt.xlabel('x')
plt.ylabel('y')
plt.title('sin(x)')
plt.legend()
plt.show()