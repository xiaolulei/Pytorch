import torch
import matplotlib.pyplot as plt

def f(x):
    return x**3 - 1/x

def df(x):
    return 3 * x**2 + 1/x**2

x_pos = torch.linspace(0.1, 2, 1000)
y_pos = f(x_pos)
x_neg = torch.linspace(-2, -0.1, 1000)
y_neg = f(x_neg)

x = 1.0
k = df(torch.tensor(x))
x_line = torch.linspace(0.1, 2, 1000)
y_line = k * (x_line - x) + f(x)

plt.figure(figsize=(8, 10))

plt.plot(x_pos, y_pos,'b-',label='x > 0')
plt.plot(x_neg,y_neg, 'r-',label='x < 0')
plt.plot(x_line,y_line,'g--',label='row')

plt.xlabel('x')
plt.ylabel('y')

plt.grid(alpha=0.3)
plt.legend()
plt.axhline(y=0, color='k', linestyle='--')
plt.axvline(x=0, color='k', linestyle='--')
plt.show()