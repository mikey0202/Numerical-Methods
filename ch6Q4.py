import numpy as np
import matplotlib.pyplot as plt

# Problem setup
L = 1.0
kappa = 1.0
N = 201
x = np.linspace(-L/2, L/2, N)
tplot = np.linspace(1e-4, 3e-3, 60)  # times > 0

# Free-space Gaussian Tg(x,t) from the book
def Tg(x, t, x0=0.0, kappa=1.0):
    sigma = np.sqrt(2*kappa*t)         # σ(t)
    return (1/(sigma*np.sqrt(2*np.pi))) * np.exp(-((x - x0)**2) / (2*sigma**2))

# Eq. 6.16: T(x,t) = sum_{n=-∞..∞} (-1)^n Tg(x + nL, t)
def T616(x, t, L=L, k=kappa, M=30):
    total = 0.0
    for n in range(-M, M+1):
        total += ((-1)**n) * Tg(x + n*L, t, k)
    return total

# Evaluate on grid
X, T = np.meshgrid(x, tplot, indexing='ij')
Tanalytic = T616(X, T, L=L, k=kappa, M=30)

# Plot contour
levels = np.linspace(Tanalytic.min(), Tanalytic.max(), 20)
plt.contour(tplot, x, Tanalytic, levels=levels)
plt.xlabel('Time')
plt.ylabel('x')
plt.title('Analytical solution (Eq. 6.16)')
plt.show()

