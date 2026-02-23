import numpy as np
import matplotlib.pyplot as plt

# calculate partial_mu^2 chi_E exactly for the TFIM via ED

q = 2 # local Hilbert space dimension
g = 1.1 # transverse field
L = 9 # system length
# temperatures and times
Ts = np.logspace(np.log10(1/(2**6)),np.log10(2**3),64)[16::8]
print(Ts.shape)
betas = 1/Ts
HolevoE = np.zeros(Ts.shape)

# simple Ising ED
Zsigns = np.ones((L,q**L),dtype=int)
for x in range(L):
    row = 1
    for y in range(x):
        row = np.kron(row,np.array([1,1]))
    row = np.kron(row,np.array([1,-1]))
    for y in range(x+1,L):
        row = np.kron(row,np.array([1,1]))
    Zsigns[x] = row
X = np.array([[0,1],[1,0]])
bigX = np.kron(X,np.identity(q**(L-1)))

# Ising Hamiltonian
HZ = np.zeros((q**L))
HX = np.zeros((q**L,q**L))
for x in range(L):
    HZ += -Zsigns[x]*Zsigns[(x+1)%L]
    HX += g*np.kron(np.identity(q**x),np.kron(X,np.identity(q**(L-1-x))))

H = HX + np.diag(HZ)
vals,vecs = np.linalg.eigh(H)
vals -= np.min(vals)

Xeig = np.matmul(np.conj(vecs).T,np.matmul(bigX,vecs))
#Z = np.matmul(np.conj(vecs.T)*Zsigns[0],vecs)

for i in range(betas.shape[0]):
    print(betas[i])
    boltz = np.exp(-betas[i]*vals)
    boltz /= np.sum(boltz)
    for a in range(2**L):
        for b in range(2**L):
            if np.abs(vals[a]-vals[b]) > 1e-10:
                HolevoE[i] += boltz[a]*(np.abs(Xeig[a,b])**2)*betas[i]*(vals[b]-vals[a])/(np.exp(betas[i]*(vals[b]-vals[a]))-1)
            else:
                HolevoE[i] += boltz[a]*(np.abs(Xeig[a,b])**2)
            HolevoE[i] -= boltz[a]*boltz[b]*Xeig[a,a]*Xeig[b,b]

D = np.zeros((2,betas.shape[0]))
D[0],D[1] = betas,HolevoE
np.save('20250217_ZHolevoE_g'+str(g)+'_L'+str(L)+'.npy',D)

plt.scatter(Ts,HolevoE)
plt.xscale('log')
plt.show()
