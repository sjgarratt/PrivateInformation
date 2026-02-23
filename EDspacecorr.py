import numpy as np
import matplotlib.pyplot as plt

# connected correlator for XX (nearest neighbors only)

q = 2
g = 2.0
L = 10
# temperatures and times
Ts = np.logspace(np.log10(1/(2**6)),np.log10(2**3),64)[16::8]
print(Ts.shape)
betas = 1/Ts
ZZcorrNN = np.zeros(Ts.shape)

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
bigXX = np.kron(np.kron(X,X),np.identity(q**(L-2)))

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
XXeig = np.matmul(np.conj(vecs).T,np.matmul(bigXX,vecs))
#Z = np.matmul(np.conj(vecs.T)*Zsigns[0],vecs)

for i in range(betas.shape[0]):
    print(betas[i])
    boltz = np.exp(-betas[i]*vals)
    boltz /= np.sum(boltz)
    ZZcorrNN[i] = np.sum(np.diag(XXeig)*boltz)-np.sum(np.diag(Xeig)*boltz)**2

D = np.zeros((2,betas.shape[0]))
D[0],D[1] = betas,ZZcorrNN
np.save('20250217_ZZcorrNN_g'+str(g)+'_L'+str(L)+'.npy',D)

plt.scatter(Ts,ZZcorrNN)
plt.show()
