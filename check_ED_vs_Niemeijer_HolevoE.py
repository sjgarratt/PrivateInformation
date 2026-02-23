import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc,cm
cmap = cm.Blues

fig,axs = plt.subplots(1,2,sharex=True)

# transverse field
g = 1.1 # data sets g = 1.1 and g = 2.0 are included
Ls = np.array([8,9,10])

# check HolevoE (at second order in measurement strength)
for i in range(Ls.shape[0]):
    L = Ls[i]
    D = np.load('20250217_ZHolevoE_g'+str(g)+'_L'+str(L)+'.npy')
    betas,HolevoE = D
    axs[0].scatter(1/betas,HolevoE,color=cmap((i+1)/Ls.shape[0]),label=L,facecolor='None')

# result from Niemeijer's exact calculations (in the limit of infinite system length)
D = np.load('20250217_Ising_ZHolevoE_g'+str(g)+'_fewT.npy')
axs[0].scatter(D[0],D[1],marker='x',color='r',label='exact')
axs[0].set_xlabel(r'$T$')
axs[0].set_ylabel(r'$[\ln 2]^{-1}\partial_{\mu}^2\chi_E$')
axs[0].legend()

# check correlations of transverse fields for nearest neighbors
for i in range(Ls.shape[0]):
    L = Ls[i]
    D = np.load('20250217_ZZcorrNN_g'+str(g)+'_L'+str(L)+'.npy')
    betas,ZZcorrNN = D
    axs[1].scatter(1/betas,ZZcorrNN,color=cmap((i+1)/Ls.shape[0]),label=L)

# result from Niemeijer's exact calculations (in the limit of infinite system length)
D = np.load('20250217_Ising_ZZspacecorr_g'+str(g)[:4]+'_fewT.npy')
Ts,ZZcorrNN = D[0,:,0],D[1,:,1]
axs[1].scatter(Ts,ZZcorrNN,marker='x',color='r')
axs[1].set_xlabel(r'$T$')
axs[1].set_ylabel(r'$\langle X_0 X_1 \rangle_{\beta,c}$')

plt.show()
