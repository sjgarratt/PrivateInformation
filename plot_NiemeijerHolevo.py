import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.fft import fft
from scipy.integrate import quad,nquad
import HolevoEveIsingMajorana as HEIM
import argparse
from matplotlib import rc,cm
rc('text.latex', preamble=r'\usepackage{amsmath}\usepackage{amsfonts}')
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica"]})
mpl.rcParams['axes.linewidth'] = 1.5
mpl.rcParams['xtick.major.width'] = 1.5
mpl.rcParams['ytick.major.width'] = 1.5
mpl.rcParams['xtick.labelsize']=14
mpl.rcParams['ytick.labelsize']=14

myred = '#D97A78'
myblue = '#7780BD'
mygrey = '#5E5E5E'
mygreen = '#6DA778'

fig,ax = plt.subplots()
fig.set_size_inches(6,4)
# plot HolevoE
#gs = np.array([0.8,0.85,0.9,0.95,1.0,1.05,1.1,1.15,1.20,1.30,1.40])
gs = np.array([1.0,1.1,1.2,1.3])
colors = [myred,mygrey,myblue,mygreen]
# temperatures and times
Ts = np.logspace(np.log10(1/(2**6)),np.log10(2**3),64)
# key length
xkey = np.zeros((gs.shape[0],Ts.shape[0]))

x_to_plot = np.array([2,4,8])
markers = ['^','o','v']
lines = [':',':',':',':']

for i in range(gs.shape[0]):
    g = gs[i]
    filename = 'HEIMNdata/20250217_Ising_ZHolevoE_g'+str(g)[:4]+'.npy'
    D = np.load(filename)
    Ts,HolevoE = D[0],D[1]
#    ax.scatter(Ts,HolevoE,label=g,marker='+',color=colors[i],s=40)
    plt.plot(Ts,HolevoE,label=r'$'+str(g)+'$',color=colors[i],linewidth=2)

    filename = 'HEIMNdata/20250217_Ising_ZHolevoB_g'+str(g)[:4]+'.npy'
    D = np.load(filename)
    Ts, HolevoB = D[0,:,0],D[1]

    # ax.plot(Ts,HolevoB[:,1],color=colors[i],zorder=-1,linestyle=':')

    if g == 1.1:
        for j in range(x_to_plot.shape[0]):
        #    ax.scatter(Ts,HolevoB[:,x_to_plot[j]],color=colors[i],marker=markers[j],zorder=-1,facecolors='None',s=8)
            ax.plot(Ts,HolevoB[:,x_to_plot[j]],color=colors[i],zorder=-1,linestyle=':',linewidth=1.5,alpha=0.7)

    for j in range(Ts.shape[0]):
        xkey[i,j] = np.argmin(HolevoB[j] > HolevoE[j])-1
        if xkey[i,j] == 0:
            xkey[i,j] = -100

# check
# D = np.load('HEIMNdata/20250217_Ising_ZHolevoB_g1.1_fewT.npy')
# plt.scatter(D[0],D[1],marker='o',color='m')

crosses_x = np.array([0.02528,0.046329,0.112926])
crosses_y = np.array([5.11639e-7,3.58695e-5,0.00121783])
ax.scatter(crosses_x,crosses_y,marker='x',color=mygrey)

ax.plot(Ts[:28],0.26*Ts[:28]**2,linestyle='--',color='k')
ax.set_xscale('log')
ax.set_yscale('log')
ax.legend(loc='upper left',frameon=False,fontsize=12,bbox_to_anchor=[0, 0.965])
ax.text(3.9e-2,1.1,r'$g$',fontsize=12)

ax.set_xlabel(r'$T$',fontsize=14)
ax.set_ylabel(r'$\partial_{\mu}^2 \chi_E \, / \, \ln 2$',fontsize=14)
ax.set_ylim(1e-8,3e0)
ax.set_yticks([1e-8,1e-6,1e-4,1e-2,1e0])
ax.set_xlim(0.017,8.12)

axins = ax.inset_axes([0.57, 0.25, 0.4, 0.4])
# plot key length
for i in range(gs.shape[0]):
    axins.scatter(1/Ts,xkey[i],label=gs[i],marker='x',color=colors[i],s=20)
axins.set_xlabel(r'$\beta$',fontsize=14)
axins.set_ylabel(r'$x_K$',fontsize=14)
axins.set_ylim(0,25)
axins.set_xlim(0,68)
axins.set_xticks([0,32,64])
# plt.legend()
plt.tight_layout()
plt.savefig('20250217_keyplot.pdf',dpi=600)
plt.show()



# for j in range(Ts.shape[0]):
#     plt.plot(np.arange(1,xmax+1),HolevoB[0,1:],label=Ts[j])
#     plt.plot(np.arange(1,xmax+1),HolevoE[j]*(np.arange(1,xmax+1)**0),linestyle=':')
# plt.xscale('log')
# plt.yscale('log')
# plt.legend()
# plt.show()
