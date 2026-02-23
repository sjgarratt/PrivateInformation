import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft
from scipy.integrate import quad,nquad
import HolevoEveIsingMajorana as HEIM
import argparse

parser = argparse.ArgumentParser(description='the parser')
parser.add_argument("-g", dest="g", type=np.float64)
args = parser.parse_args()
g = args.g
eps = 1e-15
xmax = 64

smaL = lambda phi: 0.5*np.arctan(np.sin(phi)/(np.cos(phi)-g))
bigL = lambda phi: 2*np.sqrt(((np.cos(phi)-g)**2) + (np.sin(phi)**2))
bigC = lambda phi: np.cos(np.arctan(np.sin(phi)/(np.cos(phi)-g)))

# temperatures and times
Ts = np.logspace(np.log10(1/(2**6)),np.log10(2**3),64)
#Ts = np.logspace(np.log10(1/(2**6)),np.log10(2**3),64)[16::8]
# Ts = Ts[:2]
# autocorr = np.zeros((Ts.shape[0],ts.shape[0]),dtype=np.complex128)
HolevoE = np.zeros((Ts.shape[0]))
spacecorr = np.zeros((Ts.shape[0],xmax+1))
HolevoB = np.zeros((Ts.shape[0],xmax+1))

colors = ['r','g','b','k','m']
for j in range(Ts.shape[0]):
    beta = 1/Ts[j]
    print(j,beta)
    # beta dependent functions
    bigT = lambda phi: np.tanh(0.5*beta*bigL(phi))
    bigJ = lambda E: (beta*E+eps)*np.exp(-beta*E-eps)/(1-np.exp(-beta*E-eps))
    # Es = np.linspace(-10,10)
    # plt.plot(Es,bigJ(Es),label=Ts[j])

    integrand1 = lambda phi1,phi2: (1+bigT(phi1))*(1+bigT(phi2))*(1 - bigC(phi1)*bigC(phi2) )*bigJ(bigL(phi1)+bigL(phi2))
    integrand2 = lambda phi1,phi2: (1+bigT(phi1))*(1-bigT(phi2))*(1 + bigC(phi1)*bigC(phi2) )*bigJ(bigL(phi1)-bigL(phi2))
    integrand3 = lambda phi1,phi2: (1-bigT(phi1))*(1+bigT(phi2))*(1 + bigC(phi1)*bigC(phi2) )*bigJ(-bigL(phi1)+bigL(phi2))
    integrand4 = lambda phi1,phi2: (1-bigT(phi1))*(1-bigT(phi2))*(1 - bigC(phi1)*bigC(phi2) )*bigJ(-bigL(phi1)-bigL(phi2))
    integrand = lambda phi1,phi2: integrand1(phi1,phi2)+integrand2(phi1,phi2)+integrand3(phi1,phi2)+integrand4(phi1,phi2)

    integral,error = nquad(integrand,[[0,np.pi],[0,np.pi]])
    HolevoE[j] = np.real(integral)/((2*np.pi)**2)
    # HolevoE[1,j] = error/((2*np.pi)**2)

    for x in range(xmax+1):
        integrand1_real = lambda phi: np.cos(x*phi)*np.cos(2*smaL(phi))*np.tanh(0.5*beta*bigL(phi))
        integrand1_imag = lambda phi: np.sin(x*phi)*np.cos(2*smaL(phi))*np.tanh(0.5*beta*bigL(phi))
        term1 = (quad(integrand1_real,0,2*np.pi)[0]+1.0j*quad(integrand1_imag,0,2*np.pi)[0])/(2*np.pi)
        integrand2_real = lambda phi: np.cos(x*phi)*np.sin(2*smaL(phi))*np.tanh(0.5*beta*bigL(phi))
        integrand2_imag = lambda phi: np.sin(x*phi)*np.sin(2*smaL(phi))*np.tanh(0.5*beta*bigL(phi))
        term2 = (quad(integrand2_real,0,2*np.pi)[0]+1.0j*quad(integrand2_imag,0,2*np.pi)[0])/(2*np.pi)
        spacecorr[j,x] = -np.real((term1**2)+(term2**2))
    spacecorr[j,0] += 1 # extra contribution for x=0

    # Static magnetization
    integrand = lambda phi: np.cos(np.arctan(np.sin(phi)/(np.cos(phi)-g)))*np.tanh(0.5*beta*bigL(phi))
    Zexp = -np.real(quad(integrand,0,np.pi)[0])/np.pi
    # print(Zexp)
    # get HolevoB
    HolevoB[j] = ((spacecorr[j]**2)/(1-(Zexp**2)))

D = np.zeros((2,Ts.shape[0]))
D[0] = Ts
D[1] = HolevoE
filename = '20250217_Ising_ZHolevoE_g'+str(g)[:4]+'.npy'
np.save(filename,D)

D = np.zeros((2,Ts.shape[0],xmax+1),dtype=np.complex128)
D[0,:,0] = Ts
D[1] = spacecorr
filename = '20250217_Ising_ZZspacecorr_g'+str(g)[:4]+'.npy'
np.save(filename,D)

D = np.zeros((2,Ts.shape[0],xmax+1))
D[0,:,0] = Ts
D[1] = HolevoB
filename = '20250217_Ising_ZHolevoB_g'+str(g)[:4]+'.npy'
np.save(filename,D)
