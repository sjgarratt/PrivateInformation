This repository contains python scripts and data files that generate Fig. 2 of the main text of https://arxiv.org/abs/2502.13218. 

NiemeijerHolevo_doubleintegral_final.py uses analytical results from https://doi.org/10.1016/0031-8914(67)90235-2 
to compute \partial_{\mu}^2 \chi_E and \partial_{\mu}^2 I_{ab}, in Eqs. (5) and (6) respectively, for thermal states
of infinite transverse-field Ising chains. The operators O_A and O_B are spatially separated transverse-field operators.

NiemeijerHolevo_doubleintegral_final.py generates .npy data files:

20250217_Ising_ZHolevoE_g[value].npy
20250217_Ising_ZZspacecorr_g[value].npy
20250217_Ising_ZHolevoB_g[value].npy

Results as in Fig. 2 can then be generated using plot_NiemeijerHolevo.py.

The python scripts EDHolevoE.py and EDspacecorr.py can be used to calculate \partial_{\mu}^2 \chi_E and
\partial_{\mu}^2 I_{ab} in finite systems. These can be used to verify NiemeijerHolevo_doubleintegral_final.py.



