import numpy as np
from rbmo_microgrid import *
Eg=np.linspace(E_NOM*SOC_MIN,E_NOM*SOC_MAX,701); A=np.linspace(-P_BMAX,P_BMAX,241)
V=np.where(np.abs(Eg-E_NOM*SOC0)<1e-9,0,1e6); V=1e4*np.abs(Eg-E_NOM*SOC0)   # terminal penalty (soft, steep)
for t in range(T-1,-1,-1):
    pch=np.clip(A,0,None); pdis=np.clip(-A,0,None)
    g=P_L[t]+pch-pdis-P_pv[t]-P_wt[t]
    stage=DT*(c_buy[t]*np.clip(g,0,None)-c_sell[t]*np.clip(-g,0,None)+C_DEG*(pch+pdis))+1e4*np.clip(np.abs(g)-P_GMAX,0,None)/P_GMAX
    En=Eg[:,None]+DT*(ETA_CH*pch-pdis/ETA_DIS)[None,:]
    ok=(En>=E_NOM*SOC_MIN-1e-9)&(En<=E_NOM*SOC_MAX+1e-9)
    Vn=np.interp(En,Eg,V); tot=np.where(ok,stage[None,:]+Vn,1e9)
    V=tot.min(1)
print('DP optimum from SoC0:',np.interp(E_NOM*SOC0,Eg,V))
