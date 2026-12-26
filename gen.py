import numpy as np, json, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
from rbmo_microgrid import *
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':8,'axes.grid':True,'grid.alpha':.3})
os.makedirs('figs',exist_ok=True)
R=json.load(open('results.json'))
runs=np.array(R['compare']['RBMO']['runs']); seed=int(runs.argmin())+1
rng=np.random.RandomState(seed); fb,_=rbmo(30,200,rng); Xd,E=decode(rbmo.last); Pb=Xd[0]
soc=np.concatenate([[SOC0],(E_NOM*SOC0+np.cumsum(DT*(ETA_CH*np.clip(Pb,0,None)-np.clip(-Pb,0,None)/ETA_DIS)))/E_NOM*0+0]) if False else None
Eh=E_NOM*SOC0+np.cumsum(DT*(ETA_CH*np.clip(Pb,0,None)-np.clip(-Pb,0,None)/ETA_DIS)); soc=Eh/E_NOM*100
g=P_L+np.clip(Pb,0,None)-np.clip(-Pb,0,None)-P_pv-P_wt; Pgrid=-g     # + export, - import  (paper convention)
hh=np.arange(1,25)   # end-of-hour index 1..24
def fig(name,w,h,jpg=False):
    f,ax=plt.subplots(figsize=(w,h)); return f,ax
def save(f,ax,name,w,h):
    f.tight_layout(); p='figs/'+name; f.savefig(p+'.png',dpi=300)
    if name in('fig10','fig11'): Image.open(p+'.png').convert('RGB').save(p+'.jpg',quality=95)
    plt.close(f)
def stepplot(ax,y,color='#1F3864',label=None):
    ax.step(np.arange(0,25),np.concatenate([y,[y[-1]]]),where='post',color=color,lw=1.6,label=label)
ext={'fig5':(4.283,1.95),'fig6':(2.924,1.858),'fig7':(5.854,2.594),'fig8':(3.844,1.792),'fig9':(4.492,2.75),'fig10':(3.765,3.15),'fig11':(3.792,3.058),'fig12':(5.017,3.342),'fig13':(4.0,2.983),'fig14':(4.104,2.813),'fig15':(5.417,3.844)}
def simple(name,y,ylabel,color='#1F3864'):
    w,h=ext[name]; f,ax=plt.subplots(figsize=(w,h)); stepplot(ax,y,color); ax.set_xlabel('Time (h)'); ax.set_ylabel(ylabel); ax.set_xlim(0,24); ax.set_xticks(range(0,25,4)); save(f,ax,name,w,h)
simple('fig5',v_pu,'Wind speed (p.u.)')
simple('fig6',irr,'Irradiance (W/m²)','#C55A11')
w,h=ext['fig7']; f,(a1,a2)=plt.subplots(1,2,figsize=(w,h))
for a,y,t in((a1,c_buy,'(a) Buying rate'),(a2,c_sell,'(b) Selling rate')):
    a.step(np.arange(0,25),np.concatenate([y,[y[-1]]]),where='post',color='#1F3864',lw=1.6); a.set_xlabel('Time (h)'); a.set_ylabel('€ct/kWh'); a.set_title(t,fontsize=8); a.set_xlim(0,24); a.set_xticks(range(0,25,4))
save(f,None,'fig7',w,h)
simple('fig8',P_pv,'PV power (kW)','#C55A11'); simple('fig9',P_wt,'Wind power (kW)','#2E75B6')
simple('fig10',Pb,'Battery power (kW)  (+ charge, − discharge)','#548235')
w,h=ext['fig11']; f,ax=plt.subplots(figsize=(w,h)); ax.plot(np.arange(0,25),np.concatenate([[SOC0*100],soc]),color='#7030A0',lw=1.6,marker='o',ms=2.5)
ax.axhline(20,color='gray',ls=':',lw=.8); ax.axhline(90,color='gray',ls=':',lw=.8); ax.set_xlabel('Time (h)'); ax.set_ylabel('Battery SoC (%)'); ax.set_xlim(0,24); ax.set_xticks(range(0,25,4)); ax.set_ylim(10,100); save(f,ax,'fig11',w,h)
simple('fig12',Pgrid,'Grid power (kW)  (+ export, − import)','#1F3864'); simple('fig13',P_L,'Load demand (kW)','#C00000')
w,h=ext['fig14']; f,ax=plt.subplots(figsize=(w,h))
for y,l,c in((P_pv,'PV','#C55A11'),(P_wt,'Wind','#2E75B6'),(Pb,'Battery (+ch)','#548235'),(Pgrid,'Grid (+exp)','#1F3864'),(P_L,'Load','#C00000')): stepplot(ax,y,c,l)
ax.set_xlabel('Time (h)'); ax.set_ylabel('Power (kW)'); ax.set_xlim(0,24); ax.set_xticks(range(0,25,4)); ax.legend(fontsize=6,ncol=3); save(f,ax,'fig14',w,h)
w,h=ext['fig15']; f,ax=plt.subplots(figsize=(w,h)); C=R['compare']
names=['No battery','RBMO','PSO','GA','SSA','DP optimum']; vals=[R['no_battery_cost'],C['RBMO']['mean'],C['PSO']['mean'],C['GA']['mean'],C['SSA']['mean'],-287.35]
err=[0,C['RBMO']['sd'],C['PSO']['sd'],C['GA']['sd'],C['SSA']['sd'],0]
ax.bar(names,vals,yerr=err,capsize=3,color=['#999999','#1F3864','#7F9FCF','#7F9FCF','#7F9FCF','#C00000'])
ax.set_ylabel('Net daily operating cost (€ct)'); ax.set_ylim(-300,-200); f.tight_layout(); f.savefig('figs/fig15.png',dpi=300); plt.close(f)
st=dict(seed=seed,best=float(fb),Pb=Pb.tolist(),soc=soc.tolist(),Pgrid=Pgrid.tolist(),
 peak_pv=float(P_pv.max()),peak_wt=float(P_wt.max()),max_imp=float(-Pgrid.min()),max_exp=float(Pgrid.max()),soc_min=float(soc.min()),soc_max=float(soc.max()),
 pk_load=float(P_L.max()),min_load=float(P_L.min()),pv_h=int(P_pv.argmax()),wt_h=int(P_wt.argmax()),wind_pu_min=float(v_pu.min()),wind_pu_max=float(v_pu.max()),
 hr_pv_on=[int(i) for i in np.nonzero(P_pv>0)[0][[0,-1]]],load_pk_h=int(P_L.argmax()),pb_max=float(Pb.max()),pb_min=float(Pb.min()),
 ch_h=[int(i) for i in np.nonzero(Pb>0.05)[0]],dis_h=[int(i) for i in np.nonzero(Pb<-0.05)[0]],pv_kwh=float(P_pv.sum()),wt_kwh=float(P_wt.sum()),load_kwh=float(P_L.sum()),
 imp_kwh=float(np.clip(-Pgrid,0,None).sum()),exp_kwh=float(np.clip(Pgrid,0,None).sum()))
json.dump(st,open('stats.json','w'),indent=1); print({k:v for k,v in st.items() if k not in('Pb','soc','Pgrid')}); print(np.round(Pb,2)); print(np.round(soc,1)); print(np.round(Pgrid,2))

# ---- Figure 16: convergence of RBMO (mean +/- SD over the 30 runs; needs hist_rbmo.npy from rbmo_microgrid.py) ----
H=np.load('hist_rbmo.npy'); m=H.mean(0); s=H.std(0,ddof=1); k=np.arange(H.shape[1])
f,ax=plt.subplots(figsize=(6.4,3.9)); ax.plot(k,m,color='#1F3864',lw=1.8,label='RBMO mean')
ax.fill_between(k,m-s,m+s,color='#1F3864',alpha=0.25,label='±1 SD (30 runs)'); ax.axhline(-287.35,color='r',ls='--',lw=1,label='DP reference optimum (−287.35)')
ax.set_xlabel('Iteration k'); ax.set_ylabel('Best-so-far net operating cost (€ct)'); ax.set_ylim(-295,-200); ax.legend(fontsize=8)
f.tight_layout(); f.savefig('figs/fig16.png',dpi=300); plt.close(f)
