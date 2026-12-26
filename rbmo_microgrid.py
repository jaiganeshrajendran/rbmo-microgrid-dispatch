"""
Standalone reproduction script: 24-h AC-microgrid economic dispatch optimised by RBMO,
compared with PSO, GA and SSA under identical conditions.
Decision vector: hourly battery power P_b,t (kW, + = charging), D = 24.
Grid is the slack bus (import/export from the power balance).
All inputs are generated inside this file (no external data); every result is computed.
"""
import numpy as np, time, json, sys
# ---------------- model ----------------
DT = 1.0; T = 24
h = np.arange(T)
# profiles (constructed to match the ranges of Table 3: PV<=5.4 kW, wind<=3.8 kW, load 0.3-5.3 kW)
irr = 900*np.clip(np.sin(np.pi*(h+0.5-6)/12),0,None)**1.3          # W/m2, sunrise 06:00, sunset 18:00
P_pv = 5.4*irr/900
rs = np.random.RandomState(2026)                                     # fixed seed for the wind profile
v_pu = np.clip(0.55+0.25*np.sin(2*np.pi*(h-4)/24)+0.12*rs.randn(T),0.2,0.95)   # p.u. wind speed
V_BASE=12.0; v=v_pu*V_BASE; V_CI,V_R,V_CO=3.0,11.0,25.0
P_wt = np.where(v<V_CI,0,np.where(v<V_R,3.8*(v**3-V_CI**3)/(V_R**3-V_CI**3),np.where(v<V_CO,3.8,0)))
P_L = 0.3+ (5.0)*(0.55*np.exp(-0.5*((h-8)/1.6)**2)+1.0*np.exp(-0.5*((h-19)/2.0)**2)+0.25*np.exp(-0.5*((h-13)/2.5)**2))
P_L = np.clip(P_L,0.3,5.3)
c_buy = np.array([4,4,4,4.5,6,6,5.5,5,5,5,5,5.5,6,6,5.5,5.5,6,6.5,7,6.5,6.5,6.5,7,7.0])   # EUR-ct/kWh
c_sell= np.array([5,5,5,5,5,5,6,7,8,9,10,12,14,14,12,10,8,7,6,6,5,5,5,5.0])               # EUR-ct/kWh
E_NOM=10.0; P_BMAX=3.0; SOC_MIN,SOC_MAX,SOC0=0.2,0.9,0.8; ETA_CH=ETA_DIS=0.95
C_DEG=0.5      # EUR-ct per kWh of battery throughput
P_GMAX=10.0; RHO=1e4
LB=-P_BMAX*np.ones(T); UB=P_BMAX*np.ones(T)
def decode(X):
    """Sequential feasibility repair: battery power is clipped hour by hour so that
    SoC stays in [SOC_MIN,SOC_MAX]; the last hour is set to return SoC to SOC0 (within power limits)."""
    X=np.clip(np.atleast_2d(X),LB,UB).copy(); n=X.shape[0]; E=np.full(n,E_NOM*SOC0)
    for t in range(T):
        x=X[:,t]
        if t==T-1: x=np.where(E<E_NOM*SOC0, (E_NOM*SOC0-E)/(ETA_CH*DT), -(E-E_NOM*SOC0)*ETA_DIS/DT)
        x=np.clip(x,-P_BMAX,P_BMAX)
        ch_max=(E_NOM*SOC_MAX-E)/(ETA_CH*DT); dis_max=(E-E_NOM*SOC_MIN)*ETA_DIS/DT
        x=np.minimum(x,ch_max); x=np.maximum(x,-dis_max)
        E=E+DT*(ETA_CH*np.clip(x,0,None)-np.clip(-x,0,None)/ETA_DIS); X[:,t]=x
    return X,E
def cost(X):
    X,E=decode(X)
    pch=np.clip(X,0,None); pdis=np.clip(-X,0,None)
    g=P_L+pch-pdis-P_pv-P_wt                   # >0 import, <0 export
    c=DT*(c_buy*np.clip(g,0,None)-c_sell*np.clip(-g,0,None)+C_DEG*(pch+pdis)).sum(1)
    pen=np.abs(E/E_NOM-SOC0)+np.clip(np.abs(g)-P_GMAX,0,None).sum(1)/P_GMAX
    return c+RHO*pen
def feasible_cost(X):  # for reporting
    return cost(X)
# ---------------- optimisers (all minimise cost, same N and K) ----------------
def rbmo(n,K,rng):
    D=T; X=LB+rng.rand(n,D)*(UB-LB); f=cost(X); b=f.argmin(); Xb=X[b].copy(); fb=f[b]; hist=[fb]
    for t in range(1,K+1):
        CF=(1-t/K)**(2*t/K)
        Xn=np.empty_like(X)
        for i in range(n):
            if t<2*K/3:                                   # searching (exploration)
                if rng.rand()<0.5:                        # small group, p in [2,5]
                    p=rng.randint(2,min(5,n)+1)
                    idx=rng.choice(n,p,replace=False); r=X[rng.randint(n)]
                    Xn[i]=X[i]+(X[idx]-r).mean(0)*rng.rand()
                else:                                     # large group, q in [10,n]
                    q=rng.randint(min(10,n),n+1)
                    idx=rng.choice(n,q,replace=False); r=X[rng.randint(n)]
                    Xn[i]=X[i]+(X[idx]-r).mean(0)*rng.rand()
            else:                                         # attacking prey (exploitation)
                if rng.rand()<0.5:
                    p=rng.randint(2,min(5,n)+1); idx=rng.choice(n,p,replace=False)
                    Xn[i]=Xb+CF*(X[idx]-X[i]).mean(0)*rng.randn()
                else:
                    q=rng.randint(min(10,n),n+1); idx=rng.choice(n,q,replace=False)
                    Xn[i]=Xb+CF*(X[idx]-X[i]).mean(0)*rng.randn(D)
        Xn=np.clip(Xn,LB,UB); fn=cost(Xn)
        better=fn<f; X[better]=Xn[better]; f[better]=fn[better]      # greedy storage of food
        b=f.argmin()
        if f[b]<fb: fb=f[b]; Xb=X[b].copy()
        hist.append(fb)
    rbmo.last=Xb.copy()
    return fb,np.array(hist)
def pso(n,K,rng):
    D=T; X=LB+rng.rand(n,D)*(UB-LB); V=np.zeros((n,D)); f=cost(X); P=X.copy(); pf=f.copy()
    b=pf.argmin(); G=P[b].copy(); gf=pf[b]; hist=[gf]
    for t in range(K):
        V=0.7*V+1.5*rng.rand(n,D)*(P-X)+1.5*rng.rand(n,D)*(G-X); V=np.clip(V,-0.2*(UB-LB),0.2*(UB-LB))
        X=np.clip(X+V,LB,UB); f=cost(X); m=f<pf; P[m]=X[m]; pf[m]=f[m]
        b=pf.argmin()
        if pf[b]<gf: gf=pf[b]; G=P[b].copy()
        hist.append(gf)
    return gf,np.array(hist)
def ga(n,K,rng,pc=0.8,pm=0.1):
    D=T; X=LB+rng.rand(n,D)*(UB-LB); f=cost(X); hist=[f.min()]
    for t in range(K):
        a=rng.randint(n,size=(n,2)); w=np.where(f[a[:,0]]<f[a[:,1]],a[:,0],a[:,1])   # tournament
        par=X[w]; ch=par.copy()
        for i in range(0,n-1,2):
            if rng.rand()<pc:
                al=rng.rand(D); ch[i]=al*par[i]+(1-al)*par[i+1]; ch[i+1]=al*par[i+1]+(1-al)*par[i]
        mm=rng.rand(n,D)<pm; ch=np.clip(ch+mm*rng.randn(n,D)*0.1*(UB-LB),LB,UB)
        fc=cost(ch); e=f.argmin(); ch[0]=X[e]; fc[0]=f[e]            # elitism
        X,f=ch,fc; hist.append(f.min())
    return f.min(),np.array(hist)
def ssa(n,K,rng):
    D=T; X=LB+rng.rand(n,D)*(UB-LB); f=cost(X); b=f.argmin(); F=X[b].copy(); ff=f[b]; hist=[ff]
    for t in range(1,K+1):
        c1=2*np.exp(-(4*t/K)**2)
        for i in range(n):
            if i<n//2:
                c2=rng.rand(D); c3=rng.rand(D)
                X[i]=np.where(c3<0.5,F+c1*((UB-LB)*c2+LB),F-c1*((UB-LB)*c2+LB))
            else: X[i]=(X[i]+X[i-1])/2
        X=np.clip(X,LB,UB); f=cost(X); b=f.argmin()
        if f[b]<ff: ff=f[b]; F=X[b].copy()
        hist.append(ff)
    return ff,np.array(hist)
ALG={'RBMO':rbmo,'PSO':pso,'GA':ga,'SSA':ssa}
def run(alg,n,K,seeds):
    res=[];H=[];tm=[]
    for s in seeds:
        rng=np.random.RandomState(s); t0=time.perf_counter(); fb,hi=ALG[alg](n,K,rng); tm.append(time.perf_counter()-t0); res.append(fb); H.append(hi)
    return np.array(res),np.array(H),np.array(tm)
if __name__=="__main__":
    NRUN=30; SEEDS=list(range(1,NRUN+1)); N=30; K=200
    out={'profiles':{'P_pv':P_pv.round(3).tolist(),'P_wt':P_wt.round(3).tolist(),'P_L':P_L.round(3).tolist()}}
    out['peak']={'PV':float(P_pv.max()),'WT':float(P_wt.max()),'Load_max':float(P_L.max()),'Load_min':float(P_L.min())}
    # no-battery reference
    g=P_L-P_pv-P_wt; out['no_battery_cost']=float(DT*(c_buy*np.clip(g,0,None)-c_sell*np.clip(-g,0,None)).sum())
    out['compare']={}
    for a in ALG:
        r,H,tm=run(a,N,K,SEEDS)
        out['compare'][a]={'mean':r.mean(),'sd':r.std(ddof=1),'best':r.min(),'worst':r.max(),'t_mean':tm.mean(),'t_sd':tm.std(ddof=1),'runs':r.tolist()}
        if a=='RBMO': Hr=H
    np.save('hist_rbmo.npy',Hr)
    fin=Hr[:,-1]; rng_=Hr[:,0]-fin
    # iterations to within 1 % of the total improvement (cost may be near/below zero, so use range-based criterion)
    it=[int(np.argmax(Hr[i]<=fin[i]+0.01*(Hr[i,0]-fin[i]))) for i in range(NRUN)]
    out['iters_to_1pct_of_improvement']={'mean':float(np.mean(it)),'sd':float(np.std(it,ddof=1))}
    out['sens']={}
    for n in [10,20,30,40,50]:
        r,H,tm=run('RBMO',n,K,SEEDS)
        out['sens'][n]={'mean':r.mean(),'sd':r.std(ddof=1),'best':r.min(),'worst':r.max(),'t_mean':tm.mean(),'t_sd':tm.std(ddof=1)}
    # Wilcoxon rank-sum
    from scipy.stats import mannwhitneyu
    out['pvals']={a:float(mannwhitneyu(out['compare']['RBMO']['runs'],out['compare'][a]['runs'],alternative='less').pvalue) for a in ['PSO','GA','SSA']}
    json.dump(out,open('results.json','w'),indent=1,default=float)
    print(json.dumps({k:v for k,v in out.items() if k!='profiles'},indent=1,default=float)[:6000])
