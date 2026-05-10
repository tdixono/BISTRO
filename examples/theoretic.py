#%%
import numpy as np
from bistro.bistro import BISTRO_oracle
from stochastic_gradient import SGD, MLMCSGD, ADAM, SGD_SWITCH, MLMC_SWITCH
import matplotlib.pyplot as plt
import matplotlib as mpl

np.random.seed(1)

# dim = 20
dim = 20
vec = np.linspace(1,1,dim)
# vec = np.ones(dim)
A = np.diag(vec)
class high_fidelity():
    def __init__(self):
        return
    def __call__(self,x,z):
        # return np.sum(x**2) + z
        return x @ A @ x+ np.sum(z*x)
    def gradient(self,x,z):
        # return 2*x
        return 2*x @ A + z
    
# class high_fidelity():
#     def __init__(self):
#         return
#     def __call__(self,x,z):
#         return 0.25*x**4 -1*x**3 + x**2 + x*(1+z)
#     def gradient(self,x,z):
#         return 4*0.25*x**3 -3*1*x**2 + 2*x + 1 + z
#     def hessian(self,x,z):
#         return 3*4*0.25*x**2 -2*3*1*x + 2
    
# class low_fidelity():
#     def __init__(self):
#         return
#     def __call__(self,x,z):
#         x = x-0.25
#         return 0.5*x**4 - 1.1*x**3 + 0.001*x**2 - 0.1*x*(1+z)
#     def gradient(self,x,z):
#         x = x-0.25
#         return 4*0.5*x**3 - 3*1.1*x**2 + 2*0.001*x - 0.1*z - 0.1
#     def hessian(self,x,z):
#         x = x-0.25
#         return 3*4*0.5*x - 2*3*1.1*x + 2*0.001

# scale = 1
scale = 1.05
shift = 1
# scale = 0.95
# scale = 0.7
# vecB = np.linspace(1,1,dim)
vecB = vec
# vec = np.ones(dim)
B = np.diag(vecB)
class low_fidelity():
    def __init__(self):
        return
    def __call__(self,x,z):
        x = x/scale + shift
        # return np.sum(x**2) + 1*z
        return x @ B @ x + np.sum(z*x)
        # return 0
    def gradient(self,x,z):
        x = x/scale + shift
        # return (2*x)/1.05
        return (2*x @ B )/scale + z/scale
        # return (2*x) + z/scale
        # return 0


hf_model = high_fidelity()
lf_model = low_fidelity()


def oracle(x):
    return hf_model(x,0)

noise_std = 0.1
def sampler(n):
    return noise_std*np.random.randn(n,dim)

# L = np.linalg.norm(2*np.ones(dim))
L = 2*max(vec)
c = 2*min(vec)
LL = 2*max(vecB)/(scale**2)
cL = 2*min(vecB)/(scale**2)
# LL = 5
# cL = 5
M = 1.0*(np.linalg.norm(sampler(1000000),axis=1)**2).mean()
M_mlmc = M/10
Mv = 1.0 #It seems to increase while getting closer to zero
# Mv = 0.1 #It seems to increase while getting closer to zero
Mg = Mv + 1
# xs = np.linspace(-2,3,1000)

# L = max(hf_model.hessian(xs,0))
# c = min(hf_model.hessian(xs,0))
# LL = 2*max(vecB)/(scale**2)
# cL = 2*min(vecB)/(scale**2)
# M = 1.0*(np.linalg.norm(sampler(1000000),axis=1)**2).mean()
# M_mlmc = M/10
# Mv = 1.0 #It seems to increase while getting closer to zero
# Mg = Mv + 1



# plt.figure()
# plt.plot(xs, hf_model(xs,-0.3))
# plt.plot(xs, lf_model(xs,-0.3))
# plt.ylim(-1,5)

#%%
x_opt = np.zeros(dim) + 0.001
samps = sampler(10000)
# high_evals = np.linalg.norm(samps,axis=1)**2
# low_evals = np.linalg.norm(samps/scale,axis=1)**2
high_evals = [hf_model(x_opt,s) for s in samps]
low_evals = [lf_model(x_opt,s) for s in samps]
hf_var = np.var(high_evals)
lf_var = np.var(low_evals)
corr = np.corrcoef(high_evals,low_evals)[0,1]
tau = (np.sqrt(lf_var)/np.sqrt(hf_var))
alpha = -corr/tau
print('alpha: ',alpha)
alpha = -1

num_HF_samps = 1
num_LF_samps = 1
eta = num_LF_samps/num_HF_samps # number of samples ratio

R2 = -alpha**2 * tau**2 - 2*alpha*tau*corr - alpha**2 * tau/eta
print("R2: ", R2)

print("HF Var: ", hf_var)
print("MF Var: ", hf_var*(1-R2))

#%%

C = 1
Cp = 2

oracle_stats = {
    'L': L,
    'c': c,
    'LL': LL,
    'cL': cL,
    'M': M,
    'Mv': Mv,
    'Mg': Mg,
    'M_mlmc': M_mlmc
}

beta = 2.0/c
gamma = (2.0/c)*L*Mg -1

''' This will be different for MLMC since the variance changes '''
switch_const = M/(c*Mg)
switch_const_mlmc = M_mlmc/(c*Mg)

budget_out = (2*Cp*(1/c)*L*(M_mlmc*Mg - M*Mg) - Cp*(M_mlmc+ M))/(C*M - Cp*M_mlmc)
budget_ass = (M*2*(1/c)*L*Mg +M - M_mlmc*(2*(1/c)*L*Mg - 1))/M_mlmc
# print(budget_out,budget_in)
print(M*C>=M_mlmc*Cp)

# condition = lambda B: M*B/(M_mlmc*(2*(1/c)*L*Mg-1+B) - M*(2*(1/c)*L*Mg+1)) - Cp/C
condition = lambda B: (2*L*M/(c**2))/(gamma+B) - (Cp/C)*(2*L*M_mlmc/(c**2))/((Cp/C)*gamma+B)
budgets = np.linspace(0, 2*max(budget_ass,budget_out), 1000)
plt.figure()
plt.plot(budgets, condition(budgets))
plt.axhline(0,color='black', linestyle='--')
# plt.vlines(Cp*np.arange(0,8),color='black', linestyle='--',alpha=0.2,ymin=-0.002,ymax=0.01)
# plt.axvline(budget_out, color='red', linestyle='--',label='Bound')
# plt.axvline(budget_ass, color='blue', linestyle='--',label='Zero')
plt.ylim(bottom=-0.002,top=0.01)
plt.title(f"Variance Reduction {M/M_mlmc} and Cost Ratio {Cp/C}")
plt.ylabel("Condition for MLMC improvement (Positive is True)")
plt.xlabel("Budget (Number of HF Samples)")
plt.legend()

x0 = 5*np.ones(dim)
bound_line_min = lambda k: ((2*L*M/(c**2)))/(gamma+k)
bound_line_min_mlmc = lambda k: ((Cp/C)*(2*L*M_mlmc/(c**2)))/((Cp/C)*gamma+k)

cumsum_SGD = np.linspace(0,100,1000)
plt.figure()
plt.plot(cumsum_SGD,bound_line_min(cumsum_SGD),label='Min. Bound - SGD')
# plt.vlines(Cp*np.arange(0,8),color='black', linestyle='--',alpha=0.2,ymin=-100,ymax=100)
plt.plot(cumsum_SGD,bound_line_min_mlmc(cumsum_SGD),label='Min. Bound - MLMC')
plt.yscale('log')
# plt.xscale('log')
plt.ylim(top=1)
plt.xlabel("Num HF Evaluations")
plt.ylabel("Objective Function Value")
plt.legend(bbox_to_anchor=(1.1, 1.05))

#%%

n_stop_samps = 10000


#%%

# from scipy.optimize import minimize

# z = sampler(1)
# result = minimize(lambda x: lf_model(x,z), x0)

# x0 = result.x
#%%

from scipy.optimize import minimize
nsamps = 1
samples = sampler(nsamps)
x0 = 5*np.ones(dim)
# result = minimize(lambda x: np.mean([hf_model(x,s) for s in samples]),x0,options={"verbose":True})
# result = minimize(lambda x: np.mean([hf_model(x,s) for s in samples]),x0)
result = minimize(lambda x: np.mean([lf_model(x,s) for s in samples]),x0)
print(result.nfev*nsamps)
print(np.linalg.norm(result.x))
x0 = result.x
#%%
# var_grads = []
# samps = sampler(100000)
# dists = []
# for ii in range(100):
#     dist = 0.1*ii
#     dists.append(dist)
#     grads = hf_model.gradient(dist*np.ones(dim),samps)
#     var_grads.append((np.linalg.norm(grads,axis=1)**2).mean() - np.linalg.norm(np.mean(grads,axis=0))**2)

# plt.figure()
# plt.plot(dists,var_grads)

#%%
optimum = np.zeros(dim)

load = True
if load:
    # all_dist_to_opt = np.load('./saves/theo/dist_to_opt.npy')
    # all_distances = np.load('./saves/theo/distances.npy')
    # all_n_hf_samps = np.load('./saves/theo/n_hf_samps.npy')
    pass
else:
    n_optimizers = 1
    all_objs = np.zeros((n_optimizers,n_stop_samps+1))
    all_distances = np.zeros((n_optimizers,n_stop_samps))
    all_n_hf_samps = np.zeros((n_optimizers,n_stop_samps+1))
    all_dist_to_opt = np.zeros((n_optimizers,n_stop_samps+1))
    for ii in range(n_optimizers):
        # optim = SGD(hf_model,sampler,dim,gamma=gamma,beta=beta,n_stop_samps=n_stop_samps)
        # optim = SGD_SWITCH(hf_model,sampler,dim,gamma=gamma,beta=beta,n_stop_samps=n_stop_samps,switch_const=switch_const,oracle_function=oracle)
        # optim = BISTRO_oracle(hf_model,lf_model,sampler,dim,init_trust_region_size=100,gamma=gamma,beta=beta,n_stop_samps=n_stop_samps,oracle_stats=oracle_stats,switch_const=switch_const_mlmc,n_lf_samps_per_iter=10,n_lf_samps_trust=10)
        optim = MLMC_SWITCH(hf_model,lf_model,sampler,dim,gamma=gamma,beta=beta,n_stop_samps=n_stop_samps,switch_const=switch_const_mlmc)

        print("Iter",ii)
        x0 = 5*np.ones(dim)
        optim(x0)

        all_objs[ii] = np.sum(np.array(optim.locations)**2,axis=1)
        all_distances[ii] = optim.distances
        all_n_hf_samps[ii] = optim.n_hf_samps
        all_dist_to_opt[ii] = np.linalg.norm(np.array(optim.locations) - optimum, axis=1)

    # np.save('./saves/theo/objs_TR.npy',all_objs)
    # np.save('./saves/theo/dist_to_opt_TR.npy',all_dist_to_opt)
    # np.save('./saves/theo/distances_TR.npy',all_distances)
    # np.save('./saves/theo/n_hf_samps_TR.npy',all_n_hf_samps)

    # np.save('./saves/theo/objs_TR_p.npy',all_objs)
    # np.save('./saves/theo/dist_to_opt_TR_p.npy',all_dist_to_opt)
    # np.save('./saves/theo/distances_TR_p.npy',all_distances)
    # np.save('./saves/theo/n_hf_samps_TR_p.npy',all_n_hf_samps)

    # np.save('./saves/theo/objs_TR_nostop.npy',all_objs)
    # np.save('./saves/theo/dist_to_opt_TR_nostop.npy',all_dist_to_opt)
    # np.save('./saves/theo/distances_TR_nostop.npy',all_distances)
    # np.save('./saves/theo/n_hf_samps_TR_nostop.npy',all_n_hf_samps)
    
    np.save('./saves/theo/objs_MLMC.npy',all_objs)
    np.save('./saves/theo/dist_to_opt_MLMC.npy',all_dist_to_opt)
    np.save('./saves/theo/distances_MLMC.npy',all_distances)
    np.save('./saves/theo/n_hf_samps_MLMC.npy',all_n_hf_samps)

    # np.save('./saves/theo/objs_MLMC_wshf.npy',all_objs)
    # np.save('./saves/theo/dist_to_opt_MLMC_wshf.npy',all_dist_to_opt)
    # np.save('./saves/theo/distances_MLMC_wshf.npy',all_distances)
    # np.save('./saves/theo/n_hf_samps_MLMC_wshf.npy',all_n_hf_samps)

    # np.save('./saves/theo/objs_MLMC_wslf.npy',all_objs)
    # np.save('./saves/theo/dist_to_opt_MLMC_wslf.npy',all_dist_to_opt)
    # np.save('./saves/theo/distances_MLMC_wslf.npy',all_distances)
    # np.save('./saves/theo/n_hf_samps_MLMC_wslf.npy',all_n_hf_samps)
    
    # np.save('./saves/theo/objs_SGD.npy',all_objs)
    # np.save('./saves/theo/dist_to_opt_SGD.npy',all_dist_to_opt)
    # np.save('./saves/theo/distances_SGD.npy',all_distances)
    # np.save('./saves/theo/n_hf_samps_SGD.npy',all_n_hf_samps)
    
    # np.save('./saves/theo/objs_SGD_s.npy',all_objs)
    # np.save('./saves/theo/dist_to_opt_SGD_s.npy',all_dist_to_opt)
    # np.save('./saves/theo/distances_SGD_s.npy',all_distances)
    # np.save('./saves/theo/n_hf_samps_SGD_s.npy',all_n_hf_samps)






#%%
x0 = 5*np.ones(dim)

mpl.rcParams.update({'font.size': 18})
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.family'] = 'STIXGeneral'

objs_TR = np.load('./saves/theo/objs_TR.npy')
all_n_hf_samps_TR = np.load('./saves/theo/n_hf_samps_TR.npy')
all_dist_to_opt_TR = np.load('./saves/theo/dist_to_opt_TR.npy')
all_step_size_TR = np.load('./saves/theo/distances_TR.npy')

objs_TR_p = np.load('./saves/theo/objs_TR_p.npy')
all_n_hf_samps_TR_p = np.load('./saves/theo/n_hf_samps_TR_p.npy')

objs_TR_nostop = np.load('./saves/theo/objs_TR_nostop.npy')
all_n_hf_samps_TR_nostop = np.load('./saves/theo/n_hf_samps_TR_nostop.npy')

objs_MLMC = np.load('./saves/theo/objs_MLMC.npy')
all_n_hf_samps_MLMC = np.load('./saves/theo/n_hf_samps_MLMC.npy')
all_dist_to_opt_MLMC = np.load('./saves/theo/dist_to_opt_MLMC.npy')
all_step_size_MLMC = np.load('./saves/theo/distances_MLMC.npy')

objs_MLMC_wshf = np.load('./saves/theo/objs_MLMC_wshf.npy')
all_n_hf_samps_MLMC_wshf = np.load('./saves/theo/n_hf_samps_MLMC_wshf.npy')
all_dist_to_opt_MLMC_wshf = np.load('./saves/theo/dist_to_opt_MLMC_wshf.npy')

objs_MLMC_wslf = np.load('./saves/theo/objs_MLMC_wslf.npy')
all_n_hf_samps_MLMC_wslf = np.load('./saves/theo/n_hf_samps_MLMC_wslf.npy')
all_dist_to_opt_MLMC_wslf = np.load('./saves/theo/dist_to_opt_MLMC_wslf.npy')

objs_SGD = np.load('./saves/theo/objs_SGD.npy')
all_n_hf_samps_SGD = np.load('./saves/theo/n_hf_samps_SGD.npy')
all_dist_to_opt_SGD = np.load('./saves/theo/dist_to_opt_SGD.npy')

objs_SGD_s = np.load('./saves/theo/objs_SGD_s.npy')
all_n_hf_samps_SGD_s = np.load('./saves/theo/n_hf_samps_SGD_s.npy')
all_dist_to_opt_SGD_s = np.load('./saves/theo/dist_to_opt_SGD_s.npy')

objs_quant_TR = np.quantile(objs_TR,[0.01,0.5,0.99],axis=0)
objs_quant_TR_p = np.quantile(objs_TR_p,[0.01,0.5,0.99],axis=0)
objs_quant_TR_nostop = np.quantile(objs_TR_nostop,[0.01,0.5,0.99],axis=0)
objs_quant_MLMC = np.quantile(objs_MLMC,[0.01,0.5,0.99],axis=0)
objs_quant_MLMC_wshf = np.quantile(objs_MLMC_wshf,[0.01,0.5,0.99],axis=0)
objs_quant_MLMC_wslf = np.quantile(objs_MLMC_wslf,[0.01,0.5,0.99],axis=0)
objs_quant_SGD = np.quantile(objs_SGD,[0.01,0.5,0.99],axis=0)
objs_quant_SGD_s = np.quantile(objs_SGD_s,[0.01,0.5,0.99],axis=0)

print((gamma+1)*np.sum(x0**2),beta**2*L*M/(2*(beta*c -1)))
bound_line_gap = lambda k: (gamma+1)*np.sum(x0**2)/(gamma+k)
bound_line_min = lambda k: (beta**2*L*M/(2*(beta*c -1)))/(gamma+k)
bound_line_min_mlmc = lambda k: (beta**2*L*M_mlmc/(2*(beta*c -1)))/(gamma+k)

cumsum_TR = np.cumsum(all_n_hf_samps_TR[0])
cumsum_TR_nostop = np.cumsum(all_n_hf_samps_TR_nostop[0])
cumsum_MLMC = np.cumsum(all_n_hf_samps_MLMC[0])
cumsum_MLMC_wshf = 147 + cumsum_MLMC
cumsum_MLMC_wslf = cumsum_MLMC
cumsum_SGD = np.cumsum(all_n_hf_samps_SGD[0])
cumsum_SGD_s = np.cumsum(all_n_hf_samps_SGD_s[0])

# plt.figure(figsize=(5.5,5))
plt.figure()
plt.plot(cumsum_SGD,bound_line_gap(cumsum_SGD),label='Max. Bound',color='C0',linestyle='-.')
plt.plot(cumsum_SGD,bound_line_min(cumsum_SGD),label='Min. Bound - SGD',color='C0',linestyle='--')
plt.plot(cumsum_SGD,bound_line_min_mlmc(cumsum_SGD),label='Min. Bound - MLMC',color='C2',linestyle='--')
plt.plot(cumsum_SGD,objs_quant_SGD[1],label='SGD',color='C0')
plt.plot(cumsum_SGD_s,objs_quant_SGD_s[1],label='SGD - Switch',color='C3',linestyle=':')
plt.plot(cumsum_MLMC,objs_quant_MLMC[1],label='MLMC - Switch',color='C2',zorder=100)
plt.plot(cumsum_MLMC_wshf,objs_quant_MLMC_wshf[1],label='MLMC - Switch - WS HF',color='C5')
plt.plot(cumsum_MLMC_wslf,objs_quant_MLMC_wslf[1],label='MLMC - Switch - WS LF',color='C1')
# plt.plot(cumsum_TR,objs_quant_TR[1],label='BISTRO',color='C3')
# plt.plot(cumsum_TR,objs_quant_TR_p[1],label='BISTRO prac.',color='C7')
# plt.plot(cumsum_TR_nostop,objs_quant_TR_nostop[1],label='Trust Phase',color='C3',linestyle=':')
plt.yscale('log')
plt.xscale('log')
plt.ylim(top=1000)
plt.xlabel("Num HF Evaluations")
plt.ylabel("Objective Function Value")
# plt.legend(bbox_to_anchor=(1.01, 1.05))
# mpl.rcParams.update({'font.size': 11})
plt.legend(bbox_to_anchor=(1,1))
# mpl.rcParams.update({'font.size': 16})
plt.savefig("theoretic.pdf", format="pdf",pad_inches=0.1,bbox_inches='tight')

#%%

plt.figure()
plt.plot(cumsum_SGD,objs_quant_SGD[1],label='SGD',color='C0')
# plt.plot(cumsum_SGD_s,objs_quant_SGD_s[1],label='SGD - Switch',color='C4',linestyle=':')
plt.plot(cumsum_MLMC,objs_quant_MLMC[1],label='MLMC - Switch',color='C2')
plt.plot(cumsum_MLMC_wshf,objs_quant_MLMC_wshf[1],label='MLMC - Switch - WS HF',color='C5')
plt.plot(cumsum_MLMC_wslf,objs_quant_MLMC_wslf[1],label='MLMC - Switch - WS LF',color='C1')
# plt.plot(cumsum_TR,objs_quant_TR_p[1],label='BISTRO $\lambda=1$',color='C3')
plt.yscale('log')
plt.xscale('log')
plt.ylim(top=1000)
plt.xlabel("Num HF Evaluations")
plt.ylabel("Objective Function Value")
# plt.legend(bbox_to_anchor=(1.01, 1.05))
mpl.rcParams.update({'font.size': 11})
plt.legend(loc='upper right')
mpl.rcParams.update({'font.size': 16})
# plt.savefig("theoretic_2.pdf", format="pdf",pad_inches=0.1,bbox_inches='tight')

plt.figure()
plt.plot(cumsum_SGD,all_dist_to_opt_SGD[0],label='SGD',color='C0')
# plt.plot(cumsum_TR, all_dist_to_opt_TR[0],label="TR")
plt.plot(cumsum_SGD_s,all_dist_to_opt_SGD_s[0],label='SGD - Switch',color='C3',linestyle=':')
plt.plot(cumsum_MLMC, all_dist_to_opt_MLMC[0],label="MLMC - Switch")
plt.plot(cumsum_MLMC_wshf,all_dist_to_opt_MLMC_wshf[0],label='MLMC - Switch - WS HF',color='C5')
plt.plot(cumsum_MLMC_wslf,all_dist_to_opt_MLMC_wslf[0],label='MLMC - Switch - WS LF',color='C6')

plt.ylabel("Distance to Minimum")
plt.yscale('log')
plt.xscale('log')
plt.legend()

plt.figure()
# plt.plot(cumsum_TR[:-1], all_step_size_TR[0],label="TR")
plt.plot(cumsum_MLMC[:-1], all_step_size_MLMC[0],label="MLMC")
plt.ylabel("Step Sizes")
plt.yscale('log')
plt.xscale('log')
plt.legend()
# plt.figure()
# plt.plot(cumsum_SGD,objs_quant_SGD[1],label='Gap Bound - Normal')
# plt.plot(cumsum_SGD,objs_quant_SGD_s[1],label='Gap Bound - Switch')
# plt.axhline(switch_const,label='Min Bound')
# plt.ylabel("Constant of Convergence")
# plt.xlabel("Num HF Evaluations")
# plt.yscale('log')
# plt.xscale('log')
# plt.legend()
# %%
