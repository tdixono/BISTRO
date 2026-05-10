#%%
# %matplotlib ipympl
import numpy as np
import dyn_3DOF as d
import matplotlib as mpl
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.animation as animation
from bistro.bistro import BISTRO
# from stochastic_gradient import SGD, MLMCSGD, SGD_practical, MLMC_practical, BF_SVRG
import jax.numpy as jnp
import cubic_spline as cs
import jax
import time
from scipy.interpolate import interp1d

np.random.seed(0)

jax.config.update('jax_platform_name', 'cpu')
mpl.rcParams.update({'font.size': 16})
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.family'] = 'STIXGeneral'

class low_fidelity():
    def __init__(self):
        return
    def __call__(self,x,z):
        return 0
    def gradient(self,x,z):
        return 0


max_time = 2000
high_func = d.Shuttle_500(max_time=max_time) 
low_func = d.Shuttle_100(max_time=max_time)
# low_func = low_fidelity()
dt = high_func.dt
num_steps_HF = high_func.num_steps

num_nodes = 10
dim_HF = 2*num_nodes


controls = np.zeros((num_nodes,2))
controls[:,0] = 19*np.pi/180
controls[:,1] = -40*np.pi/180


cd0 = 0.07854
cl0 = -0.20704
noise_std = 0.1
def sampler(n):
    uncs = np.random.randn(n,2)
    uncs[:,0] = cd0*(1+noise_std*uncs[:,0])
    uncs[:,1] = cl0*(1+noise_std*uncs[:,1])
    return uncs

mean_unc = np.array([cd0,cl0])

#%%
load_cost = True
if load_cost:
    cost_dict = np.load('../saves/trajectory/traj_cost_dict.npy',allow_pickle=True)
    cost_dict = cost_dict.item()
    fev_cost = cost_dict['fev_cost']
    jev_cost = cost_dict['jev_cost']
    hf_fev_cost = cost_dict['hf_fev_cost']
    hf_jev_cost = cost_dict['hf_jev_cost']
else:
    num_evals = 100
    s = time.time()
    [low_func(controls,mean_unc+0.0001*np.random.randn(2)) for _ in range(num_evals)]
    e = time.time()
    fev_cost = (e-s)/num_evals
    s = time.time()
    [low_func.gradient(controls,mean_unc+0.0001*np.random.randn(2)) for _ in range(num_evals)]
    e = time.time()
    jev_cost = (e-s)/num_evals

    s = time.time()
    [high_func(controls,mean_unc+0.0001*np.random.randn(2)) for _ in range(num_evals)]
    e = time.time()
    hf_fev_cost = (e-s)/num_evals
    s = time.time()
    [high_func.gradient(controls,mean_unc+0.0001*np.random.randn(2)) for _ in range(num_evals)]
    e = time.time()
    hf_jev_cost = (e-s)/num_evals

    cost_dict = {'fev_cost':fev_cost,'jev_cost':jev_cost,'hf_fev_cost':hf_fev_cost,'hf_jev_cost':hf_jev_cost}
    np.save('../saves/traj_cost_dict',cost_dict,allow_pickle=True)


print("LF Function: ", fev_cost)
print("LF Gradient: ", jev_cost)
print("HF Function: ", hf_fev_cost)
print("HF Gradient: ", hf_jev_cost)

#%%


bounds = [(-89*np.pi/180,89*np.pi/180) for _ in range(dim_HF)]

n_lf_samps = 10
n_lf_samps_trust = 10
n_stop_samps = 200


num_bfsvrg_iters = 20
# n_optimizers = 10
n_optimizers = 2
use_SGD = False

load = False
if load:
    objs = np.load('../saves/trajectory/objectives.npy')
    n_LF_evals = np.load('../saves/trajectory/n_LF_evals.npy')
    n_LF_grads = np.load('../saves/trajectory/n_LF_grads.npy')
    locations = np.load('../saves/trajectory/locations.npy')
    distances = np.load('../saves/trajectory/distances.npy')
else:
    all_objs = np.zeros((n_optimizers,n_stop_samps+1))
    all_distances = np.zeros((n_optimizers,n_stop_samps))
    all_locations = np.zeros((n_optimizers,n_stop_samps+1,dim_HF))
    all_n_LF_evals = np.zeros((n_optimizers,n_stop_samps+1))
    all_n_LF_grads = np.zeros((n_optimizers,n_stop_samps+1))
    for ii in range(n_optimizers):
        if not use_SGD:
            optim = BISTRO(high_func, low_func, sampler, dim_HF, 
                                init_trust_region_size=100,bounds=bounds,
                                n_hf_samps_per_iter=1,n_lf_samps_per_iter=n_lf_samps,
                                n_lf_samps_trust=n_lf_samps_trust,
                                # n_stop_samps=n_stop_samps,init_learning_rate=1e-1,burn_in_value=50)
                                n_stop_samps=n_stop_samps,init_learning_rate=1e-1,burn_in_value=100)
        else:
            # optim = SGD_practical(high_func,sampler,dim_HF,bounds=bounds,init_learning_rate=2e-1,burn_in_value=100,n_stop_samps=n_stop_samps)
            # optim = MLMC_practical(high_func,low_func,sampler,dim_HF,bounds=bounds,n_lf_samps_per_iter=n_lf_samps,init_learning_rate=2e-1,burn_in_value=100,n_stop_samps=n_stop_samps)
            # optim = MLMC_practical(high_func,low_func,sampler,dim_HF,bounds=bounds,n_lf_samps_per_iter=n_lf_samps,init_learning_rate=5e-1,burn_in_value=50,n_stop_samps=n_stop_samps)
            optim = BF_SVRG(high_func, low_func, sampler, dim_HF, n_hf_samps_per_iter=1,
                        n_lf_samps_per_iter=num_bfsvrg_iters*n_lf_samps, n_stop_samps=n_stop_samps,
                        init_learning_rate=2e-1, burn_in_value=100, num_iters=num_bfsvrg_iters)



        print("Iter",ii)
        x0 = controls.flatten()
        optim(x0)
        
        all_objs[ii] = [res[0] for res in optim.results]
        all_distances[ii] = optim.distances
        all_locations[ii] = np.array(optim.locations)
        
        if not use_SGD:
            all_n_LF_evals[ii] = optim.opt_data['n_lf_evals']
            all_n_LF_grads[ii] = optim.opt_data['n_lf_grad_evals']

    '''
    WE NEED TO SAVE THE METADATA, BURN IN VALUE, LEARNING RATE, NUMBER OF SAMPLES, ETC.
    '''

    np.save('../saves/trajectory/objectives.npy',all_objs)
    np.save('../saves/trajectory/locations.npy',all_locations)
    np.save('../saves/trajectory/distances.npy',all_distances)
    np.save('../saves/trajectory/n_LF_evals.npy',all_n_LF_evals)
    np.save('../saves/trajectory/n_LF_grads.npy',all_n_LF_grads)

    # np.save('./saves1/trajectory/objectives_SGD_T.npy',all_objs)
    # np.save('./saves1/trajectory/locations_SGD_T.npy',all_locations)
    # np.save('./saves1/trajectory/distances_SGD_T.npy',all_distances)

    # np.save('./saves1/trajectory/objectives_SGD.npy',all_objs)
    # np.save('./saves1/trajectory/locations_SGD.npy',all_locations)
    # np.save('./saves1/trajectory/distances_SGD.npy',all_distances)

    # np.save('./saves1/trajectory/objectives_BFSVRG.npy',all_objs)
    # np.save('./saves1/trajectory/locations_BFSVRG.npy',all_locations)
    # np.save('./saves1/trajectory/distances_BFSVRG.npy',all_distances)

    # np.save('./saves1/trajectory/objectives_SGD_test.npy',all_objs)
    # np.save('./saves1/trajectory/locations_SGD_test.npy',all_locations)
    # np.save('./saves1/trajectory/distances_SGD_test.npy',all_distances)

    # np.save('./saves1/trajectory/objectives_mlmc.npy',all_objs)
    # np.save('./saves1/trajectory/locations_mlmc.npy',all_locations)
    # np.save('./saves1/trajectory/distances_mlmc.npy',all_distances)


#%%
objs = np.load('../saves/trajectory/objectives.npy')
n_LF_evals = np.load('../saves/trajectory/n_LF_evals.npy')
n_LF_grads = np.load('../saves/trajectory/n_LF_grads.npy')
locations = np.load('../saves/trajectory/locations.npy')
distances = np.load('../saves/trajectory/distances.npy')

objs_mlmc = np.load('../saves/trajectory/objectives_mlmc.npy')
locations_mlmc = np.load('../saves/trajectory/locations_mlmc.npy')
distances_mlmc = np.load('../saves/trajectory/distances_mlmc.npy')

objs_SGD = np.load('../saves/trajectory/objectives_SGD.npy')
locations_SGD = np.load('../saves/trajectory/locations_SGD.npy')
distances_SGD = np.load('../saves/trajectory/distances_SGD.npy')

objs_BFSVRG = np.load('../saves/trajectory/objectives_BFSVRG.npy')
locations_BFSVRG = np.load('../saves/trajectory/locations_BFSVRG.npy')
distances_BFSVRG = np.load('../saves/trajectory/distances_BFSVRG.npy')

num_reference_samples = 100
samples = sampler(num_reference_samples)

if False:
    objectives = np.zeros((4,n_optimizers,n_stop_samps+1,num_reference_samples))
    for ii in range(n_optimizers):
        print(ii)
        for jj in range(n_stop_samps+1):
            print("--", jj)
            for kk in range(num_reference_samples):
                objectives[0,ii,jj,kk] = high_func(locations[ii,jj],samples[kk])
                objectives[1,ii,jj,kk] = high_func(locations_mlmc[ii,jj],samples[kk])
                objectives[2,ii,jj,kk] = high_func(locations_SGD[ii,jj],samples[kk])
                objectives[3,ii,jj,kk] = high_func(locations_BFSVRG[ii,jj],samples[kk])
    np.save('./saves1/trajectory1/all_ref_objectives.npy',objectives)
else:
    objectives = np.load('../saves/trajectory/all_ref_objectives.npy')


#%%

plt.figure()
for jj in range(n_optimizers):
    for ii in range(num_reference_samples):
        plt.plot(objectives[0,jj,:,ii],alpha=0.1,color='blue')
    plt.plot(objs[jj])
plt.xscale('log')
plt.yscale('log')
#%%
# objs_SGD_T = np.load('./saves/trajectory/objectives_SGD_test.npy')
# locations_SGD_T = np.load('./saves/trajectory/locations_SGD_test.npy')
# distances_SGD_T = np.load('./saves/trajectory/distances_SGD_test.npy')

objs = objectives[0].mean(axis=2)
objs_mlmc = objectives[1].mean(axis=2)
objs_SGD = objectives[2].mean(axis=2)
objs_BFSVRG = objectives[3].mean(axis=2)

objs_quant_TR = np.quantile(objs,[0.2,0.5,0.8],axis=0)
objs_quant_MLMC = np.quantile(objs_mlmc,[0.2,0.5,0.8],axis=0)
objs_quant_SGD = np.quantile(objs_SGD,[0.2,0.5,0.8],axis=0)
objs_quant_BFSVRG = np.quantile(objs_BFSVRG,[0.2,0.5,0.8],axis=0)
# objs_quant_SGD_T = np.quantile(objs_SGD_T,[0.25,0.5,0.75],axis=0)

# optimal_obj = objs_quant_SGD_T[1,-100:].mean()

plt.figure()
plt.plot(np.arange(1,len(objs_quant_SGD[1])+1),objs_quant_SGD[1],label='SGD',alpha=0.75,color='C0')
plt.fill_between(np.arange(1,len(objs_quant_SGD[1])+1), objs_quant_SGD[0], objs_quant_SGD[2], color='C0', alpha=0.1)
plt.plot(np.arange(1,len(objs_quant_BFSVRG[1])+1),objs_quant_BFSVRG[1],label='BFSVRG',alpha=0.75,color='C1')
plt.fill_between(np.arange(1,len(objs_quant_BFSVRG[1])+1), objs_quant_BFSVRG[0], objs_quant_BFSVRG[2], color='C1', alpha=0.1)
plt.plot(np.arange(1,len(objs_quant_MLMC[1])+1),objs_quant_MLMC[1],label='MLMC',alpha=0.75,color='C2')
plt.fill_between(np.arange(1,len(objs_quant_MLMC[1])+1), objs_quant_MLMC[0], objs_quant_MLMC[2], color='C2', alpha=0.1)
plt.plot(np.arange(1,len(objs_quant_TR[1])+1),objs_quant_TR[1],label='STRUM',alpha=0.75,color='C3')
plt.fill_between(np.arange(1,len(objs_quant_TR[1])+1), objs_quant_TR[0], objs_quant_TR[2], color='C3', alpha=0.1)

# plt.plot(np.arange(1,len(objs_quant_SGD_T[1])+1),objs_quant_SGD_T[1],label='SGD test',alpha=0.75)
plt.legend()
plt.xscale('log')
plt.yscale('log')
plt.xlabel("Number of HF Evaluations")
plt.ylabel("Objective")
# plt.savefig('./saves1/trajectory1/')



#%%

cost_per_iter = (n_LF_evals*fev_cost + n_LF_grads*jev_cost + hf_fev_cost + hf_jev_cost)
cumsum_iter = np.cumsum(cost_per_iter,axis=1)
cumsum_iter = np.insert(cumsum_iter,0,n_lf_samps*(fev_cost +jev_cost) + hf_fev_cost + hf_jev_cost,axis=1)
cumsum_iter = cumsum_iter[:,:-1]
cost_per_iter_SGD = (hf_jev_cost)*np.ones(len(objs_quant_SGD[1]))
cumsum_iter_SGD = np.cumsum(cost_per_iter_SGD)
cost_per_iter_mlmc = n_lf_samps*(fev_cost +jev_cost) + hf_fev_cost + hf_jev_cost
cumsum_iter_mlmc = np.cumsum(cost_per_iter_mlmc*np.ones(len(objs_quant_MLMC[1])))
cost_per_iter_bfsvrg = n_lf_samps*(jev_cost) + hf_jev_cost
cumsum_iter_bfsvrg = np.cumsum(cost_per_iter_bfsvrg*np.ones(len(objs_quant_BFSVRG[1])))

#%%
plt.figure()
for ii in range(cumsum_iter.shape[0]):
    plt.plot(cumsum_iter[ii],objs[ii],label='STRUM',alpha=0.10,color='#1f77b4')
    # plt.plot(cumsum_iter_mlmc,objs_mlmc[ii],label='MLMC',alpha=0.10,color='#2ca02c')
    # plt.plot(cumsum_iter_SGD,objs_SGD[ii],label='SGD',alpha=0.10,color='#ff7f0e')

plt.plot(cumsum_iter_SGD,objs_quant_SGD[1],label='SGD',alpha=1,color='C0')
plt.fill_between(cumsum_iter_SGD, objs_quant_SGD[0], objs_quant_SGD[2], color='C0', alpha=0.25)
plt.plot(cumsum_iter_bfsvrg,objs_quant_BFSVRG[1],label='BFSVRG',alpha=1,color='C1')
plt.fill_between(cumsum_iter_bfsvrg, objs_quant_BFSVRG[0], objs_quant_BFSVRG[2], color='C1', alpha=0.25)
plt.plot(cumsum_iter_mlmc,objs_quant_MLMC[1],label='MLMC',alpha=1,color='C2')
plt.fill_between(cumsum_iter_mlmc, objs_quant_MLMC[0], objs_quant_MLMC[2], color='C2', alpha=0.25)
plt.xscale('log')
plt.yscale('log')
plt.xlabel("Number of HF Evaluations")
plt.ylabel("Objective")
plt.show()

#%%
from scipy.interpolate import interp1d

xs = np.logspace(0,2.3,1000)
all_lines = [interp1d(cumsum_iter[ii],objs[ii],kind="zero")(xs) for ii in range(cumsum_iter.shape[0])]

objs_quant_zero = np.quantile(np.array(all_lines),[0.2,0.5,0.8],axis=0)

plt.figure()
plt.step(cumsum_iter_SGD,objs_quant_SGD[1],label='SGD',alpha=1,color='C0',where='post')
plt.fill_between(cumsum_iter_SGD, objs_quant_SGD[0], objs_quant_SGD[2], color='C0', alpha=0.25,step='post')

plt.step(cumsum_iter_bfsvrg,objs_quant_BFSVRG[1],label='BFSVRG',alpha=1,color='C1',where='post')
plt.fill_between(cumsum_iter_bfsvrg, objs_quant_BFSVRG[0], objs_quant_BFSVRG[2], color='C1', alpha=0.25,step='post')

plt.step(cumsum_iter_mlmc,objs_quant_MLMC[1],label='MLMC',alpha=1,color='C2',where='post')
plt.fill_between(cumsum_iter_mlmc, objs_quant_MLMC[0], objs_quant_MLMC[2], color='C2', alpha=0.25,step='post')

plt.step(xs,objs_quant_zero[1],label='BISTRO',alpha=1,color='C3',where='post')
plt.fill_between(xs, objs_quant_zero[0], objs_quant_zero[2], color='C3', alpha=0.25,step='post')

sgd_line = plt.plot([],[],'-o',color='C0')
bfsvrg_line = plt.plot([],[],'-^',color='C1')
mlmc_line = plt.plot([],[],'-s',color='C2')
strum_line = plt.plot([],[],'-*',color='C3')

plt.yscale('log')
plt.xscale('log')
plt.xlabel("Cost (seconds)")
plt.ylabel("Objective")
plt.legend([sgd_line[0],bfsvrg_line[0],mlmc_line[0],strum_line[0]], ['SGD','BFSVRG','MLMC','BISTRO'])
plt.tight_layout()
plt.savefig("results.pdf", format="pdf")

#%%

# n_bins = 120
n_bins = 100
bin_edges = np.linspace(np.min(cumsum_iter), np.max(cumsum_iter), n_bins + 1)
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

y_binned = [[] for _ in range(n_bins)]
for ii in range(n_optimizers):
    inds = np.digitize(cumsum_iter[ii], bin_edges) - 1  # digitize returns bin index + 1
    for xi, yi, bin_idx in zip(cumsum_iter[ii], objs[ii], inds):
        if 0 <= bin_idx < n_bins:
            y_binned[bin_idx].append(yi)
            
y_median = np.array([np.nanmedian(ys) if ys else np.nan for ys in y_binned])
y_min = np.array([np.nanquantile(ys,0.2) if ys else np.nan for ys in y_binned])
y_max = np.array([np.nanquantile(ys,0.7) if ys else np.nan for ys in y_binned])

plt.figure()
plt.plot(cumsum_iter_SGD,objs_quant_SGD[1],label='SGD',alpha=1,color='C0')
# plt.plot(cumsum_iter_SGD[0],objs_quant_SGD[1][0],'o',color='C0')
plt.fill_between(cumsum_iter_SGD, objs_quant_SGD[0], objs_quant_SGD[2], color='C0', alpha=0.25)

plt.plot(cumsum_iter_bfsvrg,objs_quant_BFSVRG[1],label='BFSVRG',alpha=1,color='C1')
# plt.plot(cumsum_iter_bfsvrg[0],objs_quant_BFSVRG[1][0],'^',color='C1')
plt.fill_between(cumsum_iter_bfsvrg, objs_quant_BFSVRG[0], objs_quant_BFSVRG[2], color='C1', alpha=0.25)

# plt.plot(bin_centers,y_median,label='STRUM',alpha=0.75,color='#1f77b4')
# plt.fill_between(bin_centers, y_min, y_max, color='#1f77b4', alpha=0.1)
plt.plot(cumsum_iter_mlmc,objs_quant_MLMC[1],label='MLMC',alpha=1,color='C2')
# plt.plot(cumsum_iter_mlmc[0],objs_quant_MLMC[1][0],'s',color='C2')
plt.fill_between(cumsum_iter_mlmc, objs_quant_MLMC[0], objs_quant_MLMC[2], color='C2', alpha=0.25)
plt.plot(bin_edges[:-1],y_median,label='STRUM',alpha=1,color='C3')
# plt.plot(bin_edges[:-1][0],y_median[0],'*',color='C3')
plt.fill_between(bin_edges[:-1], y_min, y_max, color='C3', alpha=0.25)

sgd_line = plt.plot([],[],'-o',color='C0')
bfsvrg_line = plt.plot([],[],'-^',color='C1')
mlmc_line = plt.plot([],[],'-s',color='C2')
strum_line = plt.plot([],[],'-*',color='C3')

plt.yscale('log')
plt.xscale('log')
plt.xlabel("Cost (seconds)")
plt.ylabel("Objective")
plt.legend([sgd_line[0],bfsvrg_line[0],mlmc_line[0],strum_line[0]], ['SGD','BFSVRG','MLMC','STRUM'])
plt.tight_layout()
plt.savefig("results.pdf", format="pdf")


#%%
window_size = 50
running_variance = np.array([np.var(objs_quant_TR[1][i-window_size:i])  for i in range(window_size, len(objs_quant_TR[1])+1)])
running_variance_mlmc = np.array([np.var(objs_quant_MLMC[1][i-window_size:i])  for i in range(window_size, len(objs_quant_MLMC[1])+1)])
running_variance_SGD = np.array([np.var(objs_quant_SGD[1][i-window_size:i])  for i in range(window_size, len(objs_quant_SGD[1])+1)])
running_variance_BFSVRG = np.array([np.var(objs_quant_BFSVRG[1][i-window_size:i])  for i in range(window_size, len(objs_quant_BFSVRG[1])+1)])

plt.figure()
plt.plot(np.arange(window_size, len(objs_quant_SGD[1])+1), running_variance_SGD, label='SGD', alpha=0.75)
plt.plot(np.arange(window_size, len(objs_quant_BFSVRG[1])+1), running_variance_BFSVRG, label='BFSVRG', alpha=0.75)
plt.plot(np.arange(window_size, len(objs_quant_MLMC[1])+1), running_variance_mlmc, label='MLMC', alpha=0.75)
plt.plot(np.arange(window_size, len(objs_quant_TR[1])+1), running_variance, label='STRUM', alpha=0.75)
# plt.xscale('log')
plt.yscale('log')
plt.xlabel("Iteration")
plt.ylabel("Running Variance of Objective")
plt.legend()
#%%
running_mean = np.array([np.mean(objs_quant_TR[1][i-window_size:i])  for i in range(window_size, len(objs_quant_TR[1])+1)])
running_mean_mlmc = np.array([np.mean(objs_quant_MLMC[1][i-window_size:i])  for i in range(window_size, len(objs_quant_MLMC[1])+1)])
running_mean_SGD = np.array([np.mean(objs_quant_SGD[1][i-window_size:i])  for i in range(window_size, len(objs_quant_SGD[1])+1)])
running_mean_BFSVRG = np.array([np.mean(objs_quant_BFSVRG[1][i-window_size:i])  for i in range(window_size, len(objs_quant_BFSVRG[1])+1)])

plt.figure()
plt.plot(np.arange(window_size, len(objs_quant_SGD[1])+1), running_mean_SGD, label='SGD', alpha=0.75)
plt.plot(np.arange(window_size, len(objs_quant_BFSVRG[1])+1), running_mean_BFSVRG, label='BFSVRG', alpha=0.75)
plt.plot(np.arange(window_size, len(objs_quant_MLMC[1])+1), running_mean_mlmc, label='MLMC', alpha=0.75)
plt.plot(np.arange(window_size, len(objs_quant_TR[1])+1), running_mean, label='STRUM', alpha=0.75)
# plt.xscale('log')
plt.yscale('log')
plt.xlabel("Number of HF Evaluations")
plt.ylabel("Running Mean of Objective")
plt.legend()

#%%
optimizer_idx = 0
step_idx = -1
controls = locations_mlmc[optimizer_idx,step_idx].reshape((-1,2))
controls_MF = locations[optimizer_idx,step_idx].reshape((-1,2))
controls_BF = locations_BFSVRG[optimizer_idx,step_idx].reshape((-1,2))

linspace_orig = np.linspace(0,1,num_nodes)
linspace = np.linspace(0,1,num_steps_HF)
time_array = np.arange(0,num_steps_HF)*dt
node_time = np.linspace(0,num_steps_HF*dt,num_nodes)

con_func_0 = cs.InterpolatedUnivariateSpline(linspace_orig,controls[:,0],k=3)
con_func_1 = cs.InterpolatedUnivariateSpline(linspace_orig,controls[:,1],k=3)
controls_full = jnp.vstack((con_func_0(linspace),con_func_1(linspace))).T
con_func_0 = cs.InterpolatedUnivariateSpline(linspace_orig,controls_MF[:,0],k=3)
con_func_1 = cs.InterpolatedUnivariateSpline(linspace_orig,controls_MF[:,1],k=3)
controls_full_MF = jnp.vstack((con_func_0(linspace),con_func_1(linspace))).T
con_func_0 = cs.InterpolatedUnivariateSpline(linspace_orig,controls_BF[:,0],k=3)
con_func_1 = cs.InterpolatedUnivariateSpline(linspace_orig,controls_BF[:,1],k=3)
controls_full_BF = jnp.vstack((con_func_0(linspace),con_func_1(linspace))).T

fig, axs = plt.subplots(nrows=1,ncols=2,figsize=(10,5),sharex=True)
axs[0].plot(time_array,np.rad2deg(controls_full_BF[:,0]),color='C1')
axs[0].plot(node_time,np.rad2deg(controls_BF[:,0]),'o',color='C1')
axs[1].plot(time_array,np.rad2deg(controls_full_BF[:,1]),color='C1')
axs[0].plot(time_array,np.rad2deg(controls_full[:,0]),color='g')
axs[1].plot(time_array,np.rad2deg(controls_full[:,1]),color='g')
axs[0].plot(time_array,np.rad2deg(controls_full_MF[:,0]),color='r')
axs[1].plot(time_array,np.rad2deg(controls_full_MF[:,1]),color='r')

plt.legend(['BFSVRG','MLMC','BISTRO'])
axs[0].set_xlabel('Time (s)')
axs[0].set_ylabel('Angle of Attack (deg)')
axs[1].set_xlabel('Time (s)')
axs[1].set_ylabel('Bank Angle (deg)')
plt.tight_layout()

#%%

fig, ax1 = plt.subplots()

# First y-axis: Angle of Attack
l1, = ax1.plot(time_array, np.rad2deg(controls_full_BF[:,0]), color='C1')
_, = ax1.plot(node_time, np.rad2deg(controls_BF[:,0]),'^', color='C1')
l2, = ax1.plot(time_array, np.rad2deg(controls_full[:,0]), color='g')
_, = ax1.plot(node_time, np.rad2deg(controls[:,0]),'s', color='g')
l3, = ax1.plot(time_array, np.rad2deg(controls_full_MF[:,0]), color='r')
_, = ax1.plot(node_time, np.rad2deg(controls_MF[:,0]),'*', color='r')
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Angle of Attack (deg)', color='k')
ax1.tick_params(axis='y', labelcolor='k')

# Second y-axis: Bank Angle
ax2 = ax1.twinx()
l4, = ax2.plot(time_array, np.rad2deg(controls_full_BF[:,1]), color='C1', linestyle='--')
_, = ax2.plot(node_time, np.rad2deg(controls_BF[:,1]),'^', color='C1')
l5, = ax2.plot(time_array, np.rad2deg(controls_full[:,1]), color='g', linestyle='--')
_, = ax2.plot(node_time, np.rad2deg(controls[:,1]),'s', color='g')
l6, = ax2.plot(time_array, np.rad2deg(controls_full_MF[:,1]), color='r', linestyle='--')
_, = ax2.plot(node_time, np.rad2deg(controls_MF[:,1]),'*', color='r')
ax2.set_ylabel('Bank Angle (deg)', color='k')
ax2.tick_params(axis='y', labelcolor='k')

# Legend
# method_legend = plt.legend([l1, l2, l3], ['BFSVRG', 'MLMC', 'STRUM'], loc='upper left')
style_legend = plt.legend(
    [l1, l4], 
    ['Angle of Attack', 'Bank Angle'], 
    loc='upper right'
)

# fig.add_artist(method_legend)
plt.tight_layout()
plt.savefig("controls_plot.pdf", format="pdf")
plt.show()

#%%



bfsvrg_data = []
mlmc_data = []
strum_data = []

bfsvrg_conts = []
mlmc_conts = []
strum_conts = []

for ii in range(n_optimizers):
    step_idx = -1
    controls = locations_mlmc[ii,step_idx].reshape((-1,2))
    controls_MF = locations[ii,step_idx].reshape((-1,2))
    controls_BF = locations_BFSVRG[ii,step_idx].reshape((-1,2))

    mlmc_conts.append(controls)
    strum_conts.append(controls_MF)
    bfsvrg_conts.append(controls_BF)

    linspace_orig = np.linspace(0,1,num_nodes)
    linspace = np.linspace(0,1,num_steps_HF)
    time_array = np.arange(0,num_steps_HF)*dt
    node_time = np.linspace(0,num_steps_HF*dt,num_nodes)

    con_func_0 = cs.InterpolatedUnivariateSpline(linspace_orig,controls[:,0],k=3)
    con_func_1 = cs.InterpolatedUnivariateSpline(linspace_orig,controls[:,1],k=3)
    controls_full = jnp.vstack((con_func_0(linspace),con_func_1(linspace))).T
    mlmc_data.append(controls_full)
    con_func_0 = cs.InterpolatedUnivariateSpline(linspace_orig,controls_MF[:,0],k=3)
    con_func_1 = cs.InterpolatedUnivariateSpline(linspace_orig,controls_MF[:,1],k=3)
    controls_full_MF = jnp.vstack((con_func_0(linspace),con_func_1(linspace))).T
    strum_data.append(controls_full_MF)
    con_func_0 = cs.InterpolatedUnivariateSpline(linspace_orig,controls_BF[:,0],k=3)
    con_func_1 = cs.InterpolatedUnivariateSpline(linspace_orig,controls_BF[:,1],k=3)
    controls_full_BF = jnp.vstack((con_func_0(linspace),con_func_1(linspace))).T
    bfsvrg_data.append(controls_full_BF)

bfsvrg_quants = np.quantile(bfsvrg_data,[0.2,0.5,0.8],axis=0)
mlmc_quants = np.quantile(mlmc_data,[0.2,0.5,0.8],axis=0)
strum_quants = np.quantile(strum_data,[0.2,0.5,0.8],axis=0)
bfsvrg_con_quants = np.quantile(bfsvrg_conts,[0.2,0.5,0.8],axis=0)
mlmc_con_quants = np.quantile(mlmc_conts,[0.2,0.5,0.8],axis=0)
strum_con_quants = np.quantile(strum_conts,[0.2,0.5,0.8],axis=0)

#%%
fig, ax1 = plt.subplots()
ax2 = ax1.twinx()
# First y-axis: Angle of Attack
l1, = ax1.plot(time_array, np.rad2deg(bfsvrg_quants[1][:,0]), color='C1')
ax1.fill_between(time_array,np.rad2deg(bfsvrg_quants[0][:,0]),np.rad2deg(bfsvrg_quants[2][:,0]),alpha=0.25, color='C1')
_, = ax1.plot(node_time, np.rad2deg(bfsvrg_con_quants[1][:,0]),'^', color='C1')
l2, = ax1.plot(time_array, np.rad2deg(mlmc_quants[1][:,0]), color='g')
ax1.fill_between(time_array,np.rad2deg(mlmc_quants[0][:,0]),np.rad2deg(mlmc_quants[2][:,0]),alpha=0.25, color='g')
_, = ax1.plot(node_time, np.rad2deg(mlmc_con_quants[1][:,0]),'s', color='g')
l3, = ax1.plot(time_array, np.rad2deg(strum_quants[1][:,0]), color='r')
ax1.fill_between(time_array,np.rad2deg(strum_quants[0][:,0]),np.rad2deg(strum_quants[2][:,0]),alpha=0.25, color='r')
_, = ax1.plot(node_time, np.rad2deg(strum_con_quants[1][:,0]),'*', color='r')
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Angle of Attack (deg)', color='k')
ax1.tick_params(axis='y', labelcolor='k')

# Second y-axis: Bank Angle
l4, = ax2.plot(time_array, np.rad2deg(bfsvrg_quants[1][:,1]), color='C1', linestyle='--')
ax2.fill_between(time_array,np.rad2deg(bfsvrg_quants[0][:,1]),np.rad2deg(bfsvrg_quants[2][:,1]),alpha=0.25, color='C1')
_, = ax2.plot(node_time, np.rad2deg(bfsvrg_con_quants[1][:,1]),'^', color='C1')
l5, = ax2.plot(time_array, np.rad2deg(mlmc_quants[1][:,1]), color='g', linestyle='--')
ax2.fill_between(time_array,np.rad2deg(mlmc_quants[0][:,1]),np.rad2deg(mlmc_quants[2][:,1]),alpha=0.25, color='g')
_, = ax2.plot(node_time, np.rad2deg(mlmc_con_quants[1][:,1]),'s', color='g')
l6, = ax2.plot(time_array, np.rad2deg(strum_quants[1][:,1]), color='r', linestyle='--')
ax2.fill_between(time_array,np.rad2deg(strum_quants[0][:,1]),np.rad2deg(strum_quants[2][:,1]),alpha=0.25, color='r')
_, = ax2.plot(node_time, np.rad2deg(strum_con_quants[1][:,1]),'*', color='r')
ax2.set_ylabel('Bank Angle (deg)', color='k')
ax2.tick_params(axis='y', labelcolor='k')

# Legend
# method_legend = plt.legend([l1, l2, l3], ['BFSVRG', 'MLMC', 'STRUM'], loc='upper left')
style_legend = plt.legend(
    [l1, l4], 
    ['Angle of Attack', 'Bank Angle'], 
    loc='upper right'
)
plt.tight_layout()
plt.savefig("controls_plot.pdf", format="pdf")
plt.show()
#%%


mpl.rcParams.update({'font.size': 20})

fig, axs = plt.subplots(nrows=2,ncols=3,figsize=(15,10),sharex=True)

n_samps_plot = 100
uncs = sampler(n_samps_plot)
for ii in range(n_samps_plot):
    nom_state = d.run_flight_500(high_func.dt,controls_full,uncs[ii])
    axs[0,0].plot(time_array,nom_state[:num_steps_HF,0],alpha=0.1,color='g')
    axs[0,1].plot(time_array,jnp.rad2deg(nom_state[:num_steps_HF,1]),alpha=0.1,color='g')
    axs[0,2].plot(time_array,jnp.rad2deg(nom_state[:num_steps_HF,2]),alpha=0.1,color='g')
    axs[1,0].plot(time_array,(nom_state[:num_steps_HF,3]),alpha=0.1,color='g')
    axs[1,1].plot(time_array,jnp.rad2deg(nom_state[:num_steps_HF,4]),alpha=0.1,color='g')
    axs[1,2].plot(time_array,jnp.rad2deg(nom_state[:num_steps_HF,5]),alpha=0.1,color='g')

    nom_state = d.run_flight_500(high_func.dt,controls_full_MF,uncs[ii])
    axs[0,0].plot(time_array,nom_state[:num_steps_HF,0],alpha=0.1,color='r')
    axs[0,1].plot(time_array,jnp.rad2deg(nom_state[:num_steps_HF,1]),alpha=0.1,color='r')
    axs[0,2].plot(time_array,jnp.rad2deg(nom_state[:num_steps_HF,2]),alpha=0.1,color='r')
    axs[1,0].plot(time_array,(nom_state[:num_steps_HF,3]),alpha=0.1,color='r')
    axs[1,1].plot(time_array,jnp.rad2deg(nom_state[:num_steps_HF,4]),alpha=0.1,color='r')
    axs[1,2].plot(time_array,jnp.rad2deg(nom_state[:num_steps_HF,5]),alpha=0.1,color='r')

red_line = mlines.Line2D([], [], color='red', label='BISTRO')
green_line = mlines.Line2D([], [], color='green', label='MLMC')

axs[1,2].set_xlabel('Time (s)')
axs[0,2].set_ylabel('Latitude (deg)')
axs[1,1].set_ylabel('Climb Angle (deg)')
axs[1,0].set_ylabel('Velocity (ft/s)')
axs[1,1].set_xlabel('Time (s)')
axs[0,1].legend(handles=[red_line, green_line])
axs[1,0].set_xlabel('Time (s)')
axs[0,1].set_ylabel('Longitude (deg)')
axs[1,2].set_ylabel('Heading Angle (deg)')
axs[0,0].set_ylabel('Altitude (ft)')
plt.tight_layout()

mpl.rcParams.update({'font.size': 16})


# %%


history_length = 5
alpha_values = np.linspace(0.2, 1.0, history_length)

fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(10, 5), sharex=True)
lines_aoa = [axs[0].plot([], [], 'r', alpha=alpha_values[i])[0] for i in range(history_length)]
lines_bank = [axs[1].plot([], [], 'r', alpha=alpha_values[i])[0] for i in range(history_length)]
iteration_text = axs[1].text(0.95, 0.90, '', transform=axs[1].transAxes, ha='right', fontsize=12, fontweight='bold')

lines_aoa_nLF = [axs[0].plot([], [], 'g', alpha=alpha_values[i])[0] for i in range(history_length)]
lines_bank_nLF = [axs[1].plot([], [], 'g', alpha=alpha_values[i])[0] for i in range(history_length)]

axs[0].set_xlim(time_array[0], time_array[-1])
axs[0].set_ylim(15, 45)  # Adjust based on expected AoA range
axs[1].set_ylim(-75, -38)  # Adjust based on expected Bank Angle range
axs[0].set_xlabel('Time (s)')
axs[0].set_ylabel('Angle of Attack (deg)')
axs[1].set_xlabel('Time (s)')
axs[1].set_ylabel('Bank Angle (deg)')
axs[1].legend(handles=[red_line, green_line])

def update(ii):
    start_idx = max(0, ii - history_length + 1)  # Ensure we don't go out of bounds
    past_indices = list(range(start_idx, ii + 1))  # Get up to the last 5 iterations
    # Fill in the lines in order, ensuring older ones get faded
    for jj, idx in enumerate(past_indices):
        controls = locations[idx].reshape((-1, 2))
        con_func_0 = cs.InterpolatedUnivariateSpline(linspace_orig, controls[:, 0], k=3)
        con_func_1 = cs.InterpolatedUnivariateSpline(linspace_orig, controls[:, 1], k=3)
        controls_full = jnp.vstack((con_func_0(linspace), con_func_1(linspace))).T
        lines_aoa[jj].set_data(time_array, np.rad2deg(controls_full[:, 0]))  # AoA
        lines_bank[jj].set_data(time_array, np.rad2deg(controls_full[:, 1]))  # Bank Angle

        controls = locations_mlmc[idx].reshape((-1, 2))
        con_func_0 = cs.InterpolatedUnivariateSpline(linspace_orig, controls[:, 0], k=3)
        con_func_1 = cs.InterpolatedUnivariateSpline(linspace_orig, controls[:, 1], k=3)
        controls_full = jnp.vstack((con_func_0(linspace), con_func_1(linspace))).T
        lines_aoa_nLF[jj].set_data(time_array, np.rad2deg(controls_full[:, 0]))  # AoA
        lines_bank_nLF[jj].set_data(time_array, np.rad2deg(controls_full[:, 1]))  # Bank Angle

        
    iteration_text.set_text(f'Iteration: {ii}')

    return lines_aoa + lines_bank

frames = np.arange(0,len(objs),1)
ani = animation.FuncAnimation(fig, update, frames=frames, blit=True, repeat=False)
plt.tight_layout()
ani.save(filename="./saves/trajectory/control_animation.gif", writer="pillow",fps=(len(frames)/45))
plt.show()
# %%

# Setup

n_samps_plot = 100
uncs = sampler(n_samps_plot)

# Precompute trajectories
trajectories = []
for ii in range(n_samps_plot):
    nom_state = d.run_flight_500(high_func.dt, controls_full_MF, uncs[ii])
    trajectories.append(nom_state[:num_steps_HF])


mpl.rcParams.update({'font.size': 16})

fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(8, 4))

# Prepare empty lines for updating
lines_alt = [axs[0].plot([], [], alpha=0.1, color='r')[0] for _ in range(n_samps_plot)]
lines_latlon = [axs[1].plot([], [], alpha=0.1, color='r')[0] for _ in range(n_samps_plot)]

# Axis labels
axs[0].set_xlabel('Time (s)')
axs[1].set_xlabel('Longitude (deg)')
axs[0].set_ylabel('Altitude (ft)')
axs[1].set_ylabel('Latitude (deg)')

axs[0].set_xlim(time_array[0], time_array[-1])
axs[0].set_ylim(min(traj[:,0].min() for traj in trajectories),
                max(traj[:,0].max() for traj in trajectories))

lon = [jnp.rad2deg(traj[:,1]) for traj in trajectories]
lat = [jnp.rad2deg(traj[:,2]) for traj in trajectories]
axs[1].set_xlim(min([x.min() for x in lon]), max([x.max() for x in lon]))
axs[1].set_ylim(min([y.min() for y in lat]), max([y.max() for y in lat]))

plt.tight_layout()
# Animation update function
def update(frame):
    for i in range(n_samps_plot):
        lines_alt[i].set_data(time_array[:frame], trajectories[i][:frame, 0])
        lines_latlon[i].set_data(lon[i][:frame], lat[i][:frame])
    return lines_alt + lines_latlon

# Animate
ani = animation.FuncAnimation(fig, update, frames=np.arange(0,num_steps_HF,200), interval=100,blit=True)

plt.tight_layout()
ani.save(filename="./saves/trajectory/trajectory.gif", writer="pillow")
plt.show()

#%%
data = np.random.randn(1000)

import scipy as sp


nsamps = 6

norm = sp.stats.norm()
norm_samp = sp.stats.norm(scale=1/np.sqrt(nsamps))

plt.figure()
xs = np.linspace(-3,3,1000)
plt.plot(xs,norm_samp.pdf(xs),c='C1',label='Mean Estimate Distribution')
plt.plot(xs,norm.pdf(xs),c='C0',label='Objective Function Distribution')
plt.axvline(data[:nsamps].mean(),linestyle='--',c='k',label='Mean Estimate')
plt.legend(bbox_to_anchor=(1,1))
plt.ylabel("Probability Density")
plt.xlabel("Objective Function")

#%%
plt.show()
exit()

# Setup
fig, ax = plt.subplots(figsize=(1.25*5, 1.25*4))
xs = np.linspace(-2.5, 2.5, 1000)
norm = sp.stats.norm()

# Plot the true distribution once
true_pdf, = ax.plot(xs, norm.pdf(xs), c='C0', label='Objective Function Distribution')

# Dynamic plots
estimate_pdf, = ax.plot([], [], c='C1', label='Mean Estimate Distribution')
mean_line = ax.axvline(0, linestyle='--', c='k', label='Mean Estimate')
sample_text = ax.set_title("")


# Labels
ax.set_xlabel("Objective Function")
ax.set_ylabel("Probability Density")
ax.set_ylim(0, 4.0)

# Max number of samples
max_nsamps = 100

# Update function
def update(nsamps):
    if nsamps == 0:
        estimate_pdf.set_data([], [])
        mean_line.set_xdata([0])
        return estimate_pdf, mean_line

    sample_mean = np.mean(data[:nsamps])
    norm_samp = sp.stats.norm(loc=0, scale=1/np.sqrt(nsamps))
    estimate_pdf.set_data(xs, norm_samp.pdf(xs))
    mean_line.set_xdata([sample_mean])
    sample_text.set_text(f'Number of Samples = {nsamps}')
    return estimate_pdf, mean_line

# Create animation
ani = animation.FuncAnimation(fig, update, frames=np.arange(1, max_nsamps+1, 2), interval=100, blit=True)

plt.tight_layout()
ani.save(filename="./saves/trajectory/mean_distribution.gif", writer="pillow")
plt.show()


#%%

high_func = lambda x: x**4 -3* x**3 + x**2 + x
# shift = -0.25
shift = -0.5
# low_func = lambda x: (x-shift)**4 -3* (x-shift)**3 + (x-shift)**2 + (x-shift) - 1
low_func = lambda x:  0.3*(x-shift)**2 - 2.5

random_samps = 0.2 * np.random.randn(1000)
random_samps_unc = -0.75*random_samps + 0.1 * np.random.randn(1000)
# random_samps_unc = random_samps

# Setup
fig, ax = plt.subplots(figsize=(1.25*5, 1.25*4))
xs = np.linspace(-0.82,2.5,1000)


# Dynamic plots
# high_func_plot, = ax.plot([], [], c='C0', label='High-Fidelity',alpha=0.5)
# low_func_plot, = ax.plot([], [], c='C1', label='Low-Fidelity',alpha=0.5)


# Labels
ax.set_ylabel("Objective Function")
ax.set_xlabel("Decision Variable")
ax.set_ylim(-3.1,2)
ax.set_xlim(-0.82,2.5)

# Max number of samples
max_nsamps = 30

# Update function
def update(nsamps):

    line, = ax.plot(xs, high_func(xs)+random_samps[nsamps],alpha=0.5,c='C0')
    line2, = ax.plot(xs, low_func(xs)+random_samps_unc[nsamps],alpha=0.5,c='C1')
    # low_func_plot.set_data(xs, low_func(xs)+random_samps[nsamps])

    return line,line2

# Create animation
ani = animation.FuncAnimation(fig, update, frames=np.arange(1, max_nsamps+1, 2), interval=500, blit=True)

plt.tight_layout()
ani.save(filename="./saves/trajectory/correlation_plot_func_unc.gif", writer="pillow")
plt.show()

#%%

high_func = lambda x: x**4 -3* x**3 + x**2 + x
high_func_grad = lambda x: 4*x**3 -3*3* x**2 + 2*x + 1
shift = -0.25
# shift = -0.5
low_func = lambda x: (x-shift)**4 -3* (x-shift)**3 + (x-shift)**2 + (x-shift) - 1
low_func_grad = lambda x: 4*(x-shift)**3 -3*3* (x-shift)**2 + 2*(x-shift) + 1
# low_func = lambda x:  0.3*(x-shift)**2 - 2.5

random_samps = 0.2 * np.random.randn(1000)
random_samps_unc = -0.75*random_samps + 0.1 * np.random.randn(1000)
# random_samps_unc = random_samps

# Setup
fig, ax = plt.subplots(figsize=(1.25*5, 1.25*4))
xs = np.linspace(-0.82,2.5,1000)

# Max number of samples
max_nsamps = 30
trust_region  = 0.2

fixed_point = 1.3
fixed_point = fixed_point+trust_region
fixed_point = fixed_point+trust_region
fixed_point = fixed_point+trust_region
plt.plot(xs, high_func(xs),alpha=1,c='C0')
plt.plot(xs, low_func(xs) 
         + (high_func(fixed_point) - low_func(fixed_point))
         + (high_func_grad(fixed_point) - low_func_grad(fixed_point))*(xs-fixed_point)
         ,alpha=1,c='C1')
# plt.plot(fixed_point+trust_region,high_func(fixed_point+trust_region),'o',c='C3')
plt.axvline(x=fixed_point-trust_region,linestyle='--',c='k')
plt.axvline(x=fixed_point+trust_region,linestyle='--',c='k')
# Labels
plt.plot(fixed_point,high_func(fixed_point),'o',c='C2')
ax.set_ylabel("Objective Function")
ax.set_xlabel("Decision Variable")
ax.set_ylim(-5.1,2)
ax.set_xlim(-0.82,2.5)


plt.tight_layout()
plt.show()


#%%