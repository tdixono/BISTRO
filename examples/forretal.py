#%%
import numpy as np
import matplotlib.pyplot as plt
import bistro.bistro as b
import matplotlib as mpl
from scipy.optimize import minimize

np.random.seed(0)

mpl.rcParams.update({'font.size': 16})
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.family'] = 'STIXGeneral'

dim = 1
true_hf = lambda x, u: (6*x-2)**2 * np.sin(12*x-4) + np.sqrt(15+0.05*x)*u
def true_hf_grad(x, u):
    g = np.zeros_like(x, dtype=float)
    eps = 1e-8
    center = true_hf(x,u)
    for ii in range(len(g)):
        x[ii] += eps
        eva = true_hf(x,u)
        x[ii] -= eps
        g[ii] = (eva - center)/eps
    return g

kappa = 0.9
# kappa = 0.1
true_lf2 = lambda x, u: (-2-kappa**2+4*kappa)*((6*x-2)**2 * np.sin(12*x-4)) + 10*(x-0.5) - 5 + np.sqrt(15+0.05*x)*u

def true_lf2_grad(x, u):
    g = np.zeros_like(x, dtype=float)
    eps = 1e-8
    center = true_lf2(x,u)
    for ii in range(len(g)):
        x[ii] += eps
        eva = true_lf2(x,u)
        x[ii] -= eps
        g[ii] = (eva - center)/eps
    return g

#%%
plt.figure()
xs = np.linspace(0,1,1000)
plt.plot(xs,true_hf(xs,0))
plt.plot(xs,true_lf2(xs,0))
fix_point = np.array([0.6])
plt.plot(xs,true_lf2(xs,0) - true_lf2(fix_point,0) + true_hf(fix_point,0) + (xs-fix_point)*(true_hf_grad(fix_point,0)-true_lf2_grad(fix_point,0)))

#%%
class high_function:
    def __call__(self,x,u):
        return true_hf(x,u)

    def gradient(self,x,u):
        return true_hf_grad(x,u)

class low_function:
    def __call__(self,x,u):
        return true_lf2(x,u)

    def gradient(self,x,u):
        return true_lf2_grad(x,u)

high_func = high_function()
low_func = low_function()


# stds = np.array([1,0.1])
def sampler(n):
    return 1*np.random.randn(n)
    # return np.random.randn(n,2) @ np.diag(stds)

#%%


dim_HF = dim

n_hf_samps = 1
# n_lf_samps = 10
n_lf_samps_trust = 1
# n_lf_samps = 10
n_lf_samps = 2
# n_lf_samps = 30
n_iters = 190
n_stop_samps = n_iters*n_hf_samps

noptimizers = 20

init_learning_rate = 0.001
burn_in_value = 2000

# num_bfsvrg_iters = 20

# init_guesses = 0.5*np.ones((noptimizers,dim))
# init_guesses = 0.5*np.ones((noptimizers,dim))
init_guesses = 0.6*np.ones((noptimizers,dim))
# init_guesses = 0.9*np.ones((noptimizers,dim))
# init_guesses = 0.8*np.ones((noptimizers,dim))
# init_guesses = np.random.rand(noptimizers,dim)
#%%

# true_hf = lambda x, u: np.sum(10*(x[1:] - x[:-1]**2)**2 + (1-x[:-1])**2) + u[0]*x[0]**2


samples = sampler(10)
# result = minimize(lambda x: np.mean([true_hf(x,s) for s in samples]),init_guesses[0],options={'maxiter':50},bounds=[(-2,2),(-2,2)])
result = minimize(lambda x: np.mean([true_hf(x,s) for s in samples]),init_guesses[0],bounds=[(0,1)])
print(result)
#%%


all_objs = np.zeros((noptimizers,n_iters+1))
all_distances = np.zeros((noptimizers,n_iters))
all_locations = np.zeros((noptimizers,n_iters+1,dim_HF))
all_n_LF_evals = np.zeros((noptimizers,n_iters+1))
all_n_LF_grads = np.zeros((noptimizers,n_iters+1))
for ii in range(noptimizers):
    print("Optimizer: ", ii)
    optim = b.BISTRO(high_func, low_func, sampler, dim_HF, 
                        # init_trust_region_size=0.3,
                        # init_trust_region_size=0.4,
                        init_trust_region_size=0.5,
                        # init_trust_region_size=0.01,
                        bounds=[(0,1)],
                        n_hf_samps_per_iter=n_hf_samps,n_lf_samps_per_iter=n_lf_samps,n_lf_samps_trust=n_lf_samps_trust,
                        n_stop_samps=n_stop_samps,init_learning_rate=init_learning_rate,burn_in_value=burn_in_value)


    optim(init_guesses[ii])

    all_distances[ii] = optim.distances
    all_locations[ii] = np.array(optim.locations)
    all_objs[ii] = [opt[0].item() for opt in optim.results]

    all_n_LF_evals[ii] = optim.opt_data['n_lf_evals']
    all_n_LF_grads[ii] = optim.opt_data['n_lf_grad_evals']

np.save('./saves/forretal/objectives.npy',all_objs)
np.save('./saves/forretal/locations.npy',all_locations)
np.save('./saves/forretal/distances.npy',all_distances)
np.save('./saves/forretal/n_LF_evals.npy',all_n_LF_evals)
np.save('./saves/forretal/n_LF_grads.npy',all_n_LF_grads)



#%%

objs = np.load('./saves/forretal/objectives.npy')
n_LF_evals = np.load('./saves/forretal/n_LF_evals.npy')
n_LF_grads = np.load('./saves/forretal/n_LF_grads.npy')
locations = np.load('./saves/forretal/locations.npy')
distances = np.load('./saves/forretal/distances.npy')

if kappa==0.9:
    astro_bfdf = np.array([
        [0, 1.2007011393514464],
        [14.406358668653706, 1.2007011393514464],
        [14.157973174366592, -3.6511831726555655],
        [16.145057128663687, -3.714285714285715],
        [16.14505712866369, -4.275197195442581],
        [16.890213611525056, -4.331288343558279],
        [16.89021361152506, -4.660823838737953],
        [30.054644808743152, -4.660823838737949],
        [29.80625931445602, -5.684487291849256],
        [30.054644808743184, -5.79666958808063],
        [33.78042722305017, -5.803680981595093],
        [35.519125683060096, -5.936897458369852],
        [50.67064083457528, -5.943908851884314],
        [51.167411823149536, -6.028045574057845],
        [78.9865871833085, -6.021034180543385],
        [80.22851465474412, -6.063102541630149],
        [265.27570789865877, -6.021034180543382],
        [266.7660208643815, -6.063102541630153],
        [342.2752111276701, -6.091148115687994],
        [499.75161450571284, -6.077125328659071]
    ])
    astro_df = np.array([
        [0, 1.2147239263803682],
        [19.870839542970664, 1.2147239263803682],
        [19.870839542970668, -3.4548641542506577],
        [22.354694485842003, -4.282208588957055],
        [24.34177844013908, -4.66082383873795],
        [30.303030303030297, -4.660823838737951],
        [30.3030303030303, -5.460122699386504],
        [35.27074018877296, -5.712532865907099],
        [49.18032786885245, -5.726555652936022],
        [49.67709885742673, -5.99298860648554],
        [52.16095380029806, -6.021034180543384],
        [69.54793840039741, -6.049079754601228],
        [153.5022354694486, -6.063102541630152],
        [154.99254843517141, -5.964943032427695],
        [166.41828117237955, -5.978965819456619],
        [182.8117237953304, -5.978965819456618],
        [196.72131147540983, -5.866783523225241],
        [210.13412816691505, -5.908851884312008],
        [215.598609041232, -5.950920245398773],
        [218.08246398410336, -5.908851884312006],
        [229.01142573273722, -5.99298860648554],
        [230.50173869846006, -6.06310254163015],
        [277.19821162444117, -6.049079754601227],
        [278.19175360158965, -5.8667835232252425],
        [290.61102831594627, -5.85276073619632],
        [305.0173869846001, -5.85276073619632],
        [321.9076005961252, -5.838737949167397],
        [366.120218579235, -5.824715162138476],
        [367.61053154495784, -5.684487291849257],
        [377.54595131644305, -5.684487291849256],
        [379.0362642821659, -5.600350569675724],
        [389.4684550422255, -5.628396143733567],
        [401.3909587680079, -5.642418930762489],
        [403.8748137108792, -5.684487291849255],
        [481.37108792846493, -5.6985100788781775],
        [499.75161450571284, -5.7546012269938664]
    ])
elif kappa==0.1:
    astro_bfdf = np.array([
        [0.2513826043238341, 1.197866883654247],
        [39.969834087481175, 1.1973030014681507],
        [40.47259929612875, -2.976617179759275],
        [45.50025138260434, -2.9908855403922674],
        [46.0030165912519, -3.274832340963107],
        [46.505781799899445, -3.5445821583928647],
        [49.52237305178485, -3.5446249848880114],
        [50.02513826043238, -3.9279506674464284],
        [50.527903469079966, -4.297079366863762],
        [56.561085972850684, -4.325558986136221],
        [64.6053293112117, -4.354067156405442],
        [64.60532931121168, -4.907749498907656],
        [78.68275515334341, -4.978934271590419],
        [88.23529411764709, -5.0358578213893805],
        [97.28506787330318, -5.092774233439149],
        [103.06686777275019, -5.206432182683506],
        [105.83207642031174, -5.3626382548559635],
        [127.4509803921569, -5.405536127494428],
        [178.73303167420815, -5.448855127335167],
        [238.562091503268, -5.520689435194319],
        [257.1644042232278, -5.87587811044145],
        [272.7501256913022, -5.904493346948538],
        [449.7234791352439, -5.94959678408705],
        [499.49723479135247, -5.950303421256967]
    ])
    astro_df = np.array([
        [-0.25138260432376874, 1.1978740214034378],
        [19.356460532931116, -3.4732118042311333],
        [21.870286576168944, -4.2966725151598695],
        [24.384112619406746, -4.651632782432887],
        [29.914529914529922, -5.460939336715687],
        [31.422825540472612, -5.64552153079733],
        [34.942182001005534, -5.7165564107470805],
        [49.52237305178483, -6.000703068295272],
        [70.13574660633486, -6.057783648576437],
        [154.09753645047763, -5.987990736985939],
        [168.67772750125692, -6.00239471485356],
        [182.75515334338866, -6.002594571830911],
        [187.28004022121672, -5.917476912727135],
        [196.83257918552042, -5.860824597397437],
        [209.90447461035694, -5.889404145158571],
        [217.94871794871796, -5.903715332286709],
        [230.01508295625945, -6.0600534528192025],
        [277.27501256913024, -5.876163620409094],
        [290.34690799396685, -5.833758252464815],
        [305.93262946204135, -5.862373488971905],
        [322.02111613876326, -5.834207930663854],
        [367.2699849170438, -5.692880496680228],
        [378.33081950729013, -5.607855628315935],
        [389.39165409753645, -5.636406625080307],
        [401.9607843137255, -5.693373001374415],
        [482.4032176973355, -5.72290900752715],
        [499.49723479135247, -5.779939623563979]
    ])

hf_cost = 1
hf_grad_cost = 2*hf_cost
# lf_cost = 0.1
lf_cost = 0.1
lf_grad_cost = 2*lf_cost

switch_iter = np.max(np.cumsum(n_LF_grads!=n_hf_samps+n_lf_samps,axis=1),axis=1)
eval_costs = np.zeros((noptimizers,n_iters+1))
for ii in range(noptimizers):
    eval_costs[ii,:switch_iter[ii]] += hf_cost + lf_cost*n_LF_evals[ii,:switch_iter[ii]]
strum_per_iter_cost = n_LF_grads*(lf_grad_cost) + hf_grad_cost*np.ones((noptimizers,n_iters+1)) + eval_costs
sgd_per_iter_cost = hf_grad_cost*np.ones((n_iters+1))

last_iter = np.argmax(np.cumsum(np.cumsum(strum_per_iter_cost,axis=1)<500,axis=1),axis=1)
#%%

# objectives = np.array([true_hf(l,[0,0]) for l in locations[ii]][:last_iter])
# obj_quants = np.quantile(objectives,[0.05,0.5,0.95],axis=0)

mpl.rcParams.update({'font.size': 18})
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.family'] = 'STIXGeneral'

plt.figure()
# for ii in range(noptimizers):
ii=2
plt.step(np.cumsum(strum_per_iter_cost[ii])[:last_iter[ii]],[true_hf(l,[0]) for l in locations[ii]][:last_iter[ii]],c='C0',alpha=1,where='post',label="BISTRO",linewidth=3)
plt.step(astro_bfdf[:,0],astro_bfdf[:,1],c='C1',label="ASTRO-BFDF",linewidth=3,where='post')
plt.step(astro_df[:,0],astro_df[:,1],c='C2',label="ASTRO-DF",linewidth=3,where='post')
plt.ylim(top=0)
plt.xlim(left=0,right=300)
plt.legend()
plt.ylabel("Objective Function")
plt.xlabel("Budget")
plt.tight_layout()
# plt.savefig('./forretal_9.pdf')

#%%
plt.figure()
for ii in range(noptimizers):
    plt.plot(np.cumsum(strum_per_iter_cost[ii])[:last_iter[ii]],objs[ii][:last_iter[ii]],c='blue',alpha=0.1)


plt.show()

# %%
