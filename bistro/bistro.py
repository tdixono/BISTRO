import numpy as np
from scipy.optimize import minimize

class CorrectedSurrogate:
    '''
    Surrogate requires __call__(x,s) and gradient(x,s)
    '''
    def __init__(self, surrogate, risk, risk_grad, n_trust_samps):
        self.surrogate = surrogate
        self.hf_eval = None
        self.hf_gradient = None
        self.surr_eval = None
        self.surr_gradient = None
        self.x0 = None
        self.risk = risk
        self.risk_grad = risk_grad
        self.n_trust_samps = n_trust_samps
        return
    
    def update(self, x0, result, same_samples = False):
        self.x0 = x0
        self.hf_eval = result[0]
        self.hf_gradient = result[1]
        # self.hf_eval = result[6]
        # self.hf_gradient = result[7]
        self.mean_samples = result[2][:self.n_trust_samps]
        self.surr_eval = result[4]
        self.surr_gradient = result[5]
        return
    
    def __call__(self,x):
        surr_samps = [self.surrogate(x,s) for s in self.mean_samples]
        obj = self.risk(surr_samps) + (self.hf_eval - self.surr_eval) \
                + np.dot(self.hf_gradient - self.surr_gradient, x - self.x0)
        return obj
    
    def gradient(self,x):
        surr_samps = [self.surrogate(x,s) for s in self.mean_samples]
        surr_grad_samps = [self.surrogate.gradient(x,s) for s in self.mean_samples]
        grad = self.risk_grad(surr_samps,surr_grad_samps) + (self.hf_gradient - self.surr_gradient)
        return grad

class BISTRO:
    def __init__(self, hf_model, lf_model, sampler, dim,
                 bounds=None,
                 init_trust_region_size=1,
                 n_hf_samps_per_iter=1,
                 n_lf_samps_per_iter=10,
                 n_lf_samps_trust=10,
                 min_trust_size=1e-12,
                 n_stop_samps=200,
                 init_learning_rate=1,
                 burn_in_value=1
                 ):

        self.hf_model = hf_model
        self.lf_model = lf_model
        self.sampler = sampler
        self.dim = dim
        self.bounds = bounds
        self.n_hf_samps_per_iter = n_hf_samps_per_iter
        self.n_lf_samps_per_iter = n_lf_samps_per_iter
        self.n_lf_samps_trust = n_lf_samps_trust
        assert self.n_lf_samps_trust <= self.n_lf_samps_per_iter
        self.min_trust_size = min_trust_size
        self.scalar_size = 1
        self.n_stop_samps = n_stop_samps
        self.trust_region = init_trust_region_size
        self.gamma = burn_in_value
        self.beta = init_learning_rate*(self.gamma + 1)
        self.stop_trust_region = False

        if bounds is not None:
            self.min_bounds = np.array([b[0] for b in bounds])
            self.max_bounds = np.array([b[1] for b in bounds])

        self.balance_gamma = 1

        self.surrogate = lf_model

        self.opt_data = {'n_lf_evals':[],
                     'n_lf_grad_evals':[]}
        self.results = []
        self.locations = []
        self.trust_regions = []
        self.n_hf_samps = []
        self.distances = []
        self.learning_rates = []
        return
    
    def risk(self,samples):
        return np.mean(samples,axis=0)
    
    def risk_grad(self,samples,grad_samples):
        return np.mean(grad_samples,axis=0)
    
    def mlmc_estimator(self, x):
        samples = self.sampler(self.n_hf_samps_per_iter)
        mean_samples = self.sampler(self.n_lf_samps_per_iter)
        hf_evals = [self.hf_model(x,s) for s in samples]
        lf_evals = [self.surrogate(x,s) for s in samples]
        lf_mean_evals = [self.surrogate(x,s) for s in mean_samples]
        hf_grad_evals = [self.hf_model.gradient(x,s) for s in samples]
        lf_grad_evals = [self.surrogate.gradient(x,s) for s in samples]
        lf_mean_grad_evals = [self.surrogate.gradient(x,s) for s in mean_samples]

        surr_estimate = self.risk(lf_mean_evals)
        surr_grad_estimate = self.risk_grad(lf_mean_evals,lf_mean_grad_evals)
        surr_estimate_trust = self.risk(lf_mean_evals[:self.n_lf_samps_trust])
        surr_grad_estimate_trust = self.risk_grad(lf_mean_evals[:self.n_lf_samps_trust],lf_mean_grad_evals[:self.n_lf_samps_trust])
        surr_grad_estimate_samp = self.risk_grad(lf_evals,lf_grad_evals)
        hf_est = self.risk(hf_evals)
        hf_grad_est = self.risk_grad(hf_evals,hf_grad_evals)
        mlmc_estimate = hf_est - (self.risk(lf_evals) - surr_estimate)
        mlmc_grad_estimate = hf_grad_est - (surr_grad_estimate_samp - surr_grad_estimate)

        self.opt_data['n_lf_evals'].append(self.n_lf_samps_per_iter+self.n_hf_samps_per_iter)
        self.opt_data['n_lf_grad_evals'].append(self.n_lf_samps_per_iter+self.n_hf_samps_per_iter)

        result = (mlmc_estimate, mlmc_grad_estimate, 
                  mean_samples, samples,
                  surr_estimate_trust, surr_grad_estimate_trust,
                  hf_est, hf_grad_est)
        return result

    def solve(self,surr,x0):
        cons = [{'type':'ineq',
                 'fun': lambda x: self.trust_region - np.linalg.norm(x-x0),
                 'jac': lambda x: np.zeros(self.dim) if np.linalg.norm(x-x0)==0 else -(x-x0)/np.linalg.norm(x-x0) }]
        
        options ={'ftol': 1e-12,'maxiter':10}
        res = minimize(surr,x0,jac=surr.gradient,constraints=cons,bounds=self.bounds,options=options,method='SLSQP')

        self.opt_data['n_lf_evals'][self.iter-1] += res.nfev*self.n_lf_samps_trust
        self.opt_data['n_lf_grad_evals'][self.iter-1] += res.njev*self.n_lf_samps_trust
        
        # if not res.success:
        #     print(res.message)

        if np.linalg.norm(res.x - x0) > self.trust_region:
            new_x = x0 + self.trust_region*(res.x - x0)/np.linalg.norm(res.x - x0)
        else:
            new_x = res.x
                  
        return new_x
    
    def decay_learning_rate(self):
        if self.stop_trust_region:
            self.learning_rate = self.beta/(self.gamma + self.lr_iter)
        else:
            self.learning_rate = self.beta/(self.gamma + 1)
        return

    def __call__(self,x0):

        x = np.copy(x0)
        #Create MLMC estimator for HF objective and gradient
        result = self.mlmc_estimator(x)
        x = np.copy(x0)

        print_message = False

        self.results.append(result)
        self.iter = 1
        self.lr_iter = 1
        self.n_hf_samps.append(self.n_hf_samps_per_iter)
        self.decay_learning_rate()
        while True:
            self.locations.append(x)
            self.trust_regions.append(self.trust_region)

            #Create corrected LF model
            if not self.stop_trust_region:
                corrected_surrogate = CorrectedSurrogate(self.surrogate,self.risk,self.risk_grad,self.n_lf_samps_trust)
                corrected_surrogate.update(x,result)
            
                #Find minimum of CLF in trust region
                new_x = self.solve(corrected_surrogate,x)
                # print("Trust-region step taken")
            else:
                new_x = x - self.learning_rate*result[1]
            
            if self.bounds is not None:
                new_x = np.clip(new_x, self.min_bounds, self.max_bounds)
            #Compute step size
            direction = (new_x - x)
            new_x = x + direction
            distance = np.linalg.norm(direction)
            self.distances.append(distance)
            #Evaluate HF at minimum
            new_result = self.mlmc_estimator(new_x)
            
            old_eval = result[0]
            new_eval = new_result[0]
            # print("Objective: ",new_eval)
            # print("Distance", distance)

            #Update trust-region
            if new_eval > old_eval and not self.stop_trust_region:
                if not print_message:
                    print("Stopping trust region. Iter: ", self.iter)
                    print_message = True
                self.stop_trust_region = True
                self.results.append(result)
            else:
                x = new_x
                self.results.append(new_result)
                result = new_result

            # print("ITER", self.iter,new_eval-old_eval)

            
            self.iter += 1
            self.decay_learning_rate()
            if self.stop_trust_region:
                self.lr_iter += 1
            self.learning_rates.append(self.learning_rate)
            self.n_hf_samps.append(self.n_hf_samps_per_iter)
            if self.learning_rate < self.min_trust_size or sum(self.n_hf_samps)>self.n_stop_samps:
                print("TRUST REGION TOO SMALL")
                self.locations.append(x)
                self.trust_regions.append(self.trust_region)
                return

        return
    
class BISTRO_oracle:
    def __init__(self, hf_model, lf_model, sampler, dim,
                 bounds=None,
                 init_trust_region_size=1,
                 n_hf_samps_per_iter=1,
                 n_lf_samps_per_iter=10,
                 n_lf_samps_trust=10,
                 max_trust_size=5, min_trust_size=1e-12,
                 n_stop_samps=200, oracle_stats=None,
                 switch_const=None,
                 beta=None,gamma=None
                 ):

        self.hf_model = hf_model
        self.lf_model = lf_model
        self.sampler = sampler
        self.dim = dim
        self.bounds = bounds
        self.n_hf_samps_per_iter = n_hf_samps_per_iter
        self.n_lf_samps_per_iter = n_lf_samps_per_iter
        self.n_lf_samps_trust = n_lf_samps_trust
        assert self.n_lf_samps_trust <= self.n_lf_samps_per_iter
        self.max_trust_size = max_trust_size
        self.min_trust_size = min_trust_size
        self.scalar_size = 1
        self.n_stop_samps = n_stop_samps
        self.oracle_stats = oracle_stats
        self.switch_const = switch_const
        self.beta = beta
        self.gamma = gamma
        self.init_trust_region = init_trust_region_size
        self.trust_region = init_trust_region_size

        if bounds is not None:
            self.min_bounds = np.array([b[0] for b in bounds])
            self.max_bounds = np.array([b[1] for b in bounds])

        self.balance_gamma = 1

        self.surrogate = Surrogate(lf_model)

        self.opt_data = {'n_lf_evals':[],
                     'n_lf_grad_evals':[]}
        self.results = []
        self.locations = []
        self.trust_regions = []
        self.n_hf_samps = []
        self.distances = []
        self.learning_rates = []
        return
    
    def risk(self,samples):
        return np.mean(samples,axis=0)
    
    def risk_grad(self,samples,grad_samples):
        return np.mean(grad_samples,axis=0)
    
    # def risk(self,samples):
    #     return np.mean(samples,axis=0) + self.balance_gamma*np.std(samples)
    
    # #Gradient of variance is 2*cov[f(x),grad_f(x)]
    # def risk_grad(self,samples,grad_samples):
    #     std = np.std(samples)
    #     if std == 0:
    #         return 0
    #     return np.mean(grad_samples,axis=0) + self.balance_gamma*np.cov(samples,np.array(grad_samples).T)[0,1:]/std
    
    def mlmc_estimator(self, x):
        samples = self.sampler(self.n_hf_samps_per_iter)
        mean_samples = self.sampler(self.n_lf_samps_per_iter)
        hf_evals = [self.hf_model(x,s) for s in samples]
        lf_evals = [self.surrogate(x,s) for s in samples]
        lf_mean_evals = [self.surrogate(x,s) for s in mean_samples]
        hf_grad_evals = [self.hf_model.gradient(x,s) for s in samples]
        lf_grad_evals = [self.surrogate.gradient(x,s) for s in samples]
        lf_mean_grad_evals = [self.surrogate.gradient(x,s) for s in mean_samples]

        surr_estimate = self.risk(lf_mean_evals)
        surr_grad_estimate = self.risk_grad(lf_mean_evals,lf_mean_grad_evals)
        surr_estimate_trust = self.risk(lf_mean_evals[:self.n_lf_samps_trust])
        surr_grad_estimate_trust = self.risk_grad(lf_mean_evals[:self.n_lf_samps_trust],lf_mean_grad_evals[:self.n_lf_samps_trust])
        surr_estimate_samp = self.risk(lf_evals)
        surr_grad_estimate_samp = self.risk_grad(lf_evals,lf_grad_evals)
        mlmc_estimate = self.risk(hf_evals) - (self.risk(lf_evals) - surr_estimate)
        mlmc_grad_estimate = self.risk_grad(hf_evals,hf_grad_evals) - (surr_grad_estimate_samp - surr_grad_estimate)

        self.opt_data['n_lf_evals'].append(self.n_lf_samps_per_iter+self.n_hf_samps_per_iter)
        self.opt_data['n_lf_grad_evals'].append(self.n_lf_samps_per_iter+self.n_hf_samps_per_iter)

        result = (mlmc_estimate, mlmc_grad_estimate, surr_estimate, surr_grad_estimate, 
                  mean_samples, samples, hf_grad_evals, surr_grad_estimate_samp,
                  surr_estimate_trust, surr_grad_estimate_trust, surr_estimate_samp)
        return result

    def solve(self,surr,x0):
        cons = [{'type':'ineq',
                 'fun': lambda x: self.trust_region - np.linalg.norm(x-x0),
                 'jac': lambda x: np.zeros(self.dim) if np.linalg.norm(x-x0)==0 else -(x-x0)/np.linalg.norm(x-x0) }]
        
        # options ={'ftol': 1e-12,'maxiter':10}
        options ={'ftol': 1e-12,'maxiter':100}
        # options = None
        res = minimize(surr,x0,jac=surr.gradient,constraints=cons,bounds=self.bounds,options=options,method='SLSQP')

        self.opt_data['n_lf_evals'][self.iter-1] += res.nfev*self.n_lf_samps_trust
        self.opt_data['n_lf_grad_evals'][self.iter-1] += res.njev*self.n_lf_samps_trust

        # self.opt_data['n_lf_evals'][self.iter-1] += res.nfev*self.n_hf_samps_per_iter
        # self.opt_data['n_lf_grad_evals'][self.iter-1] += res.njev*self.n_hf_samps_per_iter


        if not res.success:
            print(res.message)

        if np.linalg.norm(res.x - x0) > self.trust_region:
            new_x = x0 + self.trust_region*(res.x - x0)/np.linalg.norm(res.x - x0)
        else:
            new_x = res.x
                  
        return new_x
    
    def decay_learning_rate(self):
        if self.stop_trust_region:
            self.learning_rate = self.beta/(self.gamma + self.lr_iter)
        else:
            self.learning_rate = self.beta/(self.gamma + 1)
        return

    def decay_trust_size(self):
        self.trust_region = self.init_trust_region/(self.iter)
        return
    
    # def better_condition(self,obj_difference,direction,g1,g2,g3):
    def better_condition(self,gradient,direction):
        c = self.oracle_stats['c']
        cL = self.oracle_stats['cL']
        L = self.oracle_stats['L']
        LL = self.oracle_stats['LL']
        '''
        Is better than SGD?
        '''
        # condition = -0.5*(L - cL)*distance**2 - 0.5*(LL - c)*np.linalg.norm(self.learning_rate*gradient)**2
        # condition = -0.5*(L - cL)*distance**2 
        # condition = ((g1-g2) @ (direction+self.learning_rate*g3)) - 0.5*(L - cL)*np.linalg.norm(direction)**2 - 0.5*(LL - c)*np.linalg.norm(self.learning_rate*g3)**2 
        condition = (1<= (gradient @ -direction)/(np.linalg.norm(gradient)**2))
        print((gradient @ -direction),(np.linalg.norm(gradient)**2))
        # print(np.linalg.norm(direction),np.linalg.norm(gradient))
        # print("Condition", condition)
        # print("Difference", obj_difference)
        # print(obj_difference, condition)
        # if obj_difference <= condition:
        if condition:
            return True
        else:
            return False

    def __call__(self,x0):

        x = np.copy(x0)
        #Create MLMC estimator for HF objective and gradient
        result = self.mlmc_estimator(x)

        self.results.append(result)
        self.iter = 1
        self.lr_iter = 1
        self.n_hf_samps.append(self.n_hf_samps_per_iter)
        self.stop_trust_region = False
        self.decay_learning_rate()
        while True:
            self.locations.append(x)
            self.trust_regions.append(self.trust_region)

            # self.trust_region = (1/(self.oracle_stats['L']*self.oracle_stats['Mg']))*np.linalg.norm(result[1])
            # print(self.trust_region)

            # print(result[0])
            # if self.switch_const >= result[0]:
            #     self.stop_trust_region = True

            # '''
            # REMOVE THIS
            # '''
            # self.stop_trust_region = False
            # '''
            # REMOVE THIS
            # '''

            if not self.stop_trust_region:                
                # print("Not switched at", self.iter)
                pass

            #Create corrected LF model
            if not self.stop_trust_region:
                # self.stop_trust_region = True
                # self.trust_region = self.learning_rate*self.init_trust_region


                cL = self.oracle_stats['cL']
                LL = self.oracle_stats['LL']
                L = self.oracle_stats['L']
                Mg = self.oracle_stats['Mg']
                Mv = self.oracle_stats['Mv']


                corrected_surrogate = CorrectedSurrogate(self.surrogate,self.risk,self.risk_grad, self.n_lf_samps_trust)
                # corrected_surrogate.update(x,result,True)
                # corrected_surrogate.mean_samples = self.sampler(self.n_hf_samps_per_iter)
                corrected_surrogate.update(x,result,False)
            
                #Find minimum of CLF in trust region
                new_x = self.solve(corrected_surrogate,x)
                direction = (new_x - x)
                new_x = x + ((cL**2)/(LL*L * Mg))*direction
                # new_x = x + ((cL**2)/(LL*L * Mg))*(-x)
                # new_x = x - ((cL**2)/(LL*L * Mg))*result[1]
                # new_x = x + (1/(LL*L*(Mv+(1/(cL**2)))))*direction
                # new_x = x + 1/(LL*((L/(cL**2))*(1+Mv+(1/(cL**2))) - L/(LL**2)))*direction
                # new_x = x + direction
                # max_x = self.solve_max(corrected_surrogate,x)
                print("Not switched at", self.iter)
                # samples = self.sampler(1000)
                # print("True Difference", np.mean([self.hf_model(new_x,s) for s in samples]) - np.mean([self.hf_model(x - self.learning_rate*result[1],s) for s in samples]))

                # is_better = self.better_condition(corrected_surrogate(new_x)-corrected_surrogate(x-self.learning_rate*result[1]), np.linalg.norm(new_x-x), result[1])
                # is_better = self.better_condition(corrected_surrogate(new_x)-corrected_surrogate(x), new_x-x, result[3], result[7], result[1])
                # is_better = self.better_condition(corrected_surrogate(new_x)-corrected_surrogate(x - self.learning_rate*result[1]), new_x-x, result[3], result[7], result[1])
                # is_better = self.better_condition(result[1],new_x-x)
                # if not is_better:
                #     print("Not better condition met, using SGD step")
                #     new_x = x - self.learning_rate*result[1]
                # else:
                #     sampsss = result[5]
                #     hf_evals = [self.hf_model(x - self.learning_rate*result[1],s) for s in sampsss]
                #     hf_evals_new = [self.hf_model(new_x,s) for s in sampsss]
                #     print(hf_evals,hf_evals_new)
                #     print("Better condition met, using TR step")
                #     pass
            else:
                new_x = x - self.learning_rate*result[1]
            
            if self.bounds is not None:
                new_x = np.clip(new_x, self.min_bounds, self.max_bounds)
            #Compute step size
            direction = (new_x - x)
            new_x = x + direction
            distance = np.linalg.norm(direction)
            self.distances.append(distance)
            #Evaluate HF at minimum
            new_result = self.mlmc_estimator(new_x)
            
            old_eval = result[0]
            new_eval = new_result[0]
            # print("Objective: ",new_eval)
            # print("Distance", distance)

            #Update trust-region
            if new_eval < old_eval:
                pass
            else:
                self.stop_trust_region = True
                pass

            # print("ITER", self.iter)

            x = new_x
            self.results.append(new_result)
            result = new_result
            self.iter += 1
            if self.stop_trust_region:
                self.lr_iter += 1
            self.decay_learning_rate()
            self.learning_rates.append(self.learning_rate)
            self.n_hf_samps.append(self.n_hf_samps_per_iter)
            if self.learning_rate < self.min_trust_size or sum(self.n_hf_samps)>self.n_stop_samps:
                print("TRUST REGION TOO SMALL")
                self.locations.append(x)
                self.trust_regions.append(self.trust_region)
                return

        return