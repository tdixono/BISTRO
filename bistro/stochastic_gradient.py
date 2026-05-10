import numpy as np


class SGD:
    def __init__(self, hf_model, sampler, dim,
                 bounds=None, gamma = None,
                 n_hf_samps_per_iter=1,
                 beta=None,min_trust_size=1e-5,
                 n_stop_samps=200
                 ):

        self.hf_model = hf_model
        self.sampler = sampler
        self.dim = dim
        self.bounds = bounds
        self.n_hf_samps_per_iter = n_hf_samps_per_iter
        self.min_trust_size = min_trust_size
        self.trust_region_param = 1
        self.learning_rate = 1
        self.n_stop_samps = n_stop_samps
        self.gamma = gamma
        self.beta = beta

        self.balance_gamma = 1
        if bounds is not None:
            self.min_bounds = np.array([b[0] for b in bounds])
            self.max_bounds = np.array([b[1] for b in bounds])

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
        hf_evals = [self.hf_model(x,s) for s in samples]
        hf_grad_evals = [self.hf_model.gradient(x,s) for s in samples]

        mlmc_estimate = self.risk(hf_evals)
        mlmc_grad_estimate = self.risk_grad(hf_evals,hf_grad_evals)
        result = (mlmc_estimate, mlmc_grad_estimate)
        return result
    
    def solve(self,x,result):
        #Find minimum of CLF in trust region
        new_x = x - self.learning_rate*result[1]
        if self.bounds is not None:
            new_x = np.clip(new_x, self.min_bounds, self.max_bounds)
        return new_x

    
    def decay_learning_rate(self):
        # self.learning_rate = np.power(self.iter,-0.5)
        # self.learning_rate = 1/self.iter
        # self.learning_rate = 1e2/(self.iter**2)
        # self.learning_rate = 1.0
        self.learning_rate = self.beta/(self.gamma + self.iter)
        return

    def __call__(self,x0):

        x = np.copy(x0)
        #Create MLMC estimator for HF objective and gradient
        result = self.mlmc_estimator(x)

        # This is to ensure that the first step has a size of init_trust_region
        # self.init_trust_region = self.init_trust_region/np.linalg.norm(result[1])
        # self.trust_region = self.init_trust_region

        self.results.append(result)
        self.iter = 1
        self.decay_learning_rate()
        self.n_hf_samps.append(self.n_hf_samps_per_iter)
        while True:
            self.locations.append(x)
            self.trust_regions.append(self.learning_rate)
            #Find minimum of CLF in trust region
            new_x = self.solve(x,result)
            
            #Compute step size
            direction = (new_x - x)
                
            distance = np.linalg.norm(direction)
            
            new_x = x + direction
            self.distances.append(distance)

            #Evaluate HF at minimum
            new_result = self.mlmc_estimator(new_x)
            
            old_eval = result[0]
            new_eval = new_result[0]
            # print("Objective: ",new_eval)
            # print("Distance", distance)
            #Gamma ratio
            # gamma = (old_eval - new_eval)/(old_eval - corrected_surrogate.call_new_samples(new_x, new_result[4]))
            



            # print("ITER", self.iter)

            # self.n_hf_samps_per_iter += 1

            x = new_x
            self.results.append(new_result)
            result = new_result
            self.iter += 1
            self.decay_learning_rate()
            # self.n_hf_samps_per_iter += 1
            self.learning_rates.append(self.learning_rate)
            self.n_hf_samps.append(self.n_hf_samps_per_iter)
            # if self.trust_region < self.min_trust_size or sum(self.n_hf_samps)>10000:
            if self.learning_rate < self.min_trust_size or sum(self.n_hf_samps)>self.n_stop_samps:
            # if self.trust_region < self.min_trust_size:
                print("TRUST REGION TOO SMALL")
                self.locations.append(x)
                self.trust_regions.append(self.learning_rate)
                return

        return
    
class SGD_SWITCH:
    def __init__(self, hf_model, sampler, dim,
                 bounds=None, gamma = None,
                 switch_const=None,
                 oracle_function=None,
                 n_hf_samps_per_iter=1,
                 beta=None,min_trust_size=1e-5,
                 n_stop_samps=200
                 ):

        self.hf_model = hf_model
        self.sampler = sampler
        self.dim = dim
        self.bounds = bounds
        self.n_hf_samps_per_iter = n_hf_samps_per_iter
        self.min_trust_size = min_trust_size
        self.trust_region_param = 1
        self.learning_rate = 1
        self.n_stop_samps = n_stop_samps
        self.gamma = gamma
        self.beta = beta
        self.switch_const = switch_const
        self.oracle_function = oracle_function
        self.is_decay = False

        self.balance_gamma = 1
        if bounds is not None:
            self.min_bounds = np.array([b[0] for b in bounds])
            self.max_bounds = np.array([b[1] for b in bounds])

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
        hf_evals = [self.hf_model(x,s) for s in samples]
        hf_grad_evals = [self.hf_model.gradient(x,s) for s in samples]

        mlmc_estimate = self.risk(hf_evals)
        mlmc_grad_estimate = self.risk_grad(hf_evals,hf_grad_evals)
        result = (mlmc_estimate, mlmc_grad_estimate)
        return result
    
    def solve(self,x,result):
        #Find minimum of CLF in trust region
        new_x = x - self.learning_rate*result[1]
        if self.bounds is not None:
            new_x = np.clip(new_x, self.min_bounds, self.max_bounds)
        return new_x

    
    def decay_learning_rate(self):
        if self.is_decay:
            self.learning_rate = self.beta/(self.gamma + self.iter)
        else:
            self.learning_rate = self.beta/(self.gamma + 1)
        return

    def __call__(self,x0):

        x = np.copy(x0)
        #Create MLMC estimator for HF objective and gradient
        result = self.mlmc_estimator(x)

        # This is to ensure that the first step has a size of init_trust_region
        # self.init_trust_region = self.init_trust_region/np.linalg.norm(result[1])
        # self.trust_region = self.init_trust_region

        self.results.append(result)
        self.decay_learning_rate()
        self.n_hf_samps.append(self.n_hf_samps_per_iter)
        self.iter = 1
        counter = 0

        while True:
            counter += 1
            # if self.switch_const >= self.oracle_function(x):
            if self.switch_const >= result[0]:
                self.is_decay = True
            else:
                print("Not switched at", counter)

            self.locations.append(x)
            self.trust_regions.append(self.learning_rate)
            #Find minimum of CLF in trust region
            new_x = self.solve(x,result)
            
            #Compute step size
            direction = (new_x - x)
                
            distance = np.linalg.norm(direction)
            
            new_x = x + direction
            self.distances.append(distance)

            #Evaluate HF at minimum
            new_result = self.mlmc_estimator(new_x)
            
            old_eval = result[0]
            new_eval = new_result[0]
            # print("Objective: ",new_eval)
            # print("Distance", distance)
            #Gamma ratio
            # gamma = (old_eval - new_eval)/(old_eval - corrected_surrogate.call_new_samples(new_x, new_result[4]))
            



            # print("ITER", self.iter)

            # self.n_hf_samps_per_iter += 1

            x = new_x
            self.results.append(new_result)
            result = new_result
            if self.is_decay:
                self.iter += 1

            self.decay_learning_rate()
            # self.n_hf_samps_per_iter += 1
            self.learning_rates.append(self.learning_rate)
            self.n_hf_samps.append(self.n_hf_samps_per_iter)
            # if self.trust_region < self.min_trust_size or sum(self.n_hf_samps)>10000:
            if self.learning_rate < self.min_trust_size or sum(self.n_hf_samps)>self.n_stop_samps:
            # if self.trust_region < self.min_trust_size:
                print("TRUST REGION TOO SMALL")
                self.locations.append(x)
                self.trust_regions.append(self.learning_rate)
                return

        return
    
class MLMC_SWITCH:
    def __init__(self, hf_model, lf_model, sampler, dim,
                 n_hf_samps_per_iter=1,
                 n_lf_samps_per_iter=10,
                 bounds=None, gamma = None,
                 switch_const=None,
                 oracle_function=None,
                 beta=None,min_trust_size=1e-5,
                 n_stop_samps=200
                 ):

        self.hf_model = hf_model
        self.sampler = sampler
        self.dim = dim
        self.bounds = bounds
        self.n_hf_samps_per_iter = n_hf_samps_per_iter
        self.n_lf_samps_per_iter = n_lf_samps_per_iter
        self.min_trust_size = min_trust_size
        self.trust_region_param = 1
        self.learning_rate = 1
        self.n_stop_samps = n_stop_samps
        self.gamma = gamma
        self.beta = beta
        self.switch_const = switch_const
        self.oracle_function = oracle_function
        self.is_decay = False
        self.surrogate = lf_model


        self.balance_gamma = 1
        if bounds is not None:
            self.min_bounds = np.array([b[0] for b in bounds])
            self.max_bounds = np.array([b[1] for b in bounds])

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
        mlmc_estimate = self.risk(hf_evals) - (self.risk(lf_evals) - surr_estimate)
        mlmc_grad_estimate = self.risk_grad(hf_evals,hf_grad_evals) - (self.risk_grad(lf_evals,lf_grad_evals) - surr_grad_estimate)
        result = (mlmc_estimate, mlmc_grad_estimate, surr_estimate, surr_grad_estimate, mean_samples)
        return result
    
    def solve(self,x,result):
        #Find minimum of CLF in trust region
        # self.learning_rate = 0.25
        new_x = x - self.learning_rate*result[1]
        if self.bounds is not None:
            new_x = np.clip(new_x, self.min_bounds, self.max_bounds)
        return new_x

    
    def decay_learning_rate(self):
        if self.is_decay:
            self.learning_rate = self.beta/(self.gamma + self.iter)
        else:
            self.learning_rate = self.beta/(self.gamma + 1)
        return

    def __call__(self,x0):

        x = np.copy(x0)
        #Create MLMC estimator for HF objective and gradient
        result = self.mlmc_estimator(x)

        # This is to ensure that the first step has a size of init_trust_region
        # self.init_trust_region = self.init_trust_region/np.linalg.norm(result[1])
        # self.trust_region = self.init_trust_region

        self.results.append(result)
        self.decay_learning_rate()
        self.n_hf_samps.append(self.n_hf_samps_per_iter)
        self.iter = 1
        counter = 0

        while True:
            counter += 1
            # if self.switch_const >= self.oracle_function(x):
            if self.switch_const >= result[0]:
                self.is_decay = True
            else:
                print("Not switched at", counter)

            self.locations.append(x)
            self.trust_regions.append(self.learning_rate)
            #Find minimum of CLF in trust region
            new_x = self.solve(x,result)
            
            #Compute step size
            direction = (new_x - x)
                
            distance = np.linalg.norm(direction)
            
            new_x = x + direction
            self.distances.append(distance)

            #Evaluate HF at minimum
            new_result = self.mlmc_estimator(new_x)
            
            old_eval = result[0]
            new_eval = new_result[0]
            # print("Objective: ",new_eval)
            # print("Distance", distance)
            #Gamma ratio
            # gamma = (old_eval - new_eval)/(old_eval - corrected_surrogate.call_new_samples(new_x, new_result[4]))
            



            # print("ITER", self.iter)

            # self.n_hf_samps_per_iter += 1

            x = new_x
            self.results.append(new_result)
            result = new_result
            if self.is_decay:
                self.iter += 1

            self.decay_learning_rate()
            # self.n_hf_samps_per_iter += 1
            self.learning_rates.append(self.learning_rate)
            self.n_hf_samps.append(self.n_hf_samps_per_iter)
            # if self.trust_region < self.min_trust_size or sum(self.n_hf_samps)>10000:
            if self.learning_rate < self.min_trust_size or sum(self.n_hf_samps)>self.n_stop_samps:
            # if self.trust_region < self.min_trust_size:
                print("TRUST REGION TOO SMALL")
                self.locations.append(x)
                self.trust_regions.append(self.learning_rate)
                return

        return

class ADAM:
    def __init__(self, hf_model, sampler, dim,
                 bounds=None, 
                 n_hf_samps_per_iter=1,
                 init_learning_rate=1,
                 burn_in_value=1,
                 min_trust_size=1e-5,
                 n_stop_samps=200
                 ):

        self.hf_model = hf_model
        self.sampler = sampler
        self.dim = dim
        self.bounds = bounds
        self.n_hf_samps_per_iter = n_hf_samps_per_iter
        self.min_trust_size = min_trust_size
        self.trust_region_param = 1
        self.learning_rate = 1
        self.n_stop_samps = n_stop_samps
        self.gamma = burn_in_value
        self.beta = init_learning_rate*(self.gamma + 1)
        self.is_decay = False

        self.m = 0
        self.v = 0
        self.abeta1=0.9
        self.abeta2=0.999
        self.eps=1e-8

        self.balance_gamma = 1
        if bounds is not None:
            self.min_bounds = np.array([b[0] for b in bounds])
            self.max_bounds = np.array([b[1] for b in bounds])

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
        hf_evals = [self.hf_model(x,s) for s in samples]
        hf_grad_evals = [self.hf_model.gradient(x,s) for s in samples]

        mlmc_estimate = self.risk(hf_evals)
        mlmc_grad_estimate = self.risk_grad(hf_evals,hf_grad_evals)
        result = (mlmc_estimate, mlmc_grad_estimate)
        return result
    
    def solve(self,x,result):
        #Find minimum of CLF in trust region
        # new_x = x - self.learning_rate*result[1]




        self.m = self.abeta1 * self.m + (1 - self.abeta1) * result[1]
        self.v = self.abeta2 * self.v + (1 - self.abeta2) * (result[1] ** 2)

        m_hat = self.m / (1 - self.abeta1 ** self.iter)
        v_hat = self.v / (1 - self.abeta2 ** self.iter)

        new_x = x - self.learning_rate * m_hat / (np.sqrt(v_hat) + self.eps)


        if self.bounds is not None:
            new_x = np.clip(new_x, self.min_bounds, self.max_bounds)
        return new_x

    
    def decay_learning_rate(self):
        self.learning_rate = self.beta/(self.gamma + self.iter)
        return

    def __call__(self,x0):

        x = np.copy(x0)
        #Create MLMC estimator for HF objective and gradient
        result = self.mlmc_estimator(x)

        # This is to ensure that the first step has a size of init_trust_region
        # self.init_trust_region = self.init_trust_region/np.linalg.norm(result[1])
        # self.trust_region = self.init_trust_region

        self.iter = 1
        self.results.append(result)
        self.decay_learning_rate()
        self.n_hf_samps.append(self.n_hf_samps_per_iter)
        counter = 0

        while True:
            counter += 1

                

            self.locations.append(x)
            self.trust_regions.append(self.learning_rate)
            #Find minimum of CLF in trust region
            new_x = self.solve(x,result)
            
            #Compute step size
            direction = (new_x - x)
                
            distance = np.linalg.norm(direction)
            
            new_x = x + direction
            self.distances.append(distance)

            #Evaluate HF at minimum
            new_result = self.mlmc_estimator(new_x)
            
            old_eval = result[0]
            new_eval = new_result[0]
            # print("Objective: ",new_eval)
            # print("Distance", distance)
            #Gamma ratio
            # gamma = (old_eval - new_eval)/(old_eval - corrected_surrogate.call_new_samples(new_x, new_result[4]))
            



            # print("ITER", self.iter, new_eval-old_eval)

            # self.n_hf_samps_per_iter += 1

            x = new_x
            self.results.append(new_result)
            result = new_result
            self.decay_learning_rate()
            self.iter += 1

            # self.n_hf_samps_per_iter += 1
            self.learning_rates.append(self.learning_rate)
            self.n_hf_samps.append(self.n_hf_samps_per_iter)
            # if self.trust_region < self.min_trust_size or sum(self.n_hf_samps)>10000:
            if self.learning_rate < self.min_trust_size or sum(self.n_hf_samps)>self.n_stop_samps:
            # if self.trust_region < self.min_trust_size:
                print("TRUST REGION TOO SMALL")
                self.locations.append(x)
                self.trust_regions.append(self.learning_rate)
                return

        return

class MLMCSGD:
    def __init__(self, hf_model, lf_model, sampler, dim,
                 bounds=None,
                 n_hf_samps_per_iter=1,
                 n_lf_samps_per_iter=10,
                 n_stop_samps=200,
                 init_trust_region_size=1,
                 min_trust_size=1e-5
                 ):

        self.hf_model = hf_model
        self.lf_model = lf_model
        self.sampler = sampler
        self.dim = dim
        self.bounds = bounds
        self.n_hf_samps_per_iter = n_hf_samps_per_iter
        self.n_lf_samps_per_iter = n_lf_samps_per_iter
        self.init_trust_region = init_trust_region_size
        self.trust_region = init_trust_region_size
        self.trust_region_param = 1
        self.min_trust_size = min_trust_size
        self.n_stop_samps = n_stop_samps
        self.learning_rate = 1

        if bounds is not None:
            self.min_bounds = np.array([b[0] for b in bounds])
            self.max_bounds = np.array([b[1] for b in bounds])

        self.balance_gamma = 1

        self.surrogate = lf_model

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
        mlmc_estimate = self.risk(hf_evals) - (self.risk(lf_evals) - surr_estimate)
        mlmc_grad_estimate = self.risk_grad(hf_evals,hf_grad_evals) - (self.risk_grad(lf_evals,lf_grad_evals) - surr_grad_estimate)
        result = (mlmc_estimate, mlmc_grad_estimate, surr_estimate, surr_grad_estimate, mean_samples)
        return result

    def solve(self,x,result):
        new_x = x - self.trust_region*result[1]
        if self.bounds is not None:
            new_x = np.clip(new_x, self.min_bounds, self.max_bounds)
        return new_x
    
    def decay_learning_rate(self):
        self.learning_rate = np.power(self.iter,-0.5)
        # self.learning_rate = 1/self.iter
        # self.learning_rate = 1e2/(self.iter**2)
        # self.learning_rate = 1.0
        return

    def __call__(self,x0):

        x = np.copy(x0)
        #Create MLMC estimator for HF objective and gradient
        result = self.mlmc_estimator(x)

        # This is to ensure that the first step has a size of init_trust_region
        # self.init_trust_region = self.init_trust_region/np.linalg.norm(result[1])
        # self.trust_region = self.init_trust_region

        self.results.append(result)
        self.iter = 1
        self.n_hf_samps.append(self.n_hf_samps_per_iter)
        while True:
            self.locations.append(x)
            self.trust_regions.append(self.trust_region)
            
            #Find minimum of CLF in trust region
            new_x = self.solve(x,result)
            
            #Compute step size
            direction = (new_x - x)
            new_x = x + direction
            distance = np.linalg.norm(direction)
            self.distances.append(distance)

            #Evaluate HF at minimum
            new_result = self.mlmc_estimator(new_x)
            
            new_eval = new_result[0]
            # print("Objective: ",new_eval)
            # print("Distance", distance)


            # print("ITER", self.iter)

            # self.n_hf_samps_per_iter += 1

            x = new_x
            self.results.append(new_result)
            result = new_result
            self.iter += 1
            self.decay_learning_rate()
            self.trust_region = self.learning_rate*self.init_trust_region
            self.learning_rates.append(self.learning_rate)
            self.n_hf_samps.append(self.n_hf_samps_per_iter)
            if self.trust_region < self.min_trust_size or sum(self.n_hf_samps)>self.n_stop_samps:
                print("TRUST REGION TOO SMALL")
                self.locations.append(x)
                self.trust_regions.append(self.trust_region)
                return

        return
    
class SGD_practical:
    def __init__(self, hf_model, sampler, dim,
                 bounds=None, 
                 n_hf_samps_per_iter=1,
                 init_learning_rate=1,
                 burn_in_value=1,
                 min_trust_size=1e-5,
                 n_stop_samps=200
                 ):

        self.hf_model = hf_model
        self.sampler = sampler
        self.dim = dim
        self.bounds = bounds
        self.n_hf_samps_per_iter = n_hf_samps_per_iter
        self.min_trust_size = min_trust_size
        self.trust_region_param = 1
        self.learning_rate = 1
        self.n_stop_samps = n_stop_samps
        self.gamma = burn_in_value
        self.beta = init_learning_rate*(self.gamma + 1)
        self.is_decay = False

        self.balance_gamma = 1
        if bounds is not None:
            self.min_bounds = np.array([b[0] for b in bounds])
            self.max_bounds = np.array([b[1] for b in bounds])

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
        hf_evals = [self.hf_model(x,s) for s in samples]
        hf_grad_evals = [self.hf_model.gradient(x,s) for s in samples]

        mlmc_estimate = self.risk(hf_evals)
        mlmc_grad_estimate = self.risk_grad(hf_evals,hf_grad_evals)
        result = (mlmc_estimate, mlmc_grad_estimate)
        return result
    
    def solve(self,x,result):
        #Find minimum of CLF in trust region
        new_x = x - self.learning_rate*result[1]
        if self.bounds is not None:
            new_x = np.clip(new_x, self.min_bounds, self.max_bounds)
        return new_x

    
    def decay_learning_rate(self):
        self.learning_rate = self.beta/(self.gamma + self.iter)
        return

    def __call__(self,x0):

        x = np.copy(x0)
        #Create MLMC estimator for HF objective and gradient
        result = self.mlmc_estimator(x)

        # This is to ensure that the first step has a size of init_trust_region
        # self.init_trust_region = self.init_trust_region/np.linalg.norm(result[1])
        # self.trust_region = self.init_trust_region

        self.iter = 1
        self.results.append(result)
        self.decay_learning_rate()
        self.n_hf_samps.append(self.n_hf_samps_per_iter)
        counter = 0

        while True:
            counter += 1

                

            self.locations.append(x)
            self.trust_regions.append(self.learning_rate)
            #Find minimum of CLF in trust region
            new_x = self.solve(x,result)
            
            #Compute step size
            direction = (new_x - x)
                
            distance = np.linalg.norm(direction)
            
            new_x = x + direction
            self.distances.append(distance)

            #Evaluate HF at minimum
            new_result = self.mlmc_estimator(new_x)
            
            old_eval = result[0]
            new_eval = new_result[0]
            # print("Objective: ",new_eval)
            # print("Distance", distance)
            #Gamma ratio
            # gamma = (old_eval - new_eval)/(old_eval - corrected_surrogate.call_new_samples(new_x, new_result[4]))
            



            # print("ITER", self.iter, new_eval-old_eval)

            # self.n_hf_samps_per_iter += 1

            x = new_x
            self.results.append(new_result)
            result = new_result
            self.decay_learning_rate()
            self.iter += 1

            # self.n_hf_samps_per_iter += 1
            self.learning_rates.append(self.learning_rate)
            self.n_hf_samps.append(self.n_hf_samps_per_iter)
            # if self.trust_region < self.min_trust_size or sum(self.n_hf_samps)>10000:
            if self.learning_rate < self.min_trust_size or sum(self.n_hf_samps)>self.n_stop_samps:
            # if self.trust_region < self.min_trust_size:
                print("TRUST REGION TOO SMALL")
                self.locations.append(x)
                self.trust_regions.append(self.learning_rate)
                return

        return

class MLMC_practical:
    def __init__(self, hf_model, lf_model, sampler, dim,
                 n_hf_samps_per_iter=1,
                 n_lf_samps_per_iter=10,
                 bounds=None, 
                 init_learning_rate=1,
                 burn_in_value=1,
                 min_trust_size=1e-5,
                 n_stop_samps=200,
                 alpha = -1.0
                 ):

        self.hf_model = hf_model
        self.sampler = sampler
        self.dim = dim
        self.bounds = bounds
        self.n_hf_samps_per_iter = n_hf_samps_per_iter
        self.n_lf_samps_per_iter = n_lf_samps_per_iter
        self.min_trust_size = min_trust_size
        self.trust_region_param = 1
        self.learning_rate = 1
        self.n_stop_samps = n_stop_samps
        self.gamma = burn_in_value
        self.beta = init_learning_rate*(self.gamma + 1)
        self.surrogate = lf_model
        self.alpha = alpha


        self.balance_gamma = 1
        if bounds is not None:
            self.min_bounds = np.array([b[0] for b in bounds])
            self.max_bounds = np.array([b[1] for b in bounds])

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
        mlmc_estimate = self.risk(hf_evals) + self.alpha * (self.risk(lf_evals) - surr_estimate)
        mlmc_grad_estimate = self.risk_grad(hf_evals,hf_grad_evals) + self.alpha * (self.risk_grad(lf_evals,lf_grad_evals) - surr_grad_estimate)
        result = (mlmc_estimate, mlmc_grad_estimate, surr_estimate, surr_grad_estimate, mean_samples)
        return result
    
    def solve(self,x,result):
        #Find minimum of CLF in trust region
        new_x = x - self.learning_rate*result[1]
        if self.bounds is not None:
            new_x = np.clip(new_x, self.min_bounds, self.max_bounds)
        return new_x

    
    def decay_learning_rate(self):
        self.learning_rate = self.beta/(self.gamma + self.iter)
        return

    def __call__(self,x0):

        x = np.copy(x0)
        #Create MLMC estimator for HF objective and gradient
        result = self.mlmc_estimator(x)

        # This is to ensure that the first step has a size of init_trust_region
        # self.init_trust_region = self.init_trust_region/np.linalg.norm(result[1])
        # self.trust_region = self.init_trust_region

        self.results.append(result)
        self.iter = 1
        self.decay_learning_rate()
        self.n_hf_samps.append(self.n_hf_samps_per_iter)
        counter = 0

        while True:
            counter += 1

            self.locations.append(x)
            self.trust_regions.append(self.learning_rate)
            #Find minimum of CLF in trust region
            new_x = self.solve(x,result)
            
            #Compute step size
            direction = (new_x - x)
                
            distance = np.linalg.norm(direction)
            
            new_x = x + direction
            self.distances.append(distance)

            #Evaluate HF at minimum
            new_result = self.mlmc_estimator(new_x)
            
            old_eval = result[0]
            new_eval = new_result[0]
            # print("Objective: ",new_eval)
            # print("Distance", distance)
            #Gamma ratio
            # gamma = (old_eval - new_eval)/(old_eval - corrected_surrogate.call_new_samples(new_x, new_result[4]))
            



            # print("ITER", self.iter,new_eval-old_eval)

            # self.n_hf_samps_per_iter += 1

            x = new_x
            self.results.append(new_result)
            result = new_result
            self.decay_learning_rate()
            self.iter += 1

            # self.n_hf_samps_per_iter += 1
            self.learning_rates.append(self.learning_rate)
            self.n_hf_samps.append(self.n_hf_samps_per_iter)
            # if self.trust_region < self.min_trust_size or sum(self.n_hf_samps)>10000:
            if self.learning_rate < self.min_trust_size or sum(self.n_hf_samps)>self.n_stop_samps:
            # if self.trust_region < self.min_trust_size:
                print("TRUST REGION TOO SMALL")
                self.locations.append(x)
                self.trust_regions.append(self.learning_rate)
                return

        return
    
class BF_SVRG:
    def __init__(self, hf_model, lf_model, sampler, dim,
                 n_hf_samps_per_iter=1,
                 n_lf_samps_per_iter=10,
                 bounds=None, 
                 init_learning_rate=1,
                 burn_in_value=1,
                 min_trust_size=1e-5,
                 n_stop_samps=200,
                 num_iters=10,
                 alpha = 1.0
                 ):

        self.hf_model = hf_model
        self.sampler = sampler
        self.dim = dim
        self.bounds = bounds
        self.n_hf_samps_per_iter = n_hf_samps_per_iter
        self.n_lf_samps_per_iter = n_lf_samps_per_iter
        self.min_trust_size = min_trust_size
        self.trust_region_param = 1
        self.learning_rate = 1
        self.n_stop_samps = n_stop_samps
        self.gamma = burn_in_value
        self.beta = init_learning_rate*(self.gamma + 1)
        self.lf_model = lf_model        
        self.num_iters = num_iters
        self.alpha = alpha

        self.balance_gamma = 1
        if bounds is not None:
            self.min_bounds = np.array([b[0] for b in bounds])
            self.max_bounds = np.array([b[1] for b in bounds])

        self.results = []
        self.locations = []
        self.trust_regions = []
        self.n_hf_samps = []
        self.distances = []
        self.learning_rates = []
        return
    
    def decay_learning_rate(self):
        self.learning_rate = self.beta/(self.gamma + self.iter)
        return

    def __call__(self,x0):

        x = np.copy(x0)

        self.iter = 1
        self.decay_learning_rate()
        self.n_hf_samps.append(self.n_hf_samps_per_iter)
        counter = 0

        while True:
            counter += 1
            x_pre = x            
            samples = self.sampler(self.n_lf_samps_per_iter)
            low_est = np.mean([self.lf_model.gradient(x_pre,s) for s in samples],axis=0)
            low_est_obj = np.mean([self.lf_model(x_pre,s) for s in samples],axis=0)

            for ii in range(self.num_iters):
                self.locations.append(x)
                self.trust_regions.append(self.learning_rate)

                samples = self.sampler(self.n_hf_samps_per_iter)
                hf_samps = np.array([self.hf_model.gradient(x,s) for s in samples])
                lf_samps = np.array([self.lf_model.gradient(x_pre,s) for s in samples])
                hf_samps_obj = np.array([self.hf_model(x,s) for s in samples])
                lf_samps_obj = np.array([self.lf_model(x_pre,s) for s in samples])
                high_est = np.mean(hf_samps,axis=0)
                high_est_obj = np.mean(hf_samps_obj,axis=0)
                
                alpha = (np.sum((hf_samps-high_est)*(lf_samps-low_est),axis=0)) /\
                        (np.sum((lf_samps-low_est)*(lf_samps-low_est),axis=0))
                alpha_obj = (np.sum((hf_samps_obj-high_est_obj)*(lf_samps_obj-low_est_obj))) /\
                        (np.sum((lf_samps_obj-low_est_obj)*(lf_samps_obj-low_est_obj)))
                # alpha = self.alpha
                
                self.results.append([high_est_obj - alpha_obj*np.mean((lf_samps_obj-low_est_obj))])
                #Find minimum of CLF in trust region
                grad_est = high_est - alpha*np.mean((lf_samps-low_est),axis=0)
                new_x = x - self.learning_rate*grad_est
                
                #Compute step size
                direction = (new_x - x)
                    
                distance = np.linalg.norm(direction)
                
                new_x = x + direction
                self.distances.append(distance)

                #Evaluate HF at minimum
                

                x = new_x
                self.decay_learning_rate()
                self.iter += 1

                # self.n_hf_samps_per_iter += 1
                self.learning_rates.append(self.learning_rate)
                self.n_hf_samps.append(self.n_hf_samps_per_iter)
                # if self.trust_region < self.min_trust_size or sum(self.n_hf_samps)>10000:
                if self.learning_rate < self.min_trust_size or sum(self.n_hf_samps)>self.n_stop_samps:
                # if self.trust_region < self.min_trust_size:
                    print("TRUST REGION TOO SMALL")
                    hf_samps_obj = np.array([self.hf_model(x,s) for s in samples])
                    lf_samps_obj = np.array([self.lf_model(x_pre,s) for s in samples])
                    high_est_obj = np.mean(hf_samps_obj,axis=0)
                    
                    alpha_obj = (np.sum((hf_samps_obj-high_est_obj)*(lf_samps_obj-low_est_obj))) /\
                            (np.sum((lf_samps_obj-low_est_obj)*(lf_samps_obj-low_est_obj)))
                    # alpha = self.alpha
                    
                    self.results.append([high_est_obj - alpha_obj*np.mean((lf_samps_obj-low_est_obj))])
                    self.locations.append(x)
                    self.trust_regions.append(self.learning_rate)
                    return

        return