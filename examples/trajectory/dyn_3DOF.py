import jax
import jax.numpy as jnp
from functools import partial
import cubic_spline as cs
# jax.config.update('jax_platform_name', 'cpu')
# jax.disable_jit()

rho0 = 0.002378
hr = 23800

mu = 0.14076539e17
radius = 20902900
S = 2690

m = 203000/32.174

a0 = 180/jnp.pi
cd0 = 0.07854
cd1 = -0.0061592 * a0
cd2 = 0.000621408 * a0**2
cl0 = -0.20704
cl1 = 0.029244 * a0

c0 = 1.0672181
c1 = -0.019213774*a0
c2 = 0.00021286289*a0**2
c3 = -0.0000010117249*a0**3

class Shuttle_500():
    def __init__(self, max_time=100, obj='heat'):
        self.num_steps = 10000
        self.max_time = max_time
        self.dt = self.max_time/self.num_steps
        assert obj == 'heat' or obj == 'lat'

        temp = jax.jit(find_objective_500)
        self.call_call = lambda x, u: temp(x, u,self.dt)
        self.gradient_call = jax.jacrev(self.call_call, argnums=(0))
        self.hessian_call = jax.hessian(self.call_call, argnums=(0))
        
        pass
    
    def __call__(self, optimizer_states, unc=[cd0,cl0]):
        return self.call_call(optimizer_states, unc)
    
    def gradient(self,optimizer_states, unc=[cd0,cl0]):
        return self.gradient_call(optimizer_states, unc)
    
    def hessian(self,optimizer_states, unc=[cd0,cl0]):
        return self.hessian_call(optimizer_states, unc)
    
class Shuttle_100():
    def __init__(self, max_time=100, obj='heat'):
        self.num_steps = 100
        self.max_time = max_time
        self.dt = self.max_time/self.num_steps
        assert obj == 'heat' or obj == 'lat'

        temp = jax.jit(find_objective_100)
        self.call_call = lambda x, u=[cd0,cl0]: temp(x, u,self.dt)
        self.gradient_call = jax.jacrev(self.call_call, argnums=(0))
        self.hessian_call = jax.hessian(self.call_call, argnums=(0))
        
        pass
    
    def __call__(self, optimizer_states, unc=[cd0,cl0]):
        return self.call_call(optimizer_states, unc)
    
    def gradient(self,optimizer_states, unc=[cd0,cl0]):
        return self.gradient_call(optimizer_states, unc)
    
    def hessian(self,optimizer_states, unc=[cd0,cl0]):
        return self.hessian_call(optimizer_states, unc)


def find_q(state,control):
    h, _, _, v, _, _ = state
    alpha, _ = control
    rho = rho0*jnp.exp(-h/hr)
    
    qr = 17700*jnp.sqrt(rho)*jnp.power(0.0001*v, 3.07)
    qa = c0 + c1*alpha + c2*alpha**2 + c3*alpha**3
    q = qr*qa
    return q #IN ENGLISH UNITS -- BTU/ft^2/sec

mapped_q = jax.vmap(find_q)

# @jax.jit
def find_objective_500(controls,unc,dt):
    controls = controls.reshape((-1,2))
    # con_func = jax.scipy.interpolate.RegularGridInterpolator((jnp.linspace(0,1,controls.shape[0]),),controls,method='linear')
    # controls = con_func(jnp.linspace(0,1,10000))
    diff_controls = jnp.mean((controls[1:] - controls[:-1])**2)
    linspace_orig = jnp.linspace(0,1,controls.shape[0])
    linspace = jnp.linspace(0,1,10000)
    con_func_0 = cs.InterpolatedUnivariateSpline(linspace_orig,controls[:,0],k=3)
    con_func_1 = cs.InterpolatedUnivariateSpline(linspace_orig,controls[:,1],k=3)
    controls = jnp.vstack((con_func_0(linspace),con_func_1(linspace))).T
    controls = jnp.insert(controls,-1,controls[-1],axis=0)
    all_state = run_flight_500(dt,controls,unc)
    # return (1/10000)*jnp.sum(mapped_q(all_state,controls)) + 1e6*(all_state[-1,2] - 25*jnp.pi/180)**2
    # return jnp.max(mapped_q(all_state,controls)) + 1e3*(all_state[-1,2] - 25*jnp.pi/180)**2
    return (all_state[-1,1] - 55*jnp.pi/180)**2 + (all_state[-1,2] - 25*jnp.pi/180)**2 + diff_controls
    # return -all_state[-1,2]
    # return (all_state[-1,2] - 40*jnp.pi/180)**2
    # return jnp.max(mapped_q(all_state,controls))
    # return jnp.sqrt(all_state[-1,2]**2 + all_state[-1,1]**2)

def find_objective_100(controls,unc,dt):
    controls = controls.reshape((-1,2))
    # con_func = jax.scipy.interpolate.RegularGridInterpolator((jnp.linspace(0,1,controls.shape[0]),),controls,method='linear')
    # controls = con_func(jnp.linspace(0,1,100))
    diff_controls = jnp.mean((controls[1:] - controls[:-1])**2)
    linspace_orig = jnp.linspace(0,1,controls.shape[0])
    linspace = jnp.linspace(0,1,100)
    con_func_0 = cs.InterpolatedUnivariateSpline(linspace_orig,controls[:,0],k=3)
    con_func_1 = cs.InterpolatedUnivariateSpline(linspace_orig,controls[:,1],k=3)
    controls = jnp.vstack((con_func_0(linspace),con_func_1(linspace))).T
    controls = jnp.insert(controls,-1,controls[-1],axis=0)
    all_state = run_flight_100(dt,controls,unc)
    # return (1/100)*jnp.sum(mapped_q(all_state,controls)) + 1e6*(all_state[-1,2] - 25*jnp.pi/180)**2
    # return (all_state[-1,2] - 25*jnp.pi/180)**2
    # return jnp.max(mapped_q(all_state,controls)) + 1e3*(all_state[-1,2] - 25*jnp.pi/180)**2
    return (all_state[-1,1] - 55*jnp.pi/180)**2 + (all_state[-1,2] - 25*jnp.pi/180)**2 +  diff_controls


def set_initial():
    #INITIAL CONDITIONS
    t = 0
    #Space Shuttle example
    h = 260000
    phi = jnp.deg2rad(0)
    theta = jnp.deg2rad(0)
    v = 25600
    gamma = jnp.deg2rad(-1)
    psi = jnp.deg2rad(90)
    
    
    state = jnp.array([h, phi, theta, v, gamma, psi])
    return state,t


def dynamics(state,control,unc):
    h, phi, theta, v, gamma, psi = state
    alpha, beta = control #Angle of Attack and Bank Angle
    
    
    r = radius + h
    g = mu/(r**2)

    Cd = unc[0] + cd1*alpha + cd2*alpha**2
    Cl = unc[1] + cl1*alpha
    
    rho = rho0*jnp.exp(-h/hr)
    
    D = 0.5*Cd*S*rho*v**2
    L = 0.5*Cl*S*rho*v**2
    
    h_dot = v*jnp.sin(gamma)
    phi_dot = (v/r)*jnp.cos(gamma)*jnp.sin(psi)/jnp.cos(theta)
    theta_dot = (v/r)*jnp.cos(gamma)*jnp.cos(psi)
    v_dot = -D/m - g*jnp.sin(gamma)
    gamma_dot = jnp.cos(beta)*L/(m*v) + jnp.cos(gamma)*(v/r - g/v)
    psi_dot = jnp.sin(beta)*L/(m*v*jnp.cos(gamma)) + jnp.cos(gamma)*jnp.sin(psi)*jnp.sin(theta)*v/(r*jnp.cos(theta))
    
    state_dot = jnp.array([h_dot, phi_dot, theta_dot, v_dot, gamma_dot, psi_dot])
    state_dot = jax.lax.cond(h <= 0, lambda x: jnp.array([0.0,0.0,0.0,0.0,0.0,0.0]), lambda x: x, state_dot)
    return state_dot


def set_bounds(state):
    h, phi, theta, v, gamma, psi = state
    h = jax.lax.cond(h < 0, lambda x: 0.0, lambda x: x, h)
    v = jax.lax.cond(v < 1, lambda x: 1.0, lambda x: x, v)
    theta = jax.lax.cond(jnp.abs(theta) > 89*jnp.pi/180, lambda x: jnp.sign(x)*89.0*jnp.pi/180, lambda x: x, theta)
    gamma = jax.lax.cond(jnp.abs(gamma) > 89*jnp.pi/180, lambda x: jnp.sign(x)*89.0*jnp.pi/180, lambda x: x, gamma)
    state = jnp.array([h, phi, theta, v, gamma, psi])
    return state

def RK4_step(state,control,new_control,t,dt,unc):
    k1_q = dynamics(state,control,unc)
    k2_q = dynamics(state + k1_q*dt/2, (control+new_control)/2,unc)
    k3_q = dynamics(state + k2_q*dt/2, (control+new_control)/2,unc)
    k4_q = dynamics(state + k3_q*dt, new_control,unc)
    new_state = state + ((1/6)*k1_q + (1/3)*k2_q + (1/3)*k3_q + (1/6)*k4_q)*dt
    new_state = set_bounds(new_state)
    new_t = t + dt
    return new_state, new_t


def dynamic_step(state,control,new_control,t,dt,unc):
    state, t = RK4_step(state,control,new_control,t,dt,unc)
    return state, t


@jax.jit
def step(i, tup):
    states,controls,t,dt,unc = tup
    state, t = dynamic_step(states[i],controls[i],controls[i+1],t,dt,unc)
    states = states.at[i+1].set(state)
    
    return (states,controls,t,dt,unc)

# @partial(jax.jit, static_argnums=(0,1))
def run_flight_500(dt,controls,unc):
    

    states = jnp.zeros((10000, 6))
    state,t = set_initial()
    
    i = 0
    states = states.at[i].set(state)
        
    inp = (states,controls,t,dt,unc)
    tup = jax.lax.fori_loop(0,10000,step,inp)
    
    states = tup[0]

    return states

def run_flight_100(dt,controls,unc):
    

    states = jnp.zeros((100, 6))
    state,t = set_initial()
    
    i = 0
    states = states.at[i].set(state)
        
    inp = (states,controls,t,dt,unc)
    tup = jax.lax.fori_loop(0,100,step,inp)
    
    states = tup[0]

    return states

@jax.jit
def hamiltonian(control, state, costate):
    return jnp.dot(costate, dynamics(state, control))

dHdx = jax.jacobian(hamiltonian, argnums=(1))
dHdu = jax.jacobian(hamiltonian, argnums=(0))

def find_residuals(costates,states,controls):
    res = jax.vmap(dHdu)(controls,states,costates)
    return res

def costate_dynamics(costate,state,control):
    return -dHdx(control,state,costate)

def costate_RK4_step(costate,state,control,t,dt):
    k1_q = costate_dynamics(costate,state,control)
    k2_q = costate_dynamics(costate + k1_q*dt/2, state,control)
    k3_q = costate_dynamics(costate + k2_q*dt/2, state,control)
    k4_q = costate_dynamics(costate + k3_q*dt, state,control)
    new_state = costate + ((1/6)*k1_q + (1/3)*k2_q + (1/3)*k3_q + (1/6)*k4_q)*dt
    new_t = t + dt
    return new_state, new_t


def codynamic_step(costate,state,control,t,dt):
    costate, t = costate_RK4_step(costate,state,control,t,dt)
    return costate, t

@jax.jit
def costep(i, tup):
    costates,states,controls,t,dt = tup

    costate, t = codynamic_step(costates[i],states[i],controls[i],t,dt)
    costates = costates.at[i+1].set(costate)
    
    return (costates,states,controls,t,dt)

def set_costate_initial(max_time):
    return jnp.array([0.0,0.0,-1.0,0.0,0.0,0.0]), max_time

def run_costate_flight(dt,max_time,controls,states):
    

    arr_len = states.shape[0]
    costates = jnp.zeros((arr_len, 6))
    
    costate,t = set_costate_initial(max_time)
    
    i = 0
    costates = costates.at[i].set(costate)
        
    inp = (costates,states,controls,t,-dt)
    tup = jax.lax.fori_loop(0,arr_len,costep,inp)
    
    costates = tup[0]
    costates = costates[::-1]

    return costates


#%%