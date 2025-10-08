import casadi as ca

# generate an OCP and solve it with FATROP...
opti = ca.Opti()

N = 10 # horizon
dt = 0.025 # timestep
nx = 4
nu = 1

x = opti.variable(nx, N+1) # [xr, xo, xdotr, xdoto]
u = opti.variable(nu, N)

x0 = opti.parameter(nx)
x_ref = opti.parameter(nx, N+1)
u_ref = opti.parameter(nu, N)

