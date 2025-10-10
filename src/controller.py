from pydrake.all import LeafSystem
import numpy as np
# from ocp import make_ocp_solver
from ocp_casadi import nonlinear_ocp_solver_factory


class Controller(LeafSystem):
    def __init__(self, N, dt, mu_s, mu_d, Q, R, Q_N, Fmax, nx=4, nu=1, nz=1):
        super().__init__()

        # Ports
        self._x = self.DeclareVectorInputPort("state", nx)
        self._control_idx = self.DeclareDiscreteState(nu)
        self.DeclareStateOutputPort("control", self._control_idx)
        self.DeclarePeriodicDiscreteUpdateEvent(dt, 0.0, self.call_ocp)

        # self.ocp_solver, self.ocp, self.model = make_ocp_solver()
        self.ocp_solver = nonlinear_ocp_solver_factory(Q, R, Q_N, N, dt, Fmax)
        self.xg_prev = None
        self.ug_prev = None
        self.zg_prev = None
        self.x_target = np.zeros((nx, N+1))
        self.x_target[0, :] = -1.0

        self.N = N
        self.nx = nx
        self.nu = nu
        self.nz = nz
        self.mu_s = mu_s
        self.mu_d = mu_d

    def call_ocp(self, context, state):
        x0 = self._x.Eval(context)

        if self.xg_prev is None:
            self.xg_prev = np.tile(x0.reshape(-1, 1), self.N+1)
            self.ug_prev = np.zeros((self.nu, self.N))
            self.zg_prev = np.zeros((self.nz, self.N))

        # TODO magic numbers
        rho_init = 1.0
        for _ in range(4):
            p = np.array([0.5, 27, self.mu_s, self.mu_d, rho_init]) # [mr, mo, mu_s, mu_d, rho]

            # TODO try except, reset initial guess with None
            x, u, z, cost = self.ocp_solver(
                x0, 
                self.x_target, 
                self.xg_prev, 
                self.ug_prev, 
                self.zg_prev, 
                p)
            
            # set initial guess
            self.xg_prev = x
            self.ug_prev = u
            self.zg_prev = z

            rho_init * 0.1
        
        control = u[:, 0]

        state.set_value(self._control_idx, control)
        
        