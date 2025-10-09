from pydrake.all import LeafSystem
import numpy as np
# from ocp import make_ocp_solver


class Controller(LeafSystem):
    def __init__(self, dt, nx=4, nu=1):
        super().__init__()

        # Ports
        self._x = self.DeclareVectorInputPort("state", nx)
        self._control_idx = self.DeclareDiscreteState(nu)
        self.DeclareStateOutputPort("control", self._control_idx)
        self.DeclarePeriodicDiscreteUpdateEvent(dt, 0.0, self.call_ocp) # TODO magic number

        # self.ocp_solver, self.ocp, self.model = make_ocp_solver()

    def call_ocp(self, context, state):
        # TODO get the state, set the value
        x = self._x.Eval(context)
        u = np.array([1])

        state.set_value(self._control_idx, u)
        
        