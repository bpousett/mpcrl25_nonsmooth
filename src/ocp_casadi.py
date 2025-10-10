import casadi as ca
import numpy as np
from dynamics import dynamics_erk4, mdf1, mdf2
from acados_template import plot_trajectories


nx = 4
nu = 1
nz = 1
zero = ca.SX(1, 1)


def QR_stage_cost_factory(Q, R):
    x = ca.SX.sym("x", nx)
    u = ca.SX.sym("u", nu)
    x_target = ca.SX.sym("x_target", nx)
    u_target = ca.SX.sym("u_target", nu)

    cost = (x - x_target).T @ Q @ (x - x_target)
    cost += (u - u_target).T @ R @ (u - u_target)

    stage_cost_func = ca.Function("stage_cost",
        [x, u, x_target, u_target],
        [cost],
        ["x", "u", "x_target", "u_target"],
        ["cost"]
    )
    return stage_cost_func


def nonlinear_ocp_solver_factory(Q, R, Q_N, N, dt, Fmax):
    stage_cost_func = QR_stage_cost_factory(Q, R)
    dynamics_func = dynamics_erk4()
    phi_func = mdf2()

    opti = ca.Opti()

    # ===== variables =====
    x = []
    u = []
    z = []
    for k in range(N):
        x.append(opti.variable(nx))
        u.append(opti.variable(nu))
        z.append(opti.variable(nz))
    x.append(opti.variable(nx))
    
    # ===== parameters =====
    x0 = opti.parameter(nx)
    x_target = opti.parameter(nx, N+1)
    u_target = ca.DM(nu, N)  # target input fixed to zero
    p = opti.parameter(5)   # [mr, mo, mu_s, mu_d, rho]

    # ===== stage constraints =====
    for k in range(N):
        # dynamics
        opti.subject_to(x[k+1] ==  dynamics_func(x[k], u[k], z[k], p[0:4], dt))

        # initial state
        if (k == 0):
            opti.subject_to(x[0] == x0)
            
        # input
        opti.subject_to((-Fmax <= u[k]) <= Fmax)

        # complementarity (smoothed contact)
        opti.subject_to(z[k] >= 0)
        opti.subject_to(phi_func(x[k]) >= 0)
        opti.subject_to(phi_func(x[k]) * z[k] <= p[4]) # relaxation
        # use the a slack variable to simplify the comp. constraint


    # ===== cost function =====
    cost = 0
    # stage
    for k in range(N):
        cost += stage_cost_func(x[k], u[k], x_target[k], u_target[k])
    # terminal
    cost += (x[-1] - x_target[-1]).T @ Q_N @ (x[-1] - x_target[-1])

    opti.minimize(cost)

    # ===== solver definition =====
    options = {
        "expand": True,
        "print_time": False,
        "ipopt": {
            "tol": 1e-5,
            "print_level": 5,
            "max_iter": 100,
            # "mu_init": 1e-3, # default 0.1
            # "bound_push": 1e-5, # default 0.01
            # "iterative_refinement": False,
        },
    }

    opti.solver("ipopt", options)

    ocp_solver = opti.to_function(
        "ocp_solver", 
        [x0, x_target, ca.hcat(x), ca.hcat(u), ca.hcat(z), p], 
        [ca.hcat(x), ca.hcat(u), ca.hcat(z), cost], 
        ["x0", "x_target", "x_guess", "u_guess", "z_guess", "p"],
        ["x", "u", "z", "cost"]
    )
    return ocp_solver


if __name__ == "__main__":
    Q = np.diag([1e-2, 100, 1e-2, 1])
    R = np.diag([1e-3])
    Q_N = np.diag([1, 100, 1, 10])
    N = 40
    dt = 0.05
    Fmax = 10

    ocp_solver = nonlinear_ocp_solver_factory(Q, R, Q_N, N, dt, Fmax)

    x0 = np.array([-0.8, -0.5, 0, 0])
    x_target = np.zeros((nx, N+1))
    x_target[0, :] = -1.0
    x_guess = np.tile(x0.reshape(-1, 1), N+1)
    u_guess = np.zeros((nu, N))
    z_guess = np.zeros((nz, N))
    p = np.array([0.5, 27, 1.0, 10.0, 5e-2]) # [mr, mo, mu_s, mu_d, rho]

    x, u, z, cost = ocp_solver(x0, x_target, x_guess, u_guess, z_guess, p)

    print(x.shape)
    print(u.shape)
    print(z.shape)
    
    plot_trajectories(
        x_traj_list=[x.T],
        u_traj_list=[u.T, z.T],
        labels_list=["ocp_casadi_result"],
        time_traj_list=[np.linspace(0, N*dt, N+1)],
        fig_filename="ocp_casadi.png"
    )
    pass