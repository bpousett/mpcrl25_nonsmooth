import casadi as ca
import numpy as np
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver, plot_trajectories, ACADOS_INFTY


def sliding_block_imp_dynamics_1d():
    """
    NOTE no contact location parameterization
    """
    g = 9.81 # not used, captured in mu_s, mu_d

    x = ca.SX.sym("x", 4) # [qr, qo, qdotr, qdoto]
    xdot = ca.SX.sym("xdot", 4)
    zero = ca.SX(1, 1)
    z = ca.SX.sym("z", 1) # contact forces
    u = ca.SX.sym("u", 1)
    p = ca.SX.sym("p", 5) # [mr, mo, mu_s, mu_d, rho]

    phi = (x[1] - x[0] - 0.3 / 2 - 0.05) 

    f = ca.vertcat(
        x[2],
        x[3],
        1/p[0] * (u - z),
        # 1/p[1] * (z - p[2]*ca.sign(x[3]) - p[3]*x[3]),
        1/p[1] * (z - p[3]*x[3]),
        # 1/p[1] * (z),
        phi * z - p[4]
    )

    model = AcadosModel()
    model.x = x
    model.xdot = xdot
    model.u = u
    model.z = z
    model.p = p

    model.f_impl_expr = (ca.vertcat(xdot, zero) - f)
    model.name = "robot"

    return model


def make_ocp_solver():
    # create ocp object to formulate the OCP
    ocp = AcadosOcp()

    # set model
    model = sliding_block_imp_dynamics_1d()
    ocp.model = model

    Tf = 1.0
    nx = model.x.rows()
    nu = model.u.rows()
    N = 50 # 0.02

    # set prediction horizon
    ocp.solver_options.N_horizon = N
    ocp.solver_options.tf = Tf

    # cost matrices
    Q_mat = 2*np.diag([1e-1, 10, 1e-1, 1e-1])
    R_mat = 2*np.diag([1e-3])

    # path cost
    ocp.cost.cost_type = 'LINEAR_LS'
    ocp.cost.Vx = np.vstack([np.eye(nx), np.zeros((1, nx))])
    ocp.cost.Vu = np.array([[0, 0, 0, 0, 1]]).T
    ocp.cost.Vz = np.array([[0, 0, 0, 0, 0]]).T
    ocp.cost.yref = np.array([-1, 0, 0, 0, 0])
    ocp.cost.W = ca.diagcat(Q_mat, R_mat).full()

    # terminal cost
    ocp.cost.cost_type_e = 'LINEAR_LS'
    ocp.cost.Vx_e = np.eye(nx)
    ocp.cost.yref_e = np.array([-1, 0, 0, 0])
    ocp.cost.W_e = ca.diagcat(Q_mat).full()

    # set constraints (not dynamics)
    Fmax = 5
    ocp.constraints.lbu = np.array([-Fmax])
    ocp.constraints.ubu = np.array([+Fmax])
    ocp.constraints.idxbu = np.array([0])
    ocp.constraints.x0 = np.array([-1.0, -0.5, 0.0, 0])
    
    # non penetration constraint
    # ocp.constraints.lg = np.array([0.05 + 0.3 / 2])
    # ocp.constraints.ug = np.array([ACADOS_INFTY])
    # ocp.constraints.C = np.array([[-1, 1, 0, 0]])
    # ocp.constraints.D = np.zeros((1,1))

    # set parameters
    ocp.parameter_values = np.array([1, 1, 0.0, 1.0, 5e-2])

    # set options
    ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM' # FULL_CONDENSING_QPOASES
    # PARTIAL_CONDENSING_HPIPM, FULL_CONDENSING_QPOASES, FULL_CONDENSING_HPIPM,
    # PARTIAL_CONDENSING_QPDUNES, PARTIAL_CONDENSING_OSQP, FULL_CONDENSING_DAQP
    ocp.solver_options.hessian_approx = 'GAUSS_NEWTON' # 'GAUSS_NEWTON', 'EXACT'
    ocp.solver_options.integrator_type = 'IRK'
    ocp.solver_options.collocation_type = "GAUSS_RADAU_IIA"
    ocp.solver_options.sim_method_num_stages = 3
    ocp.solver_options.sim_method_num_steps = 100
    # ocp.solver_options.print_level = 1
    ocp.solver_options.nlp_solver_type = 'SQP' # SQP_RTI, SQP
    ocp.solver_options.globalization = 'MERIT_BACKTRACKING' # turns on globalization

    ocp_solver = AcadosOcpSolver(ocp)

    return ocp_solver, ocp, model

def call_solver():
    # TODO make better
    Tf = 1.0
    N = 50
    nx = 4
    nu = 1

    ocp_solver, ocp, model = make_ocp_solver()

    simX = np.zeros((N+1, nx))
    simU = np.zeros((N, nu))

    status = ocp_solver.solve()
    ocp_solver.print_statistics() # encapsulates: stat = ocp_solver.get_stats("statistics")

    if status != 0:
        raise Exception(f'acados returned status {status}.')

    # get solution
    for i in range(N):
        simX[i,:] = ocp_solver.get(i, "x")
        simU[i,:] = ocp_solver.get(i, "u")
    simX[N,:] = ocp_solver.get(N, "x")


    plot_trajectories(
        x_traj_list=[simX],
        u_traj_list=[simU],
        time_traj_list=[np.linspace(0, Tf, N+1)],
        time_label=model.t_label,
        labels_list=['OCP result'],
        x_labels=model.x_labels,
        u_labels=model.u_labels,
        idxbu=ocp.constraints.idxbu,
        lbu=ocp.constraints.lbu,
        ubu=ocp.constraints.ubu,
        X_ref=None,
        U_ref=None,
        fig_filename='ocp.png',
        x_min=None,
        x_max=None,
    )


if __name__ == '__main__':
    call_solver()
