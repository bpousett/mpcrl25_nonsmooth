import casadi as ca

def sliding_block_dynamics_1d():
    """
    NOTE no contact location parameterization
    """
    x = ca.SX.sym("x", 4) # [qr, qo, qdotr, qdoto]
    z = ca.SX.sym("z", 1) # contact forces (algebraic var/opti var)
    u = ca.SX.sym("u", 1)
    p = ca.SX.sym("p", 4) # [mr, mo, mu_s, mu_d]

    xdot = ca.vertcat(
        x[2],
        x[3],
        1/p[0] * (u - z),
        1/p[1] * (z - p[2]*ca.sign(x[3]) - p[3]*x[3]),
        # 1/p[1] * (z - p[3]*x[3]), # no coulomb/static friction
        # 1/p[1] * (z), # no viscous friction
    )
    return ca.Function("fc",
                       [x, u, z, p],
                       [xdot],
                       ["x", "u", "z", "p"],
                       ["xdot"]
                       )

def mdf1():
    """nominal left sided mdf, can go negative"""
    r = 0.05 # sphere radius
    b = 0.3  # box length
    x = ca.SX.sym("x", 4)
    phi = x[1] - x[0] - r - b / 2
    return ca.Function("phi",
                       [x],
                       [phi],
                       ["x"],
                       ["phi"]
                       )

def mdf2():
    """left sided mdf, clipped at 0"""
    r = 0.05 # sphere radius
    b = 0.3  # box length
    x = ca.SX.sym("x", 4)
    phi = x[1] - x[0] - r - b / 2
    phi = ca.fmax(phi, 0)
    return ca.Function("phi",
                       [x],
                       [phi],
                       ["x"],
                       ["phi"]
                       )

def dynamics_erk4():
    xk = ca.SX.sym("xk", 4)
    uk = ca.SX.sym("uk", 1)
    zk = ca.SX.sym("zk", 1) # contact forces (algebraic var/opti var)
    p = ca.SX.sym("p", 4) # [mr, mo, mu_s, mu_d]
    dt = ca.SX.sym("dt", 1)

    fc = sliding_block_dynamics_1d()

    k1 = fc(xk, uk, zk, p)
    k2 = fc(xk + 0.5 * dt * k1, uk, zk, p)
    k3 = fc(xk + 0.5 * dt * k2, uk, zk, p)
    k4 = fc(xk + k3 * dt, uk, zk, p)

    xkp1 = xk + (1 / 6) * (k1 + 2 * k2 + 2 * k3 + k4) * dt
    return ca.Function("f",
                       [xk, uk, zk, p, dt],
                       [xkp1],
                       ["xk", "uk", "zk", "p", "dt"],
                       ["xkp1"])
