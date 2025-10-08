import casadi as ca


def sliding_block_dynamics_1d(mr, mo, mu_s, mu_d, dt):
    """
    NOTE no contact location parameterization
    """
    g = 9.81 # not used, captured in mu_s, mu_d

    x = ca.SX.sym("x", 4) # [qr, qo, qdotr, qdoto]
    z = ca.SX.sym("z", 1) # contact forces
    u = ca.SX.sym("u", 1)

    xdot = ca.vertcat(
        x[2],
        x[3],
        1/mr * (u - z),
        1/mo * (z - mu_s*ca.sign(x[3]) - mu_d*x[3]),
    )
    fc = ca.Function("fc",
        [x, z, u],
        [xdot],
        ["x", "z", "u"],
        ["xdot"]
        )
    
    # ====== implicit euler integration ======
    xkp1 = ca.SX.sym("xkp1", 4)
    zkp1 = ca.SX.sym("zkp1", 1)
    ukp1 = ca.SX.sym("zkp1", 1)

    xk = xkp1 - dt * fc(xkp1, z, u)

    f = ca.Function("f",
        [xkp1, zkp1, ukp1],
        [xk],
        ["xkp1", "zkp1", "ukp1"],
        ["xk"]
    )

