# Flow-matching and flow-map losses on the linear interpolant x_t = (1 - t) x_0 + t x_1, t = 0 being the data

# Libraries
import torch

# Inset of the time interval, the ends of the linear interpolant being singular
TMIN = 1e-4

# Floor of sigma_t in the SCALLOP target
CDM_SIGMA_MIN = 1e-3


def sample_time(batch_size, device):
    """Samples times uniformly on [TMIN, 1 - TMIN]"""
    return TMIN + (1.0 - 2.0 * TMIN) * torch.rand((batch_size,), device=device)


def expand(t, x):
    """Views the times t of shape (batch_size,) as (batch_size, *data_shape_ones) to broadcast against x"""
    return t.view(-1, *((1,) * (x.ndim - 1)))


def interpolate(x0, x1, t):
    """Returns x_t = (1 - t) x_0 + t x_1 and the conditional velocity x_1 - x_0"""
    return x0 + expand(t, x0) * (x1 - x0), x1 - x0


def squared_norm(x):
    """Squared norm of every row of x, in fp32"""
    return torch.square(x.float()).flatten(1).sum(dim=1)


def split(batch_size, share):
    """Number of rows of the first slice of a batch split with the given share, each slice keeping at least one row"""
    return min(max(round(share * batch_size), 1), batch_size - 1)


@torch.compiler.disable
def hutchinson_diagonal(fn, x):
    """One-probe Hutchinson estimate eps * (J eps) of the Jacobian diagonal of fn at x, with eps ~ N(0, I)

    NOTE: The JVP runs outside torch.compile, which fails on it.
    """
    eps = torch.randn_like(x)
    return (eps * torch.func.jvp(fn, (x,), (eps,))[1]).detach()


def flow_matching_loss(net, x0, x1):
    """Antithetic flow-matching loss of a velocity field, averaging the residuals of the prior draws x_1 and -x_1

    Args:
        * net (AtomDiT): Velocity field v(x_t, t)
        * x0 (torch.Tensor of shape (batch_size, num_atoms, 3)): Data
        * x1 (torch.Tensor of shape (batch_size, num_atoms, 3)): Prior draws

    Returns:
        * loss (torch.Tensor of shape (batch_size,)): Loss
    """
    t = sample_time(x0.shape[0], x0.device)
    xt, v = interpolate(x0, x1, t)
    xt_, v_ = interpolate(x0, -x1, t)
    out, out_ = net(torch.cat([xt, xt_]), torch.cat([t, t])).chunk(2)
    return 0.5 * (squared_norm(out - v) + squared_norm(out_ - v_))


def diagonal_loss(net, x0, x1, teacher):
    """Regression of the diagonal u(x_t, t, t) of a single-head flow map onto the teacher velocity v(x_t, t)"""
    t = sample_time(x0.shape[0], x0.device)
    xt, _ = interpolate(x0, x1, t)
    with torch.no_grad():
        vt = teacher(xt, t).float()
    return squared_norm(net(xt, t, t) - vt)


def esd_loss(net, x0, x1, teacher, diagonal_share=0.75, lambda_avg=1.0):
    """Eulerian self-distillation: u(x_t, t, s) = v(x_t, t) + (s - t) d/dt u(x_t, t, s) along the teacher velocity

    NOTE: The diagonal share of the batch regresses u(x_t, t, t) onto the teacher, the rest carries the identity,
    whose time derivative is stop-gradiented.

    Args:
        * net (FlowMapDiT): Average velocity u(x_t, t, s)
        * x0 (torch.Tensor of shape (batch_size, num_atoms, 3)): Data
        * x1 (torch.Tensor of shape (batch_size, num_atoms, 3)): Prior draws
        * teacher (AtomDiT): Frozen velocity field v(x_t, t)
        * diagonal_share (float): Share of the batch at s = t (default is 0.75)
        * lambda_avg (float): Weight of the identity (default is 1.0)

    Returns:
        * loss (torch.Tensor of shape (batch_size,)): Loss
    """
    # Regress the diagonal onto the teacher
    n = split(x0.shape[0], diagonal_share)
    loss_diag = diagonal_loss(net, x0[:n], x1[:n], teacher)
    # Apply the identity off the diagonal
    t, s = sample_time(x0.shape[0] - n, x0.device), sample_time(x0.shape[0] - n, x0.device)
    xt, _ = interpolate(x0[n:], x1[n:], t)
    with torch.no_grad():
        vt = teacher(xt, t).float()
    u, du = torch.func.jvp(lambda x_, t_: net(x_, t_, s), (xt, t), (vt, torch.ones_like(t)))
    target = vt + expand(s - t, xt) * du.detach()
    return torch.cat([loss_diag, lambda_avg * squared_norm(u - target)])


def lsd_loss(net, x0, x1, teacher, diagonal_share=0.5, lambda_avg=1.0):
    """Lagrangian self-distillation of the velocity head: u(x_t, t, s) + (s - t) d/ds u(x_t, t, s) = u(x_s, s, s)

    NOTE: The diagonal share of the batch regresses u(x_t, t, t) onto the teacher. The rest bootstraps the map from
    its own stop-gradiented diagonal at the mapped point x_s, the derivative in s being left in the graph.

    Args:
        * net (DualHeadFlowMapDiT): Flow map, trained through its velocity head
        * x0 (torch.Tensor of shape (batch_size, num_atoms, 3)): Data
        * x1 (torch.Tensor of shape (batch_size, num_atoms, 3)): Prior draws
        * teacher (AtomDiT): Frozen velocity field v(x_t, t)
        * diagonal_share (float): Share of the batch at s = t (default is 0.5)
        * lambda_avg (float): Weight of the identity (default is 1.0)

    Returns:
        * loss (torch.Tensor of shape (batch_size,)): Loss
    """
    # Regress the diagonal onto the teacher
    n = split(x0.shape[0], diagonal_share)
    loss_diag = diagonal_loss(net, x0[:n], x1[:n], teacher)
    # Bootstrap the map off the diagonal
    t, s = sample_time(x0.shape[0] - n, x0.device), sample_time(x0.shape[0] - n, x0.device)
    xt, _ = interpolate(x0[n:], x1[n:], t)
    u, du = torch.func.jvp(lambda s_: net(xt, t, s_), (s,), (torch.ones_like(s),))
    with torch.no_grad():
        xs = xt + expand(s - t, xt) * u
        target = net(xs, s, s)
    return torch.cat([loss_diag, lambda_avg * squared_norm(u + expand(s - t, xt) * du - target)])


def falcon_loss(net, x0, x1, teacher, diagonal_share=0.75, lambda_avg=1.0, lambda_r=10.0):
    """FALCON: the ESD loss plus the cycle consistency of the map x_t -> x_s -> x_t

    Args:
        * net (FlowMapDiT): Average velocity u(x_t, t, s)
        * x0 (torch.Tensor of shape (batch_size, num_atoms, 3)): Data
        * x1 (torch.Tensor of shape (batch_size, num_atoms, 3)): Prior draws
        * teacher (AtomDiT): Frozen velocity field v(x_t, t)
        * diagonal_share (float): Share of the batch at s = t (default is 0.75)
        * lambda_avg (float): Weight of the average-velocity identity (default is 1.0)
        * lambda_r (float): Weight of the cycle consistency (default is 10.0)

    Returns:
        * loss (torch.Tensor of shape (batch_size,)): Loss
    """
    # Regress the diagonal onto the teacher
    n = split(x0.shape[0], diagonal_share)
    loss_diag = diagonal_loss(net, x0[:n], x1[:n], teacher)
    # Apply the identity off the diagonal
    t, s = sample_time(x0.shape[0] - n, x0.device), sample_time(x0.shape[0] - n, x0.device)
    xt, _ = interpolate(x0[n:], x1[n:], t)
    with torch.no_grad():
        vt = teacher(xt, t).float()
    u, du = torch.func.jvp(lambda x_, t_: net(x_, t_, s), (xt, t), (vt, torch.ones_like(t)))
    target = vt + expand(s - t, xt) * du.detach()
    # Map to s and back to t
    xs = xt + expand(s - t, xt) * u
    xt_ = xs + expand(t - s, xt) * net(xs, s, t)
    return torch.cat([loss_diag, lambda_avg * squared_norm(u - target) + lambda_r * squared_norm(xt_ - xt)])


def falcon_a_loss(net, x0, x1, teacher, lambda_avg=1.0, lambda_r=10.0, lam=0.5):
    """FALCON-A: the split identity u(x_t, t, s) = (1 - lam) u(x_t, t, r) + lam u(x_r, r, s) at r = lam t + (1 - lam) s

    NOTE: Every sample carries the stop-gradiented split identity, the regression of u(x_t, t, t) onto the teacher
    and the cycle consistency.

    Args:
        * net (FlowMapDiT): Average velocity u(x_t, t, s)
        * x0 (torch.Tensor of shape (batch_size, num_atoms, 3)): Data
        * x1 (torch.Tensor of shape (batch_size, num_atoms, 3)): Prior draws
        * teacher (AtomDiT): Frozen velocity field v(x_t, t)
        * lambda_avg (float): Weight of the split identity (default is 1.0)
        * lambda_r (float): Weight of the cycle consistency (default is 10.0)
        * lam (float): Position of the split point (default is 0.5)

    Returns:
        * loss (torch.Tensor of shape (batch_size,)): Loss
    """
    # Get the times and the interpolant
    t, s = sample_time(x0.shape[0], x0.device), sample_time(x0.shape[0], x0.device)
    xt, _ = interpolate(x0, x1, t)
    with torch.no_grad():
        vt = teacher(xt, t).float()
    # Build the split target through r
    r = lam * t + (1.0 - lam) * s
    with torch.no_grad():
        u_tr = net(xt, t, r)
        u_rs = net(xt + expand(r - t, xt) * u_tr, r, s)
        target = (1.0 - lam) * u_tr + lam * u_rs
    # Map to s and back to t
    u = net(xt, t, s)
    xs = xt + expand(s - t, xt) * u
    xt_ = xs + expand(t - s, xt) * net(xs, s, t)
    return squared_norm(net(xt, t, t) - vt) + lambda_avg * squared_norm(u - target) + lambda_r * squared_norm(xt_ - xt)


def joint_lsd_loss(net, x0, x1):
    """Lagrangian self-distillation of both heads of a dual-head flow map

    NOTE: The derivative in s of the divergence head is stop-gradiented, the one of the velocity head is not. The
    divergence residual is divided by the dimension.

    Args:
        * net (DualHeadFlowMapDiT): Flow map
        * x0 (torch.Tensor of shape (batch_size, num_atoms, 3)): Data
        * x1 (torch.Tensor of shape (batch_size, num_atoms, 3)): Prior draws

    Returns:
        * loss (torch.Tensor of shape (batch_size,)): Loss
    """
    t, s = sample_time(x0.shape[0], x0.device), sample_time(x0.shape[0], x0.device)
    xt, _ = interpolate(x0, x1, t)
    (u, d), (du, dd) = torch.func.jvp(lambda s_: net(xt, t, s_, return_divergence=True), (s,), (torch.ones_like(s),))
    with torch.no_grad():
        u_s, d_s = net(xt + expand(s - t, xt) * u, s, s, return_divergence=True)
    st = expand(s - t, xt)
    return squared_norm(u + st * du - u_s) + squared_norm(d + st * dd.detach() - d_s) / x0[0].numel()


def f2d2_loss(net, x0, x1, teacher, diagonal_share=0.5):
    """F2D2: joint Lagrangian self-distillation, and on the diagonal s = t the regression of the velocity head onto
    the teacher and of the divergence head onto the one-probe Hutchinson estimate of minus the Jacobian diagonal of
    the teacher

    Args:
        * net (DualHeadFlowMapDiT): Flow map
        * x0 (torch.Tensor of shape (batch_size, num_atoms, 3)): Data
        * x1 (torch.Tensor of shape (batch_size, num_atoms, 3)): Prior draws
        * teacher (AtomDiT): Frozen velocity field v(x_t, t)
        * diagonal_share (float): Share of the batch at s = t (default is 0.5)

    Returns:
        * loss (torch.Tensor of shape (batch_size,)): Loss
    """
    # Regress both heads on the diagonal
    n = split(x0.shape[0], diagonal_share)
    t = sample_time(n, x0.device)
    xt, _ = interpolate(x0[:n], x1[:n], t)
    u, d = net(xt, t, t, return_divergence=True)
    with torch.no_grad():
        vt = teacher(xt, t).float()
    target = -hutchinson_diagonal(lambda x_: teacher(x_, t), xt)
    loss_diag = squared_norm(u - vt) + squared_norm(d - target) / x0[0].numel()
    # Self-distill off the diagonal
    return torch.cat([loss_diag, joint_lsd_loss(net, x0[n:], x1[n:])])


def scallop_loss(net, x0, x1, teacher, diagonal_share=0.5):
    """SCALLOP: F2D2 with the conditional divergence-matching target of the divergence head, weighted by sigma_t

    NOTE: The data and the prior draws are mean-free, so the target is stated on the subspace of centred
    configurations, of dimension 3 (num_atoms - 1).

    Args:
        * net (DualHeadFlowMapDiT): Flow map
        * x0 (torch.Tensor of shape (batch_size, num_atoms, 3)): Mean-free data
        * x1 (torch.Tensor of shape (batch_size, num_atoms, 3)): Mean-free prior draws
        * teacher (AtomDiT): Frozen velocity field v(x_t, t)
        * diagonal_share (float): Share of the batch at s = t (default is 0.5)

    Returns:
        * loss (torch.Tensor of shape (batch_size,)): Loss
    """
    # Regress both heads on the diagonal
    n = split(x0.shape[0], diagonal_share)
    t = sample_time(n, x0.device)
    xt, v_cond = interpolate(x0[:n], x1[:n], t)
    u, d = net(xt, t, t, return_divergence=True)
    with torch.no_grad():
        vt = teacher(xt, t).float()
    sigma = expand(t.clamp(min=CDM_SIGMA_MIN), xt)
    target = -(x1[:n] / sigma * (vt - v_cond) + (1.0 - 1.0 / x0.shape[1]) / sigma)
    loss_diag = squared_norm(u - vt) + sigma.flatten() * squared_norm(d - target) / x0[0].numel()
    # Self-distill off the diagonal
    return torch.cat([loss_diag, joint_lsd_loss(net, x0[n:], x1[n:])])
