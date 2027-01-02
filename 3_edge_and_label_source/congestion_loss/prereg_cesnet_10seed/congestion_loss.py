"""Pak Ruki's proposed congestion_distillation_loss -- EXACT prototype, DEV-ONLY exploratory.

Proposed loss (implemented verbatim, no mathematical changes):
    error        = student_flows - teacher_flows.detach()
    weighted_flow= (1 + alpha * queue_before.unsqueeze(-2)) * error.square()
    flow_term    = weighted_flow.sum(dim=-1).mean()
    queue_term   = torch.relu(queue_after - queue_limit).square().mean()
    total        = kd_loss + flow_weight * flow_term + queue_weight * queue_term

Shapes / semantics:
    student_flows, teacher_flows : [B, H, V, V]
        flow from source site v (row) to destination site v' (column).
        Retained work on the diagonal F[..., v, v]; neighbor forwarding off-diagonal
        (in the Milan ring, only the left/right neighbour entries are nonzero; all
        other entries are exactly zero in BOTH student and teacher, so their
        error terms vanish identically).
    queue_before, queue_after    : [B, H, V]
        backlog in units of one 10-minute slot of site capacity (mec.py units).
    queue_before.unsqueeze(-2)   : [B, H, 1, V] -> broadcasts over the SOURCE
        (row) dimension and weights each DESTINATION column v' by the congestion
        at destination v'.  This broadcast direction is Pak Ruki's spec, kept as-is.
    teacher_flows.detach()       : teacher targets never receive gradient.
    queue_after                  : student-side; in this stage it is produced by a
        DIFFERENTIABLE one-step simulator step applied to the student flows, so
        student queues remain differentiable while teacher targets are detached.
    queue_limit                  : 1.0 slot (= 10 minutes of site capacity); see
        CONGESTION_LOSS_RECORD.md for the exact formula and units.
    zero-weight control          : flow_weight = queue_weight = 0 reduces
        total == kd_loss exactly (IEEE: kd + 0*x + 0*y is bitwise kd for finite x,y).
"""
import torch


def congestion_distillation_loss(kd_loss, student_flows, teacher_flows, queue_before,
                                 queue_after, queue_limit, alpha=1.0, flow_weight=1.0,
                                 queue_weight=1.0):
    """Exact prototype. Returns (total, terms) where terms is a plain dict of floats."""
    error = student_flows - teacher_flows.detach()
    weighted_flow = (1 + alpha * queue_before.unsqueeze(-2)) * error.square()
    flow_term = weighted_flow.sum(dim=-1).mean()
    queue_term = torch.relu(queue_after - queue_limit).square().mean()
    total = kd_loss + flow_weight * flow_term + queue_weight * queue_term
    terms = dict(
        kd_loss=float(kd_loss.detach()),
        flow_term=float(flow_term.detach()),
        queue_term=float(queue_term.detach()),
        total=float(total.detach()),
    )
    return total, terms


def ring_flows(a, o, L, Rt):
    """Build the [.., V, V] flow matrix from Milan-ring outputs.

    a: [.., V] offered load; o: [.., V, 2] network output (keep-fraction, forward-split).
    Per mec.py/edge_ckd.py:  l = a*o0*o1 forwarded to the LEFT neighbour L(i),
    r = a*o0*(1-o1) forwarded to the RIGHT neighbour Rt(i), keep = a - l - r on the diagonal.
    Returns flows [.., V, V] (row = source site, column = destination), l [.., V], r [.., V], keep [.., V].
    """
    l = a * o[..., 0] * o[..., 1]
    r = a * o[..., 0] * (1 - o[..., 1])
    keep = a - l - r
    V = a.shape[-1]
    F = torch.zeros(*a.shape[:-1], V, V, dtype=a.dtype, device=a.device)
    idx = torch.arange(V, device=a.device)
    L_t = torch.as_tensor(L, device=a.device)
    R_t = torch.as_tensor(Rt, device=a.device)
    # advanced-index write: F[..., i, i] = keep_i ; F[..., i, L[i]] = l_i ; F[..., i, Rt[i]] = r_i
    F[..., idx, idx] = keep
    F[..., idx, L_t] = l
    F[..., idx, R_t] = r
    return F, l, r, keep


def ring_step_queue(keep, l, r, q_before, L, Rt):
    """Differentiable one-step queue update for the ring ( mec.py step(), queue part only).

    last_i = keep_i + r_{L(i)} + l_{Rt(i)} + q_i ;  queue_after = (last - 1).clamp(min=0)
    Capacity is 1 = one 10-minute slot of site service capacity. Differentiable w.r.t.
    keep/l/r (student flows) with q_before as a fixed (detached) input.
    """
    last = keep + r[..., L] + l[..., Rt] + q_before
    queue_after = (last - 1).clamp(min=0)
    return queue_after
