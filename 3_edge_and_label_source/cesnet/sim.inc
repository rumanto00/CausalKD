@torch.no_grad()
def sim(A, start, days, pol, Z, trig, thr):     # Z: config x ring x node x day
    K = Z.shape[0]; q = torch.zeros(K, A.shape[0], E); last = A[None, :, :, start * D - 1].expand(K, -1, -1); U = torch.zeros(K, A.shape[0], E, days)
    for d in range(days):
        for k in range(D):
            t = (start + d) * D + k; a = A[None, :, :, t].expand(K, -1, -1); l, r = rule(a, q, last, trig, thr)
            if pol is not None: o = pol(feats(a, q, last, A[None, :, :, t - D].expand_as(a), A[None, :, :, t - 7 * D].expand_as(a), k)); l, r = torch.where(Z[..., d], a * o[..., 0] * o[..., 1], l), torch.where(Z[..., d], a * o[..., 0] * (1 - o[..., 1]), r)
            q, last, c = step(a, q, l, r); U[..., d] += c / D
    return 1 - U

