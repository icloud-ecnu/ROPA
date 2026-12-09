"""Local subset DP with active-band states and on-demand group costs."""
import time
import numpy as np
import mpmath as mp


def solve_local(fs, ft, base, length=8, alpha=.001, radius=2.):
    if not (isinstance(fs, int) and isinstance(ft, int) and 0 < fs <= ft):
        raise ValueError("Require integer frequency counts 0 < fs <= ft.")
    if not all(np.isfinite(x) for x in (length, base, alpha, radius)):
        raise ValueError("Fitting parameters must be finite.")
    if length < 1 or int(length) != length or base <= 1 or alpha < 0 or radius < 0:
        raise ValueError("Require L >= 1, base > 1, alpha >= 0 and radius >= 0.")
    length = int(length)
    started = time.perf_counter()
    delta = np.arange(length)
    weights = length-delta
    lam = alpha*weights.sum()
    gain = np.sqrt(ft/fs)
    ts = base**(-np.arange(fs, dtype=float)/fs)
    tt = base**(-np.arange(ft, dtype=float)/ft)
    A = np.sqrt(weights)[:, None]*np.exp(-1j*delta[:, None]*tt)
    B = gain*np.sqrt(weights)[:, None]*np.exp(-1j*delta[:, None]*ts)
    bands = [sum(1 << j for j in range(ft) if abs(j*fs-i*ft) <= radius*ft+1e-10)
             for i in range(fs)]
    last = [max((i for i in range(fs) if bands[i] >> j & 1), default=-1)
            for j in range(ft)]
    if -1 in last:
        raise ValueError("Infeasible radius: uncovered target")
    expires = [sum(1 << j for j in range(ft) if last[j] == i) for i in range(fs)]
    bands.append(0)
    cache = {}

    def fit(i, mask):
        key = i, mask
        if key in cache:
            return cache[key]
        js = [j for j in range(ft) if mask >> j & 1]
        design = A[:, js]
        exact = [k for k, j in enumerate(js) if i*ft == j*fs]
        if lam == 0 and exact:
            c = np.zeros(len(js), dtype=complex)
            c[exact[0]] = gain
            raw = 0.
        else:
            if lam:
                c = np.linalg.solve(design.conj().T@design+lam*np.eye(len(js)),
                                    design.conj().T@B[:, i])
            else:
                c = np.linalg.lstsq(design, B[:, i], rcond=None)[0]
            raw = float(np.linalg.norm(design@c-B[:, i])**2)
        value = raw+lam*float(np.linalg.norm(c)**2)
        cache[key] = value, js, c, raw
        return cache[key]

    V = {0: 0.}
    prev = {}
    transitions = 0
    peak = 1
    for i in range(fs):
        nxt = {}
        for used, old in V.items():
            free = bands[i] & ~used
            required = free & expires[i]
            take = free
            while take:
                if take & required == required:
                    transitions += 1
                    new = (used | take) & bands[i+1]
                    value = old+fit(i, take)[0]
                    if new not in nxt or value < nxt[new]:
                        nxt[new] = value
                        prev[i+1, new] = used, take
                take = (take-1) & free
        V = nxt
        peak = max(peak, len(V))
    if 0 not in V:
        raise ValueError("Infeasible radius: no complete partition")
    masks = []
    state = 0
    for stage in range(fs, 0, -1):
        state, take = prev[stage, state]
        masks.append(take)
    masks.reverse()
    # Initialization, on-demand fitting, DP and backtracking; exclude the
    # high-precision validation below, which is not part of initialization.
    search_seconds = time.perf_counter()-started
    groups = []
    coefficients = np.zeros(ft, complex)
    owner = np.full(ft, -1, dtype=int)
    raw_total = 0.
    audit_total = mp.mpf(0)
    with mp.workdps(80):
        for i, mask in enumerate(masks):
            value, js, c, raw = fit(i, mask)
            if lam:
                ma = mp.matrix([[mp.sqrt(length-d)*mp.exp(
                    -mp.j*d*mp.power(base, -mp.mpf(j)/ft)) for j in js] for d in range(length)])
                mb = mp.matrix([mp.sqrt(mp.mpf(ft)/fs)*mp.sqrt(length-d)*mp.exp(
                    -mp.j*d*mp.power(base, -mp.mpf(i)/fs)) for d in range(length)])
                ml = mp.mpf(str(alpha))*sum(range(1, length+1))
                mc = mp.lu_solve(ma.H*ma+ml*mp.eye(len(js)), ma.H*mb)
                mr = ma*mc-mb
                audit_total += mp.re((mr.H*mr)[0]+ml*(mc.H*mc)[0])
                np.testing.assert_allclose(c, np.array(list(mc), dtype=complex), rtol=1e-9, atol=1e-10)
            else:
                audit_total += value
            assert all(owner[j] == -1 for j in js)
            coefficients[js] = c
            owner[js] = i
            groups.append(js)
            raw_total += raw
    assert np.all(owner >= 0)
    assert abs(V[0]-float(audit_total)) < 1e-9*max(1., abs(V[0]))
    return {
        "Fs": fs, "Ft": ft, "base": base, "L": length, "alpha": alpha, "lambda": float(lam),
        "radius": radius, "groups": groups, "owner": owner.tolist(),
        "coefficients": [{"real": float(c.real), "imag": float(c.imag)} for c in coefficients],
        "objective": V[0], "raw_residual": raw_total,
        "penalty": float(lam*np.linalg.norm(coefficients)**2),
        "audited_objective": float(audit_total), "transitions": transitions,
        "peak_states": peak, "cached_group_fits": len(cache),
        "search_seconds": search_seconds,
        "seconds": time.perf_counter()-started,
        "scope": "Optimum within prescribed log-frequency band; not unrestricted global optimum.",
    }
