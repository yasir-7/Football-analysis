import numpy as np

def compute_time_to_intercept(p_def, v_def, p_att, v_att,
                              tau_r=0.5, v_max=8.5, beta_penalty=True):
    p_def_react = p_def + v_def * tau_r
    p_att_react = p_att + v_att * tau_r
    dist = np.linalg.norm(p_att_react - p_def_react)
    t_run = dist / v_max
    tau_i = tau_r + t_run
    if beta_penalty:
        u = p_def_react - p_def
        v = p_att_react - p_att
        if np.linalg.norm(u)>0 and np.linalg.norm(v)>0:
            cos_t = np.dot(u,v)/(np.linalg.norm(u)*np.linalg.norm(v))
            beta  = np.arccos(np.clip(cos_t,-1,1))
            tau_beta = (np.linalg.norm(u)*beta)/np.pi
        else:
            tau_beta = 0
        return tau_i + tau_beta
    return tau_i

def intercept_probability(t_i, T=1.5, sigma=0.45):
    z = (T - t_i) * (np.pi * np.sqrt(3) * sigma)
    return 1.0/(1.0 + np.exp(-z))

class PressingCalculator:
    def __init__(self, speed_thresh=1.5):
        # speed_thresh now in m/s
        self.speed_thresh = speed_thresh

    import numpy as np

class PressingCalculator:
    def __init__(self, speed_thresh=1.5, tau_r=0.5, v_max=8.5, sigma=0.45, T=1.5):
        self.speed_thresh = speed_thresh
        self.tau_r        = tau_r
        self.v_max        = v_max
        self.sigma        = sigma
        self.T            = T
        self.const        = np.pi * np.sqrt(3) * sigma

    def frame_pressure(self, players):
        # split home/away
        defs = [p for p in players if p['team']=='home']
        atks = [p for p in players if p['team']=='away']
        nD, nA = len(defs), len(atks)
        if nD == 0 or nA == 0:
            return {atk['track_id']: 0.0 for atk in atks}

        # build arrays
        D  = np.vstack([d['centroid'] for d in defs])   # (nD,2)
        Vd = np.vstack([d['vel']     for d in defs])    # (nD,2)
        A  = np.vstack([a['centroid'] for a in atks])   # (nA,2)
        Va = np.vstack([a['vel']      for a in atks])   # (nA,2)

        # 1) reaction positions
        D_re = D + Vd * self.tau_r      # (nD,2)
        A_re = A + Va * self.tau_r      # (nA,2)

        # 2) distances: broadcast to (nA,nD)
        dist = np.linalg.norm(A_re[:,None,:] - D_re[None,:,:], axis=2)

        # 3) run time matrix + base tau
        t_run = dist / self.v_max
        tau_i = self.tau_r + t_run      # (nA,nD)

        # 4) orientation penalty (vectorized)
        if True:
            U = D_re - D                # (nD,2)
            V = A_re - A                # (nA,2)
            # cosθ for each pair: dot(U[j],V[i])/(||U[j]||*||V[i]||)
            norms_U = np.linalg.norm(U, axis=1)  # (nD,)
            norms_V = np.linalg.norm(V, axis=1)  # (nA,)
            # avoid divide by zero
            norms_U[norms_U==0] = 1e-6
            norms_V[norms_V==0] = 1e-6
            cosT = (V[:,None,:] @ U[None,:,:].transpose(0,2,1)).diagonal(axis1=1,axis2=2) / (norms_V[:,None]*norms_U[None,:])
            beta = np.arccos(np.clip(cosT, -1,1))
            tau_beta = (norms_U[None,:] * beta) / np.pi
            tau_i += tau_beta

        # 5) mask out “inactive” defenders
        speeds = np.linalg.norm(Vd, axis=1)            # (nD,)
        active = speeds >= self.speed_thresh
        tau_i[:,~active] = np.inf

        # 6) intercept probabilities
        Z = (self.T - tau_i) * self.const
        Pij = 1.0 / (1.0 + np.exp(-Z))                  # (nA,nD)

        # 7) aggregate: Pj = 1 - Π(1 - pij)
        Pno = np.prod(1 - Pij, axis=1)                  # (nA,)
        Pj  = 1 - Pno

        return dict(zip([a['track_id'] for a in atks], Pj.tolist()))
