"""The groups every headline result is broken down by."""
import numpy as np


def groups(p):
    r = p.rel_diff.fillna(np.inf)
    return {
        "all": np.ones(len(p), bool),
        "p<0.05": (p.p < 0.05).to_numpy(), "p<0.01": (p.p < 0.01).to_numpy(), "p<0.001": (p.p < 0.001).to_numpy(),
        "p>=0.05": (p.p >= 0.05).to_numpy(),
        "diff<10%": (r < 0.1).to_numpy(), "diff 10-25%": ((r >= 0.1) & (r < 0.25)).to_numpy(),
        "diff 25-50%": ((r >= 0.25) & (r < 0.5)).to_numpy(), "diff>=50%": (r >= 0.5).to_numpy(),
    }
