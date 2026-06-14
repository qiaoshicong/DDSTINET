from skimage.morphology import skeletonize, skeletonize_3d
import numpy as np
import torch


def cl_score(v, s):
    """
    Args:
        v_p([bool]): [predict image]
        v_l([bool]): [groud truth image]
    """
    return np.sum(v*s)/np.sum(s)

def clDice_m(v_p, v_l):
    v_p = v_p.squeeze(0).squeeze(0).cpu().numpy()
    v_l = v_l.squeeze(0).squeeze(0).cpu().numpy()
    if len(v_p.shape) == 2:
        tprec = cl_score(v_p, skeletonize(v_l))
        tsens = cl_score(v_l, skeletonize(v_p))
    elif len(v_p.shape) == 3:
        tprec = cl_score(v_p, skeletonize_3d(v_l))
        tsens = cl_score(v_l, skeletonize_3d(v_p))
    return 2 * tprec * tsens / (tprec + tsens)