"""Exercise the O–O cutoff and changing H membership in a small periodic cell."""
import json
from predict_water import HERE, np, predict

cell=np.eye(3)*16.
species=np.tile(["O","H","H"],3)
base=np.array([[4.,5.,5.],[4.97,5.,5.],[3.75,5.94,5.],
               [6.9,5.,5.],[7.87,5.,5.],[6.65,5.94,5.],
               [4.,8.,5.],[4.97,8.,5.],[3.75,8.94,5.]])
bond=np.load(HERE/"bond_axis_h96_fit.npz")
site=np.load(HERE/"site_axis_96_48_64.npz")


def check(name):
    mid=base.copy()
    direction=np.zeros_like(mid)
    if name=="OH_shared":
        mid[1,0]=mid[0,0]+1.48
        direction[1,0]=1.
    else:
        mid[3:6,0]+=4.4-(mid[3,0]-mid[0,0])
        direction[3:6,0]=1.
    e,f=predict(species,mid,cell,bond,site)
    derivative=-float(np.sum(f*direction))
    result={}
    for step in (0.001,0.0001,0.00001):
        ep,plus=predict(species,mid+step*direction,cell,bond,site)
        em,minus=predict(species,mid-step*direction,cell,bond,site)
        result[str(step)]=dict(force_change_eV_A=float(np.max(abs(plus-minus))),
            center_minus_mean_energy_eV=float(e-(ep+em)/2),
            directional_derivative_error_eV_A=float((ep-em)/(2*step)-derivative))
    return result


if __name__=="__main__":
    print(json.dumps({tag:check(tag) for tag in ("OH_shared","OO_cutoff")},indent=2))
