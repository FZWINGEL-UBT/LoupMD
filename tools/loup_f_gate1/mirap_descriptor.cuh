#pragma once
// MIRAP-S/M: Wu et al., https://arxiv.org/abs/2612.16718, S7-S11 and Table S2.
// Independent native implementation. Channel order matches mushroomfire/mirap
// v1.0.0 (5ac35b3557), mirap/{harmonics,coupling,readout}.py. The fitting
// kernel owns the frozen S12 affine and its transpose, not this raw readout.
// Included inside loup_f_g1. No geometry, workspace or table upload needed.
namespace mirap {
namespace readout {
// Shared descriptor layout. The angular fields are [mixed | probes]; each
// degree is harmonic-major. Cubics are separated by 211 and Gram diagonals.
template<bool Medium> struct Shape {
    static constexpr int w0=Medium?24:16, w1=Medium?12:8, w2=Medium?10:6, w3=Medium?8:4, w4=Medium?6:0;
    static constexpr int k=Medium?4:2, h=k/2;
    static constexpr int v=0, q=3*w1, o=q+5*w2, u=o+7*w3, mixed=u+9*w4;
    static constexpr int pv=mixed, pq=pv+3*k, po=pq+5*k, pu=po+7*h, fields=pu+(Medium?9*h:0);
    static constexpr int m1=0, m2=w1*w1, m3=m2+w2*w2, m4=m3+w3*w3;
    static constexpr int v1=m4+w4*w4, v2=v1+w1*k, v3=v2+w2*k, v4=v3+w3*h;
    static constexpr int g1=w0, g2=g1+w1*(w1+1)/2, bis=g2+w2*(w2+1)/2;
    static constexpr int probe_rows=Medium?162:16, rows=probe_rows+w2*2+w3*2+w4;
    static constexpr int pair=bis+probe_rows, diag=pair+k*k, same=diag+w3+w4;
    static constexpr int outputs=same+rows-probe_rows+2, inputs=w0+mixed+2;
    static_assert(outputs==Tier<Medium>::dim && inputs==Tier<Medium>::env);
    static_assert(v4+w4*h==(Medium ? 460 : 148));
    __host__ __device__ static constexpr int feature(int row) {
        return row<probe_rows ? bis+row : same+row-probe_rows;
    }
};
constexpr double sqrt2=1.4142135623730950488, sqrt3=1.7320508075688772935;

// Unit-Frobenius real Gaunt tensors; m=-l..l, no Condon-Shortley phase.
// These numbers follow by expanding the Schmidt polynomials and integrating
// monomials: <x^a y^b z^c>=(a-1)!!(b-1)!!(c-1)!!/(a+b+c+1)!! for even
// powers, zero otherwise. Choose the first nonzero coefficient positive for
// each ORDERED triple. Thus G211 is *minus* the cyclic permutation of G112.
struct Gaunt { int x,y,z; double value; };
constexpr Gaunt g112[]={
    {0,0,2,0.18257418583505536}, {0,0,4,0.31622776601683794}, {0,1,1,-0.31622776601683794},
    {0,2,0,-0.31622776601683794}, {1,0,1,-0.31622776601683794}, {1,1,2,-0.36514837167011072},
    {1,2,3,-0.31622776601683794}, {2,0,0,-0.31622776601683794}, {2,1,3,-0.31622776601683794},
    {2,2,2,0.18257418583505536}, {2,2,4,-0.31622776601683794},
};
constexpr Gaunt g123[]={
    {0,0,4,0.069006555934235422}, {0,0,6,0.26726124191242440}, {0,1,3,0.16903085094570330},
    {0,1,5,0.21821789023599236}, {0,2,2,-0.23904572186687872}, {0,3,1,-0.21821789023599236},
    {0,4,0,-0.26726124191242440}, {0,4,2,-0.069006555934235422}, {1,0,1,-0.21821789023599236},
    {1,1,2,-0.27602622373694169}, {1,2,3,-0.29277002188455997}, {1,3,4,-0.27602622373694169},
    {1,4,5,-0.21821789023599236}, {2,0,0,-0.26726124191242440}, {2,0,2,0.069006555934235422},
    {2,1,1,-0.21821789023599236}, {2,2,4,-0.23904572186687872}, {2,3,3,0.16903085094570330},
    {2,3,5,-0.21821789023599236}, {2,4,4,0.069006555934235422}, {2,4,6,-0.26726124191242440},
};
constexpr Gaunt g222[]={
    {0,0,2,0.23904572186687872}, {0,1,3,-0.20701966780270625}, {0,2,0,0.23904572186687872},
    {0,3,1,-0.20701966780270625}, {1,0,3,-0.20701966780270625}, {1,1,2,-0.11952286093343936},
    {1,1,4,0.20701966780270625}, {1,2,1,-0.11952286093343936}, {1,3,0,-0.20701966780270625},
    {1,4,1,0.20701966780270625}, {2,0,0,0.23904572186687872}, {2,1,1,-0.11952286093343936},
    {2,2,2,-0.23904572186687872}, {2,3,3,-0.11952286093343936}, {2,4,4,0.23904572186687872},
    {3,0,1,-0.20701966780270625}, {3,1,0,-0.20701966780270625}, {3,2,3,-0.11952286093343936},
    {3,3,2,-0.11952286093343936}, {3,3,4,-0.20701966780270625}, {3,4,3,-0.20701966780270625},
    {4,1,1,0.20701966780270625}, {4,2,4,0.23904572186687872}, {4,3,3,-0.20701966780270625},
    {4,4,2,0.23904572186687872},
};
constexpr Gaunt g233[]={
    {0,0,4,0.10910894511799618}, {0,1,3,0.21821789023599236}, {0,2,4,-0.16903085094570330},
    {0,2,6,-0.10910894511799618}, {0,3,1,0.21821789023599236}, {0,4,0,0.10910894511799618},
    {0,4,2,-0.16903085094570330}, {0,6,2,-0.10910894511799618}, {1,0,5,-0.17251638983558856},
    {1,1,4,-0.13363062095621220}, {1,1,6,0.17251638983558856}, {1,2,3,-0.069006555934235422},
    {1,2,5,0.13363062095621220}, {1,3,2,-0.069006555934235422}, {1,4,1,-0.13363062095621220},
    {1,5,0,-0.17251638983558856}, {1,5,2,0.13363062095621220}, {1,6,1,0.17251638983558856},
    {2,0,0,0.24397501823713330}, {2,2,2,-0.14638501094227999}, {2,3,3,-0.19518001458970666},
    {2,4,4,-0.14638501094227999}, {2,6,6,0.24397501823713330}, {3,0,1,-0.17251638983558856},
    {3,1,0,-0.17251638983558856}, {3,1,2,-0.13363062095621220}, {3,2,1,-0.13363062095621220},
    {3,3,4,-0.069006555934235422}, {3,4,3,-0.069006555934235422}, {3,4,5,-0.13363062095621220},
    {3,5,4,-0.13363062095621220}, {3,5,6,-0.17251638983558856}, {3,6,5,-0.17251638983558856},
    {4,0,2,0.10910894511799618}, {4,2,0,0.10910894511799618}, {4,2,2,0.16903085094570330},
    {4,3,5,0.21821789023599236}, {4,4,4,-0.16903085094570330}, {4,4,6,0.10910894511799618},
    {4,5,3,0.21821789023599236}, {4,6,4,0.10910894511799618},
};

constexpr Gaunt g134[]={
    {0,0,6,0.044543540318737397}, {0,0,8,0.23570226039551584}, {0,1,5,0.077151674981045956},
    {0,1,7,0.20412414523193151}, {0,2,4,0.15430334996209191}, {0,2,6,0.17251638983558856},
    {0,3,3,-0.19920476822239894}, {0,4,2,-0.17251638983558856}, {0,5,1,-0.20412414523193151},
    {0,5,3,-0.077151674981045956}, {0,6,0,-0.23570226039551584}, {0,6,2,-0.044543540318737397},
    {1,0,1,-0.16666666666666666}, {1,1,2,-0.21821789023599236}, {1,2,3,-0.24397501823713330},
    {1,3,4,-0.25197631533948484}, {1,4,5,-0.24397501823713330}, {1,5,6,-0.21821789023599236},
    {1,6,7,-0.16666666666666666}, {2,0,0,-0.23570226039551584}, {2,0,2,0.044543540318737397},
    {2,1,1,-0.20412414523193151}, {2,1,3,0.077151674981045956}, {2,2,2,-0.17251638983558856},
    {2,3,5,-0.19920476822239894}, {2,4,4,0.15430334996209191}, {2,4,6,-0.17251638983558856},
    {2,5,5,0.077151674981045956}, {2,5,7,-0.20412414523193151}, {2,6,6,0.044543540318737397},
    {2,6,8,-0.23570226039551584},
};
constexpr Gaunt g224[]={
    {0,0,4,0.039840953644479787}, {0,0,8,-0.23570226039551584}, {0,1,5,-0.062994078834871209},
    {0,1,7,-0.16666666666666666}, {0,2,2,0.15430334996209191}, {0,3,1,0.16666666666666666},
    {0,3,3,-0.062994078834871209}, {0,4,0,0.23570226039551584}, {1,0,5,-0.062994078834871209},
    {1,0,7,-0.16666666666666666}, {1,1,4,-0.15936381457791915}, {1,1,6,-0.17817416127494959},
    {1,2,3,0.21821789023599236}, {1,3,2,0.17817416127494959}, {1,4,1,0.16666666666666666},
    {1,4,3,0.062994078834871209}, {2,0,2,0.15430334996209191}, {2,1,3,0.21821789023599236},
    {2,2,4,0.23904572186687872}, {2,3,5,0.21821789023599236}, {2,4,6,0.15430334996209191},
    {3,0,1,0.16666666666666666}, {3,0,3,-0.062994078834871209}, {3,1,2,0.17817416127494959},
    {3,2,5,0.21821789023599236}, {3,3,4,-0.15936381457791915}, {3,3,6,0.17817416127494959},
    {3,4,5,-0.062994078834871209}, {3,4,7,0.16666666666666666}, {4,0,0,0.23570226039551584},
    {4,1,1,0.16666666666666666}, {4,1,3,0.062994078834871209}, {4,2,6,0.15430334996209191},
    {4,3,5,-0.062994078834871209}, {4,3,7,0.16666666666666666}, {4,4,4,0.039840953644479787},
    {4,4,8,0.23570226039551584},
};
constexpr Gaunt g244[]={
    {0,0,6,0.077849894416152296}, {0,1,5,0.11677484162422844}, {0,2,4,0.19738550848793068},
    {0,2,8,-0.077849894416152296}, {0,3,5,-0.14712247158412492}, {0,3,7,-0.11677484162422844},
    {0,4,2,0.19738550848793068}, {0,5,1,0.11677484162422844}, {0,5,3,-0.14712247158412492},
    {0,6,0,0.077849894416152296}, {0,7,3,-0.11677484162422844}, {0,8,2,-0.077849894416152296},
    {1,0,7,-0.14564381625088382}, {1,1,6,-0.13762047064079508}, {1,1,8,0.14564381625088382},
    {1,2,5,-0.093628167589853886}, {1,2,7,0.13762047064079508}, {1,3,4,-0.046524210519923545},
    {1,3,6,0.093628167589853886}, {1,4,3,-0.046524210519923545}, {1,5,2,-0.093628167589853886},
    {1,6,1,-0.13762047064079508}, {1,6,3,0.093628167589853886}, {1,7,0,-0.14564381625088382},
    {1,7,2,0.13762047064079508}, {1,8,1,0.14564381625088382}, {2,0,0,0.23783535600422526},
    {2,1,1,0.059458839001056314}, {2,2,2,-0.067952958858350079}, {2,3,3,-0.14440003757399389},
    {2,4,4,-0.16988239714587519}, {2,5,5,-0.14440003757399389}, {2,6,6,-0.067952958858350079},
    {2,7,7,0.059458839001056314}, {2,8,8,0.23783535600422526}, {3,0,1,-0.14564381625088382},
    {3,1,0,-0.14564381625088382}, {3,1,2,-0.13762047064079508}, {3,2,1,-0.13762047064079508},
    {3,2,3,-0.093628167589853886}, {3,3,2,-0.093628167589853886}, {3,4,5,-0.046524210519923545},
    {3,5,4,-0.046524210519923545}, {3,5,6,-0.093628167589853886}, {3,6,5,-0.093628167589853886},
    {3,6,7,-0.13762047064079508}, {3,7,6,-0.13762047064079508}, {3,7,8,-0.14564381625088382},
    {3,8,7,-0.14564381625088382}, {4,0,2,0.077849894416152296}, {4,1,3,0.11677484162422844},
    {4,2,0,0.077849894416152296}, {4,3,1,0.11677484162422844}, {4,3,3,0.14712247158412492},
    {4,4,6,0.19738550848793068}, {4,5,5,-0.14712247158412492}, {4,5,7,0.11677484162422844},
    {4,6,4,0.19738550848793068}, {4,6,8,0.077849894416152296}, {4,7,5,0.11677484162422844},
    {4,8,6,0.077849894416152296},
};
constexpr Gaunt g334[]={
    {0,0,4,0.080582296402538028}, {0,1,5,-0.10403129732205987}, {0,2,6,0.13957263155977062},
    {0,2,8,0.12309149097933274}, {0,3,1,-0.21320071635561044}, {0,4,0,-0.12309149097933274},
    {0,4,2,0.13957263155977062}, {0,5,3,-0.10403129732205987}, {1,0,5,-0.10403129732205987},
    {1,1,4,-0.18802535827258873}, {1,1,8,-0.15891043154093204}, {1,2,5,0.10744306187005070},
    {1,2,7,-0.071066905451870152}, {1,3,2,-0.046524210519923545}, {1,4,1,0.071066905451870152},
    {1,4,3,0.10744306187005070}, {1,5,0,0.15891043154093204}, {1,6,3,0.10403129732205987},
    {2,0,6,0.13957263155977062}, {2,0,8,0.12309149097933274}, {2,1,5,0.10744306187005070},
    {2,1,7,-0.071066905451870152}, {2,2,4,0.026860765467512676}, {2,2,6,-0.12012499502607453},
    {2,3,3,0.10403129732205987}, {2,4,2,0.12012499502607453}, {2,5,1,0.071066905451870152},
    {2,5,3,-0.10744306187005070}, {2,6,0,-0.12309149097933274}, {2,6,2,-0.13957263155977062},
    {3,0,1,-0.21320071635561044}, {3,1,2,-0.046524210519923545}, {3,2,3,0.10403129732205987},
    {3,3,4,0.16116459280507606}, {3,4,5,0.10403129732205987}, {3,5,6,-0.046524210519923545},
    {3,6,7,-0.21320071635561044}, {4,0,0,-0.12309149097933274}, {4,0,2,0.13957263155977062},
    {4,1,1,0.071066905451870152}, {4,1,3,0.10744306187005070}, {4,2,2,0.12012499502607453},
    {4,3,5,0.10403129732205987}, {4,4,4,0.026860765467512676}, {4,4,6,0.12012499502607453},
    {4,5,5,0.10744306187005070}, {4,5,7,0.071066905451870152}, {4,6,6,0.13957263155977062},
    {4,6,8,-0.12309149097933274}, {5,0,3,-0.10403129732205987}, {5,1,0,0.15891043154093204},
    {5,2,1,0.071066905451870152}, {5,2,3,-0.10744306187005070}, {5,3,6,-0.046524210519923545},
    {5,4,5,0.10744306187005070}, {5,4,7,0.071066905451870152}, {5,5,4,-0.18802535827258873},
    {5,5,8,0.15891043154093204}, {5,6,5,-0.10403129732205987}, {6,1,3,0.10403129732205987},
    {6,2,0,-0.12309149097933274}, {6,2,2,-0.13957263155977062}, {6,3,7,-0.21320071635561044},
    {6,4,6,0.13957263155977062}, {6,4,8,-0.12309149097933274}, {6,5,5,-0.10403129732205987},
    {6,6,4,0.080582296402538028},
};
constexpr Gaunt g444[]={
    {0,0,4,0.10429770312912398}, {0,1,5,-0.11660837704690688}, {0,2,6,0.13222147133698628},
    {0,3,7,-0.11660837704690688}, {0,4,0,0.10429770312912398}, {0,5,1,-0.11660837704690688},
    {0,6,2,0.13222147133698628}, {0,7,3,-0.11660837704690688}, {1,0,5,-0.11660837704690688},
    {1,1,4,-0.15644655469368596}, {1,2,5,0.044073823778995422}, {1,3,6,0.044073823778995422},
    {1,3,8,0.11660837704690688}, {1,4,1,-0.15644655469368596}, {1,5,0,-0.11660837704690688},
    {1,5,2,0.044073823778995422}, {1,6,3,0.044073823778995422}, {1,8,3,0.11660837704690688},
    {2,0,6,0.13222147133698628}, {2,1,5,0.044073823778995422}, {2,2,4,-0.081948195315740269},
    {2,2,8,-0.13222147133698628}, {2,3,5,0.099950037468777314}, {2,3,7,-0.044073823778995422},
    {2,4,2,-0.081948195315740269}, {2,5,1,0.044073823778995422}, {2,5,3,0.099950037468777314},
    {2,6,0,0.13222147133698628}, {2,7,3,-0.044073823778995422}, {2,8,2,-0.13222147133698628},
    {3,0,7,-0.11660837704690688}, {3,1,6,0.044073823778995422}, {3,1,8,0.11660837704690688},
    {3,2,5,0.099950037468777314}, {3,2,7,-0.044073823778995422}, {3,3,4,0.067048523440151137},
    {3,3,6,-0.099950037468777314}, {3,4,3,0.067048523440151137}, {3,5,2,0.099950037468777314},
    {3,6,1,0.044073823778995422}, {3,6,3,-0.099950037468777314}, {3,7,0,-0.11660837704690688},
    {3,7,2,-0.044073823778995422}, {3,8,1,0.11660837704690688}, {4,0,0,0.10429770312912398},
    {4,1,1,-0.15644655469368596}, {4,2,2,-0.081948195315740269}, {4,3,3,0.067048523440151137},
    {4,4,4,0.13409704688030227}, {4,5,5,0.067048523440151137}, {4,6,6,-0.081948195315740269},
    {4,7,7,-0.15644655469368596}, {4,8,8,0.10429770312912398}, {5,0,1,-0.11660837704690688},
    {5,1,0,-0.11660837704690688}, {5,1,2,0.044073823778995422}, {5,2,1,0.044073823778995422},
    {5,2,3,0.099950037468777314}, {5,3,2,0.099950037468777314}, {5,4,5,0.067048523440151137},
    {5,5,4,0.067048523440151137}, {5,5,6,0.099950037468777314}, {5,6,5,0.099950037468777314},
    {5,6,7,0.044073823778995422}, {5,7,6,0.044073823778995422}, {5,7,8,-0.11660837704690688},
    {5,8,7,-0.11660837704690688}, {6,0,2,0.13222147133698628}, {6,1,3,0.044073823778995422},
    {6,2,0,0.13222147133698628}, {6,3,1,0.044073823778995422}, {6,3,3,-0.099950037468777314},
    {6,4,6,-0.081948195315740269}, {6,5,5,0.099950037468777314}, {6,5,7,0.044073823778995422},
    {6,6,4,-0.081948195315740269}, {6,6,8,0.13222147133698628}, {6,7,5,0.044073823778995422},
    {6,8,6,0.13222147133698628}, {7,0,3,-0.11660837704690688}, {7,2,3,-0.044073823778995422},
    {7,3,0,-0.11660837704690688}, {7,3,2,-0.044073823778995422}, {7,4,7,-0.15644655469368596},
    {7,5,6,0.044073823778995422}, {7,5,8,-0.11660837704690688}, {7,6,5,0.044073823778995422},
    {7,7,4,-0.15644655469368596}, {7,8,5,-0.11660837704690688}, {8,1,3,0.11660837704690688},
    {8,2,2,-0.13222147133698628}, {8,3,1,0.11660837704690688}, {8,4,8,0.10429770312912398},
    {8,5,7,-0.11660837704690688}, {8,6,6,0.13222147133698628}, {8,7,5,-0.11660837704690688},
    {8,8,4,0.10429770312912398},
};

// Compile the sparse cubic sums and their transpose. Equivalent monomials
// are merged before differentiation. Component and seed byte indices are
// relative to the mixed or probe block: even M's 393 outputs fit without
// inflating the per-term record. Each 32-row tile reads coalesced ops.
template<bool Back,class R,bool Medium> struct Plan {
    using S=Shape<Medium>;
    struct Op { unsigned char i,j,k,pad; R weight; };
    unsigned char count[Back ? S::fields : S::rows]{};
    static constexpr int mixed_terms=Medium ? 24 : 16, probe_terms=Medium ? 208 : 35;
    static constexpr int mixed_slots=((S::mixed+31)/32)*32*mixed_terms;
    // M forward tile maxima by row: 11,21,31,37,67,55,31.
    Op ops[Back ? mixed_slots+((S::fields-S::mixed+31)/32)*32*probe_terms
                : (Medium ? (11+21+31+37+67+55+31)*32 : 32*24+4*24)]{};
    __host__ __device__ static constexpr int index(int row,int step) {
        if constexpr (Back) {
            if(row<S::mixed)return (row/32*mixed_terms+step)*32+row%32;
            int j=row-S::mixed;
            return mixed_slots+(j/32*probe_terms+step)*32+j%32;
        } else if constexpr (Medium) {
            int tile=row/32;
            int base=tile==0 ? 0 : tile==1 ? 11 : tile==2 ? 32 : tile==3 ? 63
                                    : tile==4 ? 100 : tile==5 ? 167 : 222;
            return (base+step)*32+row%32;
        } else return row<32 ? step*32+row : 32*24+step*4+row-32;
    }
    constexpr void add(int row,int i,int j,int k,double w) {
        int step=count[row]++;
        int limit=Back ? (row<S::mixed ? mixed_terms : probe_terms) : 24;
        if constexpr (Medium && !Back) {
            constexpr int sizes[]={11,21,31,37,67,55,31};
            limit=sizes[row/32];
        }
        if(step>=limit)throw "Gaunt tile overflow";
        ops[index(row,step)]={static_cast<unsigned char>(i),static_cast<unsigned char>(j),
                              static_cast<unsigned char>(k),0,R(w)};
    }
    template<int N>
    constexpr void triple(int row,const Gaunt (&g)[N],int a,int b,int c,
                          int sa,int sb,int sc,double scale=1) {
        const int base=row<S::probe_rows ? S::mixed : 0;
        for(auto t:g) {
            int i=a+t.x*sa-base, j=b+t.y*sb-base, k=c+t.z*sc-base;
            if((a==b && i>j) || (b==c && j>k))continue;
            int perm=a==c ? (i==k ? 1 : (i==j || j==k ? 3 : 6))
                          : ((a==b && i!=j) || (b==c && j!=k) ? 2 : 1);
            double w=scale*perm*t.value;
            if constexpr (!Back)add(row,i,j,k,w);
            else {
                int seed=row-(base ? 0 : S::probe_rows);
                add(base+i,j,k,seed,w*(1+(i==j)+(i==k)));
                if(j!=i)add(base+j,i,k,seed,w*(1+(j==k)));
                if(k!=i && k!=j)add(base+k,i,j,seed,w);
            }
        }
    }
    // Row-major probe combinations, sorted only within equal degrees.
    // sqrt(6) first appears for M's three distinct probes of degree two.
    template<int N>
    constexpr void probes(int& row,const Gaunt (&g)[N],int x,int y,int z,int ka,int kb,int kc) {
        for(int a=0;a<ka;++a)for(int b=x==y ? a : 0;b<kb;++b)for(int c=y==z ? b : 0;c<kc;++c) {
            double scale=x==z ? (a==c ? 1 : (a==b || b==c ? sqrt3 : 2.4494897427831780982))
                               : ((x==y && a!=b) || (y==z && b!=c) ? sqrt2 : 1);
            triple(row++,g,x+a,y+b,z+c,ka,kb,kc,scale);
        }
    }
};

template<bool Back,class R,bool Medium>
constexpr Plan<Back,R,Medium> make_plan() {
    using S=Shape<Medium>;
    Plan<Back,R,Medium> t{};
    constexpr int k=S::k, h=S::h;
    int r=0;
    t.probes(r,g112,S::pv,S::pv,S::pq,k,k,k);
    t.probes(r,g123,S::pv,S::pq,S::po,k,k,h);
    if constexpr (Medium)t.probes(r,g134,S::pv,S::po,S::pu,k,h,h);
    t.probes(r,g222,S::pq,S::pq,S::pq,k,k,k);
    if constexpr (Medium)t.probes(r,g224,S::pq,S::pq,S::pu,k,k,h);
    t.probes(r,g233,S::pq,S::po,S::po,k,h,h);
    if constexpr (Medium) {
        t.probes(r,g244,S::pq,S::pu,S::pu,k,h,h);
        t.probes(r,g334,S::po,S::po,S::pu,h,h,h);
        t.probes(r,g444,S::pu,S::pu,S::pu,h,h,h);
    }
    if(r!=S::probe_rows)throw "wrong bispectrum dimension";
    for(int a=0;a<S::w2;++a)t.triple(r++,g222,S::q+a,S::q+a,S::q+a,S::w2,S::w2,S::w2);
    for(int a=0;a<S::w2;++a)t.triple(r++,g112,a,a,S::q+a,S::w1,S::w1,S::w2);
    for(int a=0;a<S::w3;++a)t.triple(r++,g123,a,S::q+a,S::o+a,S::w1,S::w2,S::w3);
    for(int a=0;a<S::w3;++a)t.triple(r++,g233,S::q+a,S::o+a,S::o+a,S::w2,S::w3,S::w3);
    for(int a=0;a<S::w4;++a)t.triple(r++,g134,a,S::o+a,S::u+a,S::w1,S::w3,S::w4);
    if(r!=S::rows)throw "wrong same-channel dimension";
    return t;
}
template<bool Back,class R,bool Medium>
static __device__ const Plan<Back,R,Medium> program=make_plan<Back,R,Medium>();

template<int Stride=1,bool Back,class T,class R,bool Medium>
__host__ __device__ __forceinline__ T contract(const Plan<Back,R,Medium>& table,int row,
                                              const T* z,const T* seed,int first=0) {
    using S=Shape<Medium>;
    bool probe=Back ? row>=S::mixed : row<S::probe_rows;
    if(probe)z+=S::mixed;
    if constexpr (Back)seed+=probe ? S::bis : S::same;
    else seed=z;
    T s(0);
    int end=table.count[row];
    #pragma unroll 2
    for(int j=first;j<end;j+=Stride) {
        auto op=table.ops[table.index(row,j)];
        s+=op.weight*(z[op.i]*z[op.j])*seed[op.k];
    }
    return s;
}

// 211 norm, ordered (degree-2 probe, degree-1 probe). In [y,z,x] order
// the coupling is a symmetric 3x3 matrix. Reverse emits one private slice
// per pair, reduced by each probe's owner together with its cubic adjoint.
template<bool Back,bool Medium,class T>
__host__ __device__ __forceinline__ void norm211(int pair,const T* z,T* q,T* adj) {
    using R=typename ScalarOf<T>::type;
    using S=Shape<Medium>;
    constexpr int k=S::k;
    constexpr R a=R(0.3162277660168379332), b=R(0.1825741858350553712);
    const T* u=z+S::pv+pair%k;
    const T* v=z+S::pq+pair/k;
    T xx=-b*v[2*k]-a*v[4*k], yy=R(2)*b*v[2*k], zz=-b*v[2*k]+a*v[4*k];
    T xy=a*v[k], xz=a*v[0], yz=a*v[3*k];
    T x=u[0], y=u[k], w=u[2*k];
    T p=xx*x+xy*y+xz*w, r=xy*x+yy*y+yz*w, s=xz*x+yz*y+zz*w;
    if constexpr (!Back)q[S::pair+pair]=p*p+r*r+s*s;
    else {
        T scale=R(2)*q[S::pair+pair];
        p*=scale; r*=scale; s*=scale;
        T* d=adj+8*pair;
        d[0]=xx*p+xy*r+xz*s;
        d[1]=xy*p+yy*r+yz*s;
        d[2]=xz*p+yz*r+zz*s;
        d[3]=a*(p*w+s*x);
        d[4]=a*(p*y+r*x);
        d[5]=b*(R(2)*r*y-p*x-s*w);
        d[6]=a*(r*w+s*y);
        d[7]=a*(s*w-p*x);
    }
}

template<int W>
__host__ __device__ constexpr int upper(int row,int col) {
    return row*W-row*(row+1)/2+col;
}

template<int M,int W,class T>
__host__ __device__ __forceinline__ T gram(const T* z,int k) {
    using R=typename ScalarOf<T>::type;
    int a=0;
    #pragma unroll
    for(int j=1;j<W;++j)a+=k>=upper<W>(j,j);
    int b=k-upper<W>(a,0);
    T s(0);
    #pragma unroll
    for(int m=0;m<M;++m)s+=z[m*W+a]*z[m*W+b];
    return a==b ? s : R(sqrt2)*s;
}

template<int W,class T>
__host__ __device__ __forceinline__ T gram_pull(const T* z,int k,const T* seed) {
    using R=typename ScalarOf<T>::type;
    int a=k%W;
    T s(0);
    #pragma unroll
    for(int b=0;b<W;++b) {
        int ij=a<b ? upper<W>(a,b) : upper<W>(b,a);
        s+=R(a==b ? 2 : sqrt2)*seed[ij]*z[k-a+b];
    }
    return s;
}

// A and X are row-major [m][channel]; all learned matrices are [in][out].
template<int M,int W,int P,class T,class R>
__device__ __forceinline__ void linear(int lane,const T* a,const R* w,T* z) {
    if(lane>=M*P)return;
    int m=lane/P, b=lane%P;
    T s(0);
    #pragma unroll
    for(int c=0;c<W;++c)s+=a[m*W+c]*w[c*P+b];
    if constexpr (P==W)s+=a[lane]; // residual A + A M, never an identity on probes
    z[lane]=s;
}

template<int Threads,int M,int W,int P,class T,class R>
__device__ __forceinline__ void pull_linear(int lane,const T* a,const R* w,T* da,const T* dz,R* gp) {
    if(lane<M*W) {
        int m=lane/W, c=lane%W;
        T s(0);
        #pragma unroll
        for(int b=0;b<P;++b)s+=dz[m*P+b]*w[c*P+b];
        if constexpr (P==W)da[lane]=s+dz[lane];
        else da[lane]+=s;
    }
    if constexpr (!std::is_same_v<T,R>) {
        if(gp)for(int j=lane;j<W*P;j+=Threads) {
            int c=j/P,b=j%P;
            T grad(0);
            #pragma unroll
            for(int m=0;m<M;++m)grad+=a[m*W+c]*dz[m*P+b];
            atomic_add_pgrad(gp+j,grad);
        }
    }
}

template<bool Medium,bool Back> constexpr int site_size=Shape<Medium>::fields+
    (Back ? Shape<Medium>::fields+Shape<Medium>::outputs+8*Shape<Medium>::k*Shape<Medium>::k+(Medium?64:0) : 0);

template<bool Medium>
__device__ __forceinline__ void sync_site() {
    if constexpr (Medium)__syncthreads();
    else __syncwarp();
}

template<int M,int W,class T>
__device__ __forceinline__ void diagonal(int lane,const T* z,T* q) {
    if(lane>=W)return;
    T d(0);
    #pragma unroll
    for(int m=0;m<M;++m) {
        T v=z[m*W+lane];
        d+=v*v;
    }
    q[lane]=d;
}

// One full warp per S atom, four cooperating warps per M atom. Replay S7
// only on reverse. A CTA never contains a partial site.
template<bool Back,class T,class R,bool Medium>
__global__ void descriptor_kernel(int n,const R* p,const T* A,T* dA,T* Q,R* gp) {
    using S=Shape<Medium>;
    constexpr int threads=Medium?128:32, k=S::k, h=S::h;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/threads, lane=threadIdx.x%threads;
    if(i>=n)return;
    extern __shared__ double mirap_site[];
    T* z=reinterpret_cast<T*>(mirap_site)+(threadIdx.x/threads)*site_size<Medium,Back>;
    const T* a=A+size_t(i)*S::inputs;
    T* q=Q+size_t(i)*S::outputs;
    const T* x=a+S::w0;
    linear<3,S::w1,S::w1>(lane,x,p,z);
    linear<5,S::w2,S::w2>(lane,x+S::q,p+S::m2,z+S::q);
    linear<7,S::w3,S::w3>(lane,x+S::o,p+S::m3,z+S::o);
    if constexpr (Medium)linear<9,S::w4,S::w4>(lane,x+S::u,p+S::m4,z+S::u);
    sync_site<Medium>();
    linear<3,S::w1,k>(lane,z,p+S::v1,z+S::pv);
    linear<5,S::w2,k>(lane,z+S::q,p+S::v2,z+S::pq);
    linear<7,S::w3,h>(lane,z+S::o,p+S::v3,z+S::po);
    if constexpr (Medium)linear<9,S::w4,h>(lane,z+S::u,p+S::v4,z+S::pu);
    const auto& table=program<Back,R,Medium>;
    if constexpr (!Back) {
        if(lane<S::w0)q[lane]=a[lane];
        if(lane<2)q[S::outputs-2+lane]=a[S::inputs-2+lane];
        for(int j=lane;j<S::g2-S::g1;j+=threads)q[S::g1+j]=gram<3,S::w1>(z,j);
        if(lane<S::bis-S::g2)q[S::g2+lane]=gram<5,S::w2>(z+S::q,lane);
        diagonal<7,S::w3>(lane,z+S::o,q+S::diag);
        if constexpr (Medium)diagonal<9,S::w4>(lane,z+S::u,q+S::diag+S::w3);
        sync_site<Medium>();
        if(lane<k*k)norm211<false,Medium,T>(lane,z,q,nullptr);
        for(int j=lane;j<S::rows;j+=threads)q[S::feature(j)]=contract(table,j,z,z);
    } else {
        T* dz=z+S::fields;
        T* seed=dz+S::fields;
        T* extra=seed+S::outputs;
        T* da=dA+size_t(i)*S::inputs;
        T* dx=da+S::w0;
        for(int j=lane;j<S::outputs;j+=threads)seed[j]=q[j];
        sync_site<Medium>();
        if(lane<k*k)norm211<true,Medium>(lane,z,seed,extra);
        if(lane<S::w0)da[lane]=seed[lane];
        if(lane<2)da[S::inputs-2+lane]=seed[S::outputs-2+lane];
        for(int j=lane;j<S::mixed;j+=threads) {
            T d=contract(table,j,z,seed);
            if(j<S::q)d+=gram_pull<S::w1>(z,j,seed+S::g1);
            else if(j<S::o)d+=gram_pull<S::w2>(z+S::q,j-S::q,seed+S::g2);
            else if(j<S::u)d+=R(2)*z[j]*seed[S::diag+(j-S::o)%S::w3];
            if constexpr (Medium) {
                if(j>=S::u)d+=R(2)*z[j]*seed[S::diag+S::w3+(j-S::u)%S::w4];
            }
            dz[j]=d;
        }
        // Split M's 64 long probe pullbacks (up to 208 terms) over the
        // whole CTA. Keep each pair of streams coalesced and sum once.
        constexpr int probes=S::fields-S::mixed;
        T* partial=extra+8*k*k;
        T part(0);
        if constexpr (Medium) {
            static_assert(2*probes==threads);
            part=contract<2>(table,S::mixed+lane%probes,z,seed,lane/probes);
            if(lane>=probes)partial[lane-probes]=part;
        }
        sync_site<Medium>();
        if(lane<probes) {
            int j=S::mixed+lane;
            T d;
            if constexpr (Medium)d=part+partial[lane];
            else d=contract(table,j,z,seed);
            if(lane<3*k) {
                int p0=8*(lane%k)+lane/k;
                T u=extra[p0];
                #pragma unroll
                for(int c=1;c<k;++c)u+=extra[p0+c*8*k];
                d+=u;
            } else if(lane<8*k) {
                int p0=8*k*(lane%k)+lane/k;
                T u=extra[p0];
                #pragma unroll
                for(int c=1;c<k;++c)u+=extra[p0+c*8];
                d+=u;
            }
            dz[j]=d;
        }
        sync_site<Medium>();
        pull_linear<threads,3,S::w1,k>(lane,z,p+S::v1,dz,dz+S::pv,gp ? gp+S::v1 : nullptr);
        pull_linear<threads,5,S::w2,k>(lane,z+S::q,p+S::v2,dz+S::q,dz+S::pq,gp ? gp+S::v2 : nullptr);
        pull_linear<threads,7,S::w3,h>(lane,z+S::o,p+S::v3,dz+S::o,dz+S::po,gp ? gp+S::v3 : nullptr);
        if constexpr (Medium)
            pull_linear<threads,9,S::w4,h>(lane,z+S::u,p+S::v4,dz+S::u,dz+S::pu,gp ? gp+S::v4 : nullptr);
        sync_site<Medium>();
        pull_linear<threads,3,S::w1,S::w1>(lane,x,p,dx,dz,gp);
        pull_linear<threads,5,S::w2,S::w2>(lane,x+S::q,p+S::m2,dx+S::q,dz+S::q,gp ? gp+S::m2 : nullptr);
        pull_linear<threads,7,S::w3,S::w3>(lane,x+S::o,p+S::m3,dx+S::o,dz+S::o,gp ? gp+S::m3 : nullptr);
        if constexpr (Medium)
            pull_linear<threads,9,S::w4,S::w4>(lane,x+S::u,p+S::m4,dx+S::u,dz+S::u,gp ? gp+S::m4 : nullptr);
    }
}
} // namespace readout

// p/gp at M1: all mixes, then all probes (148 coefficients S, 460 M).
// Back reads raw dQ in q, assigns dA and accumulates the mixed derivative.
template<bool Back,class T,class R,bool Medium=false>
inline void descriptor(int n,const R* p,const T* a,T* da,T* q,R* gp,cudaStream_t stream=nullptr) {
    constexpr int sites=Medium ? 1 : 4;
    constexpr size_t bytes=sites*readout::site_size<Medium,Back>*sizeof(T);
    if(n)readout::descriptor_kernel<Back,T,R,Medium><<<(n+sites-1)/sites,128,bytes,stream>>>(n,p,a,da,q,gp);
}
} // namespace mirap
