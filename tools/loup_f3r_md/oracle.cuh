#pragma once
// Host energy only. Share the checkpoint layout, real CG convention and Gate 1
// core, but not the CUDA forward, its derivatives or its intermediate state.
#include "loup_f3r/plan.hpp"
#include <numeric>

namespace f3r::reference {
using Vec = std::vector<double>;
using detail::components;

// Real Racah harmonics from unnormalized associated Legendre polynomials
// (DLMF 14.10, 14.30). Carry sin(theta)^m in (x+iy)^m instead of dividing
// by sin(theta) near a pole. The real basis removes the Condon-Shortley sign.
inline void angular(double x, double y, double z, int degree, double* Y) {
    static const auto scale = [] {
        std::array<double,81> norm{};
        for (int l=0; l<=8; ++l) for (int m=0; m<=l; ++m)
            norm[l*(l+1)+m] = m ? std::sqrt(2*detail::fact(l-m)/detail::fact(l+m)) : 1.;
        return norm;
    }();
    std::complex<double> phase(1.,0.);
    for (int m=0; m<=degree; ++m) {
        if (m) phase *= std::complex<double>(x,y)*double(2*m-1);
        double p=1., prev=0.;
        for (int l=m; l<=degree; ++l) {
            int q=l*(l+1);
            double v=scale[q+m]*p;
            Y[q+m]=phase.real()*v;
            if (m) Y[q-m]=phase.imag()*v;
            double next=((2*l+1)*z*p-(l+m)*prev)/(l+1-m);
            prev=p; p=next;
        }
    }
}

struct Bond {
    double Y[81], phi[4], envelope;
    int first;
    bool axial;

    double radial(const double* controls, int stride) const {
        const double* u=controls+first*stride;
        return phi[0]*u[0]+phi[1]*u[stride]+phi[2]*u[2*stride]+phi[3]*u[3*stride];
    }
    void spline(double t) {
        // Evaluate the cardinal cubic B-spline at each control's distance
        // from the query (de Boor, A Practical Guide to Splines).
        double point=21*t;
        first=std::min(20,int(point));
        for (int j=0; j<4; ++j) {
            double d=std::abs(point-(first+j-1));
            double u=2.-d;
            phi[j]=d>=1. ? u*u*u/6. : 2./3.-d*d*(1.-d/2.);
        }
        double u=1.-t;
        envelope=u*u*u*(1.+3.*t+6.*t*t);
    }
};

inline double sigmoid(double x) { return 1./(1.+std::exp(-x)); }

// Add x W to y, with W row-major. Use the same primitive for concatenated
// features by advancing W, without materializing the concatenation.
inline void linear(double* y, const double* x, const double* W, int rows, int cols) {
    for (int i=0; i<rows; ++i, W+=cols)
        for (int j=0; j<cols; ++j) y[j]+=x[i]*W[j];
}

inline void product(double* dst, const double* left, const double* right,
                    const double* coeff, int K) {
    const auto& cg=detail::product();
    for (int q=0; q<components; ++q, dst+=K) {
        std::fill_n(dst,K,0.);
        for (int j=cg.row[q]; j<cg.row[q+1]; ++j) {
            const auto& t=cg.terms[j];
            for (int k=0; k<K; ++k)
                dst[k]+=t.value*left[t.a*K+k]*right[t.b*K+k]*coeff[t.path*K+k];
        }
    }
}

struct Forward {
    const Weights& model;
    Graph g;
    int axial_m;
    bool collapse_joint;
    detail::Plan plan;
    const detail::Shape& s;
    const double* w;
    const int K, D, active;
    std::vector<Bond> bonds;
    Vec chemical, anchor, state, sender;
    // Per-atom scratch, reused by all six blocks and all edges.
    Vec A, B, Q, U, V, mix, gate, coord, factor, dynamic, masked;

    Forward(const Weights& model, Graph graph, int axial_m, bool collapse_joint)
        : model(model), g(graph), axial_m(axial_m), collapse_joint(collapse_joint),
          plan(model.config), s(plan.s),
          w(model.theta.data()), K(s.K), D(components*K), active(s.mode==2 ? K : D),
          bonds(g.edges), chemical(size_t(g.n)*s.C), anchor(size_t(g.n)*s.W),
          sender(s.mode==1 ? 0 : size_t(g.n)*active), A(D), B(D), Q(D), U(D), V(D),
          mix(s.W), gate(s.H), coord(K), factor(K), dynamic(K), masked(axial_m<4 ? D : 0) {
        detail::require(model.theta.size()==size_t(plan.count),"F3R oracle shape mismatch");
    }
    int head(int i) const { return g.heads ? g.heads[g.frame ? g.frame[i] : 0] : g.head; }
    double embedding(int i, int h) const { return chemical[size_t(i)*s.C+h%s.C]; }

    double density() {
        const auto& cfg=model.config;
        double energy=0.;
        for (int i=0; i<g.n; ++i) {
            energy+=cfg.e0[head(i)*s.S+g.species[i]];
            for (int c=0; c<s.C; ++c)
                chemical[size_t(i)*s.C+c]=w[s.element+g.species[i]*s.C+c]+w[s.method+head(i)*s.C+c];
        }
        int H=s.channel[5];
        for (int i=0; i<g.n; ++i) {
            double* a=anchor.data()+size_t(i)*s.W;
            std::copy_n(chemical.data()+size_t(i)*s.C,s.C,a);
            for (int e=g.row[i]; e<g.row[i+1]; ++e) {
                int j=g.col[e];
                double d[3];
                for (int t=0; t<3; ++t)
                    d[t]=g.xyz[3*j+t]-g.xyz[3*i+t]+(g.image ? g.image[3*e+t] : 0.);
                double r=std::hypot(d[0],d[1],d[2]);
                auto& b=bonds[e];
                if (r>=s.rc) { b.first=-1; continue; }
                const auto pair=loup_f_g1::make_zbl_pair(cfg.species[g.species[i]],cfg.species[g.species[j]],2);
                double core, slope;
                loup_f_g1::eval_shifted_zbl(pair,r,core,slope);
                energy+=core; // already half weighted for the directed CSR
                b.axial=d[0]==0. && d[1]==0.;
                angular(d[0]/r,d[1]/r,d[2]/r,s.mode>=3 ? 8 : 4,b.Y);
                b.spline(r/s.rc);
                for (int l=0; l<5; ++l) for (int c=0; c<s.w[l]; ++c) {
                    int h=s.channel[l]+c;
                    double order=(1.+embedding(i,h)*w[s.order+h])*(1.+embedding(j,h)*w[s.order+H+h]);
                    double radial=.25*b.envelope*order*b.radial(w+s.radial+h,H);
                    for (int m=0; m<=2*l; ++m) a[s.offset(l,m)+c]+=radial*b.Y[l*l+m];
                }
            }
            // Oriented volume in the real l=1 basis (y,z,x), a cyclic
            // permutation of Cartesian coordinates. Its sign flips on inversion.
            const double *u=a+s.offset(1,0), *v=a+s.offset(1,1), *z=a+s.offset(1,2);
            double det=u[0]*(v[1]*z[2]-v[2]*z[1])+u[1]*(v[2]*z[0]-v[0]*z[2])+u[2]*(v[0]*z[1]-v[1]*z[0]);
            double chi=det/std::hypot(1.,det);
            for (int l=0; l<5; ++l) for (int m=0; m<=2*l; ++m)
                for (int k=0; k<K; ++k) a[s.offset(l+5,m)+k]=chi*a[s.offset(l,m)+k%s.w[l]];
        }
        state=anchor;
        return energy;
    }

    void project(double* dst, const double* x, const int* offsets, int count) const {
        for (int q=0; q<count; ++q, dst+=K) {
            int l=detail::sector(q), m=q-detail::center(l)+l%5;
            std::fill_n(dst,K,0.);
            linear(dst,x+s.offset(l,m),w+offsets[l],s.w[l],K);
        }
    }

    double local(int i, const detail::Local& layer) {
        double* x=state.data()+size_t(i)*s.W;
        const double* a=anchor.data()+size_t(i)*s.W;
        project(A.data(),x,layer.left,components);
        project(B.data(),x,layer.right,components);
        product(Q.data(),A.data(),B.data(),w+layer.quad,K);
        product(U.data(),Q.data(),A.data(),w+layer.cubic,K);
        product(V.data(),U.data(),B.data(),w+layer.quartic,K);
        std::fill(gate.begin(),gate.end(),0.);
        linear(gate.data(),x,w+layer.gate,s.w[0],s.H);
        double energy=0.;
        for (int l=0; l<10; ++l) {
            int cols=s.w[l], degree=l%5;
            for (int m=0; m<=2*degree; ++m) {
                int at=s.offset(l,m), p=(detail::center(l)-degree+m)*K;
                double* dst=mix.data()+at;
                std::fill_n(dst,cols,0.);
                const double* mat=w+layer.mix[l];
                linear(dst,x+at,mat,cols,cols); mat+=cols*cols;
                if (l<5) { linear(dst,a+at,mat,cols,cols); mat+=cols*cols; }
                linear(dst,Q.data()+p,mat,K,cols);
                linear(dst,U.data()+p,mat+K*cols,K,cols);
                linear(dst,V.data()+p,mat+2*K*cols,K,cols);
            }
            for (int c=0; c<cols; ++c) {
                int h=s.channel[l]+c;
                double norm=1.;
                for (int m=0; m<=2*degree; ++m) {
                    double v=mix[s.offset(l,m)+c]; norm+=v*v;
                }
                double gain=sigmoid(gate[h])/std::sqrt(norm);
                double sq=0.;
                for (int m=0; m<=2*degree; ++m) {
                    int at=s.offset(l,m)+c;
                    x[at]+=gain*mix[at];
                    if (layer.energy>=0 && l) sq+=x[at]*x[at];
                }
                if (layer.energy>=0) {
                    double invariant=l ? sq/(std::sqrt(1.+sq)+1.) : x[c];
                    energy+=w[layer.energy+head(i)*s.H+h]*invariant;
                }
            }
        }
        return energy;
    }

    // Bond-conditioned joint operands: apply I + Y_l Y_l^T independently
    // to both endpoints, preserving the two scalar irreps unchanged.
    void align(double* dst, const double* src, const Bond& b) {
        for (int l=0; l<10; ++l) {
            int degree=l%5, first=detail::center(l)-degree;
            if (!degree) {
                std::copy_n(src+first*K,K,dst+first*K);
                continue;
            }
            const double* y=b.Y+degree*degree;
            std::fill(factor.begin(),factor.end(),0.);
            for (int m=0; m<=2*degree; ++m) for (int k=0; k<K; ++k)
                factor[k]+=y[m]*src[(first+m)*K+k];
            for (int m=0; m<=2*degree; ++m) for (int k=0; k<K; ++k) {
                int p=(first+m)*K+k;
                dst[p]=src[p]+y[m]*factor[k];
            }
        }
    }

    void message(const detail::Edge& edge, const Bond& b, const double* src) {
        if (s.mode==2) {
            for (int k=0; k<K; ++k) Q[k]=src[k]*w[edge.stat+k];
            return;
        }
        // A sender projection only mixes channels within one m. Thus masking
        // its rows here removes high |m| before *all* inter-site couplings,
        // including the joint product, without touching the receiver.
        if (axial_m<4 && b.axial) {
            for (int q=0; q<components; ++q) {
                int m=q-detail::center(detail::sector(q));
                if (std::abs(m)<=axial_m) std::copy_n(src+q*K,K,masked.data()+q*K);
            }
            src=masked.data();
        }
        if (edge.joint<0) std::fill(Q.begin(),Q.end(),0.);
        else if (collapse_joint) product(Q.data(),A.data(),src,w+edge.joint,K);
        else {
            align(V.data(),A.data(),b);
            align(B.data(),src,b);
            product(Q.data(),V.data(),B.data(),w+edge.joint,K);
        }
        if (edge.dynamic>=0) for (int k=0; k<K; ++k) {
            double gate_arg=A[k]+2.*src[k];
            for (int q=1; q<=3; ++q) gate_arg+=b.Y[q]*(A[q*K+k]-src[q*K+k]);
            dynamic[k]=std::tanh(gate_arg);
        }
        const auto& cg=detail::transport();
        for (int q=0; q<components; ++q) for (int j=cg.row[q]; j<cg.row[q+1]; ++j) {
            const auto& t=cg.terms[j];
            double y=b.Y[t.b]*t.value;
            for (int k=0; k<K; ++k) {
                int p=t.path*K+k;
                double coeff=w[edge.stat+p];
                if (edge.dynamic>=0) coeff+=dynamic[k]*w[edge.dynamic+p];
                Q[q*K+k]+=y*src[t.a*K+k]*coeff;
            }
        }
    }

    void communicate(const detail::Edge& edge) {
        // Snapshot all senders before the first in-place receiver update.
        for (int j=0; j<g.n; ++j)
            project(sender.data()+size_t(j)*active,state.data()+size_t(j)*s.W,edge.sender,active/K);
        for (int i=0; i<g.n; ++i) {
            double* x=state.data()+size_t(i)*s.W;
            if (edge.joint>=0 || edge.dynamic>=0)
                project(A.data(),x,edge.receiver,edge.joint>=0 ? components : 4);
            std::fill_n(U.data(),active,0.);
            std::fill(coord.begin(),coord.end(),0.);
            for (int e=g.row[i]; e<g.row[i+1]; ++e) {
                const auto& b=bonds[e];
                if (b.first<0) continue;
                int j=g.col[e];
                message(edge,b,sender.data()+size_t(j)*active);
                for (int k=0; k<K; ++k) {
                    double score=w[edge.attention+k]*embedding(i,k)+w[edge.attention+K+k]*embedding(j,k);
                    double weight=b.envelope*sigmoid(score);
                    coord[k]+=weight;
                    factor[k]=weight*b.radial(w+edge.radial+k,K);
                }
                for (int p=0; p<active; p+=K) for (int k=0; k<K; ++k) U[p+k]+=factor[k]*Q[p+k];
            }
            double log_coord=std::log1p(std::accumulate(coord.begin(),coord.end(),0.)/K);
            for (int c=0; c<s.w[0]; ++c) x[c]+=w[edge.coord+c]*log_coord;
            for (int k=0; k<K; ++k) factor[k]=1./std::sqrt(1.+coord[k]);
            for (int q=0; q<active/K; ++q) {
                int l=detail::sector(q), m=q-detail::center(l)+l%5;
                for (int k=0; k<K; ++k) {
                    V[k]=.25*U[q*K+k];
                    V[K+k]=factor[k]*U[q*K+k];
                }
                linear(x+s.offset(l,m),V.data(),w+edge.out[l],2*K,s.w[l]);
            }
        }
    }

    double energy() {
        double total=density();
        int stage=0;
        for (int t=0; t<6; ++t) {
            for (int i=0; i<g.n; ++i) total+=local(i,plan.local[t]);
            if (s.mode!=1 && (t==1 || t==3 || t==4)) communicate(plan.edge[stage++]);
        }
        return total;
    }
};
} // namespace f3r::reference

namespace f3r {
// All Graph pointers must be host pointers. For disjoint graphs return the sum
// over frames. A lower axial_m is a z-axis bridge control, not a model variant.
// collapse_joint removes the two bond projectors, allowing the receiver to
// factor out of the neighbor sum. It does not alter dynamic transport.
inline double oracle(const Weights& model, Graph graph, int axial_m, bool collapse_joint=false) {
    return reference::Forward(model,graph,axial_m,collapse_joint).energy();
}
inline double oracle(const Weights& model, Graph graph) { return oracle(model,graph,4); }
} // namespace f3r
