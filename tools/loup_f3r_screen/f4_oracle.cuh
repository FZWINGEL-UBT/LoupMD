// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include "f4_operator.cuh"
#include "../loup_f_gate1/facto_elements.hpp" // only the fixed R31 element data

namespace f4_oracle {
// Decode the flat V49 checkpoint independently. No production Plan or Layout.
struct Layout {
    int variant,s,heads,width,context;
    bool bridge,regression,transport;
    int emb=0,priorW,left,right,base,mode,wx,we,b1,wc,bc,wh,wy,b2,read1,read2,shift,qgain,total;
    Layout(int arm,int species,int methods):variant(arm),s(species),heads(methods) {
        bridge=arm!=1;regression=arm==3 || arm==4 || arm==6 || arm==8;
        transport=arm>=5 && arm<=7;
        width=!bridge?8:regression?32:36;context=!bridge?0:arm>=5?24:8;
        priorW=s*48;left=priorW+31*48;right=left+48*16;
        base=right+48*16;mode=base+24*width;wx=mode+16*24*width;
        we=wx+128*128;b1=we+48*128;wc=b1+heads*128;bc=wc+128*context;
        wh=bc+context;wy=wh+128*128;b2=wy+(bridge?128*128:0);
        read1=b2+128;read2=read1+heads*128;shift=read2+heads*128;
        qgain=shift+s*heads;total=qgain+(bridge?(arm==7?32:24):0);
    }
};
using Point=std::array<double,3>;
struct Direction {
    std::vector<double> displacement;
    std::array<double,9> strain{};
    explicit Direction(int n):displacement(3*n) {}
};
inline Point cross(const Point& a,const Point& b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
inline double product(const Point& a,const Point& b) {
    return std::inner_product(a.begin(),a.end(),b.begin(),0.);
}
// Liu et al., arXiv:2611.03276v2 Eq. (2): outer factor only. Bernstein
// representation avoids cancellation at either end (also for the derivative).
inline Scalar cutoff(Scalar r,double radius) {
    if (r.v>=radius) return 0;
    Scalar x=r/radius,t=1-x;
    Scalar powers[10]={1},tail[10]={1};
    for (int i=1;i<=9;++i) {powers[i]=x*powers[i-1];tail[i]=t*tail[i-1];}
    Scalar y=0;
    constexpr int choose[]={1,9,36,84,126,126};
    for (int i=0;i<6;++i) y+=choose[i]*powers[i]*tail[9-i];
    return y;
}
// Fixed MatGL prior, materialyzeai/matgl 12de876b2a4a557142bc07ffc9e9e95fe24d105b,
// layers/_zbl.py and utils/cutoff.py. Count each periodic pair only once.
inline Scalar core(int a,int b,Scalar r) {
    Scalar x=r*((std::pow(a,.23)+std::pow(b,.23))/(.8854*.5291772105638411));
    Scalar y=.18175*exponential(-3.19980*x)+.50986*exponential(-.94229*x)
            +.28022*exponential(-.40290*x)+.02817*exponential(-.20162*x);
    Scalar t=1-r/6;
    return (14.399645351950548*a*b)*y/r*t*t*t*(10-15*t+6*t*t);
}
// Reciprocal-space image bounds for each unordered atom pair, independent
// of CSR/Verlet order, including both directions of every self image.
template<class Frame> void geometry(Result& z,const Frame& f,const Direction& direction) {
    Point cell[3],inv[3];
    for (int k=0;k<3;++k) std::copy_n(f.cell+3*k,3,cell[k].begin());
    double volume=product(cell[0],cross(cell[1],cell[2]));
    if (!(std::abs(volume)>0)) throw std::runtime_error("singular fixture");
    for (int k=0;k<3;++k) {
        inv[k]=cross(cell[(k+1)%3],cell[(k+2)%3]);
        for (auto& x:inv[k]) x/=volume;
    }
    z.site.resize(f.n);
    for (int i=0;i<f.n;++i) for (int j=i;j<f.n;++j) {
        int lo[3],hi[3];
        Point d;
        for (int k=0;k<3;++k) d[k]=f.pos[3*j+k]-f.pos[3*i+k];
        for (int k=0;k<3;++k) {
            double c=-product(d,inv[k]),span=6*std::sqrt(product(inv[k],inv[k]));
            lo[k]=f.pbc[k]?int(std::ceil(c-span)):0;hi[k]=f.pbc[k]?int(std::floor(c+span)):0;
        }
        for (int a=lo[0];a<=hi[0];++a) for (int b=lo[1];b<=hi[1];++b) for (int c=lo[2];c<=hi[2];++c) {
            if (i==j && (a<0 || (!a && (b<0 || (!b && c<=0))))) continue;
            Vec u;
            for (int k=0;k<3;++k) u[k]={d[k]+a*cell[0][k]+b*cell[1][k]+c*cell[2][k],
                direction.displacement[3*j+k]-direction.displacement[3*i+k],0};
            for (int k=0;k<3;++k) for (int l=0;l<3;++l) u[k].w+=direction.strain[3*k+l]*u[l].v;
            Scalar r2=dot(u,u);
            if (r2.v>=36) continue;
            if (!(r2.v>0)) throw std::runtime_error("coincident sites");
            Scalar r=root(r2);
            z.core+=core(f.Z[i],f.Z[j],r);
            Star& p=z.site[i].edges;Star& q=z.site[j].edges;
            int m=int(p.size()),n=int(q.size())+(i==j);
            p.emplace_back();q.emplace_back();
            p[m].j=j;p[m].reverse=n;q[n].j=i;q[n].reverse=m;
            for (int k=0;k<3;++k) {p[m].n[k]=u[k]/r;q[n].n[k]=-u[k]/r;}
            p[m].r=q[n].r=r;
            p[m].chi=q[n].chi=cutoff(r,6);
            p[m].short_gate=q[n].short_gate=cutoff(r,4.2);
        }
    }
}
struct Element {
    double left[16]{},right[16]{};
    Element(int z,int sp,const Layout& d,const double* w) {
        double prior[31];
        if (!loup_f::facto::reconstructed_element(z,prior)) throw std::runtime_error("unknown element");
        for (int k=0;k<48;++k) {
            double x=w[d.emb+48*sp+k];
            for (int j=0;j<31;++j) x+=prior[j]*w[d.priorW+j*48+k];
            for (int j=0;j<16;++j) {
                left[j]+=x*w[d.left+k*16+j];right[j]+=x*w[d.right+k*16+j];
            }
        }
    }
};
// Uniform quintic cardinal basis by the Cox-de Boor recurrence. Contract
// only the six contributing spans of each ordered-pair mode, no GPU tables.
inline void radial(Bond& e,const Element& a,const Element& b,const Layout& d,const double* w) {
    Scalar t=e.r*(19./6);
    int start=std::min(18,int(t.v));
    Row<7> basis{};basis[5]=1;
    for (int degree=1;degree<=5;++degree) for (int j=5-degree;j<=5;++j) {
        Scalar x=t-start+5-j;
        basis[j]=(x*basis[j]+(degree+1-x)*basis[j+1])/degree;
    }
    Row<36> v{};
    for (int j=0;j<6;++j) {
        int offset=(start+j)*d.width;
        double coeff[36];
        std::copy_n(w+d.base+offset,d.width,coeff);
        for (int l=0;l<16;++l) {
            double factor=.25*a.left[l]*b.right[l];
            const double* mode=w+d.mode+l*24*d.width+offset;
            for (int k=0;k<d.width;++k) coeff[k]+=factor*mode[k];
        }
        for (int k=0;k<d.width;++k) v[k]+=basis[j]*coeff[k];
    }
    for (int k=0;k<8;++k) {
        e.raw[k]=e.chi*bounded(v[k]);
        if (d.bridge) {e.y[k]=bounded(v[8+k]);e.a[k]=bounded(v[16+k]);e.b[k]=bounded(v[24+k]);}
    }
    if (d.width==36) {
        for (int h=0;h<2;++h) e.weight[h]=e.chi*sigmoid(v[32+h]);
        e.query={bounded(v[34]),.25+.5*sigmoid(v[35])};
    } else e.weight={e.chi,e.chi};
}
inline void accumulate(Site& s) {
    for (const Bond& e:s.edges) {
        Mat q=quad(e.n);
        for (int k=0;k<8;++k) s.raw[k].include(e.raw[k],e.n,q);
        add(s.g1,e.weight[1],e.n);add(s.g2,e.weight[0],q);
        add(s.third,e.weight[1],harmonics<3>(e.n));add(s.fourth,e.chi,harmonics<4>(e.n));
        for (int h=0;h<2;++h) {
            s.chemical[5*h]+=e.weight[h];
            for (int k=0;k<4;++k) s.chemical[5*h+1+k]+=e.weight[h]*e.y[4*h+k];
        }
    }
}
inline int tri(int i,int j) {return i<j?j*(j+1)/2+i:i*(i+1)/2+j;}
inline void gram(Row<128>& x,const std::array<Field,8>& field,double scale) {
    for (int i=0;i<8;++i) {
        x[i]=field[i].s/scale;
        for (int j=0;j<=i;++j) {
            x[8+tri(i,j)]=dot(field[i].v,field[j].v)/(scale*scale);
            x[44+tri(i,j)]=dot(field[i].q,field[j].q)/(scale*scale);
        }
    }
}
inline void local_features(Site& s,const Layout& d) {
    auto& x=s.x;
    gram(x,s.raw,8);
    x[80]=dot(s.g1,s.g1)/64;x[81]=dot(s.g2,s.g2)/64;
    x[82]=dot(s.third,s.third)/64;x[83]=dot(s.fourth,s.fourth)/64;
    auto high=[&](int a,int b,const Vec& v,const Mat& q) {
        auto u=mv(q,v);
        x[a]=dot(v,u)/512;x[b]=dot(u,u)/4096;
    };
    for (int k=0;k<4;++k) high(84+k,88+k,s.raw[k].v,s.raw[k].q);
    if (d.regression) {
        for (int i=0;i<8;++i) for (int j=0;j<=i;++j) {
            Scalar k=s.K[tri(i,j)];
            if (d.variant==8) k=(k+s.K[tri(8+i,j)]+s.K[tri(i,8+j)]+s.K[tri(8+i,8+j)])/2;
            x[92+tri(i,j)]=k/8;
        }
        return;
    }
    for (int k=4;k<8;++k) high(88+k,92+k,s.raw[k].v,s.raw[k].q);
    for (int k=0;k<8;++k) {
        x[100+k]=dot(s.g1,s.raw[k].v)/64;x[108+k]=dot(s.g2,s.raw[k].q)/64;
    }
    if (d.bridge) for (int k=0;k<10;++k) x[116+k]=s.chemical[k]/8;
    else {
        x[116]=s.chemical[0]/8;x[117]=sq(x[116]);
        for (int k=0;k<8;++k) x[118+k]=x[k]*x[(k+1)%8];
    }
    high(126,127,s.g1,s.g2);
}
inline void incoming_features(Site& s,const Layout& d) {
    auto& y=s.y;
    gram(y,s.msg,4);
    for (int k=0;k<8;++k) {
        const auto& u=s.raw[k];const auto& t=s.msg[k];const auto& next=s.msg[(k+1)%8];
        y[80+k]=u.s*t.s/32;
        y[88+k]=dot(u.v,t.v)/32;y[96+k]=dot(u.v,next.v)/32;
        y[104+k]=dot(u.q,t.q)/32;y[112+k]=dot(u.q,next.q)/32;
        if (!d.transport) y[120+k]=(k<4?dot(t.v,s.g1):dot(t.q,s.g2))/32;
    }
    if (d.transport) {
        y[120]=dot(s.received_v,s.received_v)/16;y[121]=dot(s.received_q,s.received_q)/16;
        for (int i=0;i<2;++i) y[122+i]=y[120+i]-s.self[i]/16;
        y[124]=dot(s.received_v,s.g1)/32;y[125]=dot(s.received_q,s.g2)/32;
        y[126]=dot(s.received_v,s.msg[0].v)/16;y[127]=dot(s.received_q,s.msg[4].q)/16;
    }
}
inline Scalar silu(Scalar x) {return x*sigmoid(x);}
// Evaluate the isolated atom analytically alongside the real atom. No dummy
// species rows or metadata-dependent scatter into the energy readout.
inline Row<128> local(Site& s,const Layout& d,int sp,int head,const double* p) {
    Row<128> iso{};
    for (int k=0;k<128;++k) {
        double bias=p[d.b1+head*128+k];
        for (int j=0;j<48;++j) bias+=p[d.emb+48*sp+j]*p[d.we+j*128+k];
        iso[k]=silu(bias);s.h[k]=bias;
    }
    for (int j=0;j<128;++j) for (int k=0;k<128;++k) s.h[k]+=s.x[j]*p[d.wx+128*j+k];
    for (auto& x:s.h) x=silu(x);
    for (int k=0;k<d.context;++k) {
        Scalar a=p[d.bc+k];
        for (int j=0;j<128;++j) a+=s.h[j]*p[d.wc+j*d.context+k];
        s.context[k]=bounded(a);
    }
    if (d.context==24) for (int k=0;k<8;++k) {
        add(s.v,s.context[8+k]/std::sqrt(8.),s.raw[k].v);
        add(s.q,s.context[16+k]/std::sqrt(8.),s.raw[k].q);
    }
    for (Bond& e:s.edges) if (d.bridge && e.r.v<4.2) for (int k=0;k<8;++k) {
        int h=k/4;
        Scalar a=s.context[k]+p[d.qgain+k]*(d.regression?e.chi*e.y[k]:e.y[k])
                +p[d.qgain+8+k]*e.contrast[k]+p[d.qgain+16+k]*e.rho[h];
        if (d.variant==7) a+=p[d.qgain+24+k]*e.variance[h];
        e.packet[k]=bounded(a);
    }
    return iso;
}
template<size_t N> Scalar tau(const Row<N>& a,const Row<N>& b,const Row<N>& axis) {
    return (dot(a,b)-dot(a,axis)*dot(b,axis))/root((1+dot(a,a))*(1+dot(b,b)));
}
inline void bridge(Site& s,const std::vector<Site>& sites,const Layout& d) {
    for (const Bond& e:s.edges) if (e.r.v<4.2) {
        const Site& t=sites[e.j];const auto& peer=t.edges[e.reverse].packet;
        auto nn=quad(e.n);
        Row<4> align{};
        if (d.variant==8) align={-tau(s.v,t.v,e.n),tau(s.q,t.q,nn),
            -tau(s.third,t.third,harmonics<3>(e.n)),tau(s.fourth,t.fourth,harmonics<4>(e.n))};
        for (int k=0;k<8;++k) {
            Scalar m=e.short_gate*(e.a[k]*e.packet[k]+e.b[k])*peer[k];
            s.msg[k].include(m*(1+align[k%4]),e.n,nn);
        }
        if (d.transport) {
            auto gate=[&](int k){return e.short_gate*(e.b[k]+e.a[k]*e.packet[k]*peer[k]);};
            Mat p=projector(e.n),q=mm(mm(p,t.q),p);
            add(q,-dot(p,t.q)/2,p);
            Vec v=mv(p,t.v);
            add(s.received_v,gate(0),v);add(s.received_q,gate(4),q);
            s.self[0]+=sq(gate(0))*dot(v,v);s.self[1]+=sq(gate(4))*dot(q,q);
        }
    }
    incoming_features(s,d);
}
inline void readout(Site& s,const Row<128>& iso,const Layout& d,int sp,int head,const double* p) {
    Row<128> isolated{};
    for (int k=0;k<128;++k) isolated[k]=s.z[k]=p[d.b2+k];
    for (int j=0;j<128;++j) for (int k=0;k<128;++k) {
        double w=p[d.wh+j*128+k];
        isolated[k]+=iso[j]*w;s.z[k]+=s.h[j]*w;
        if (d.bridge) s.z[k]+=s.y[j]*p[d.wy+j*128+k];
    }
    s.energy=p[d.shift+head*d.s+sp];
    for (int k=0;k<128;++k) {
        s.z[k]=silu(s.z[k]);
        s.energy+=(s.h[k]-iso[k])*p[d.read1+head*128+k]+(s.z[k]-silu(isolated[k]))*p[d.read2+head*128+k];
    }
}
template<class Frame> Result evaluate(const Frame& f,const Layout& d,const double* p,const Direction& direction,bool deletion=false) {
    Result z;
    geometry(z,f,direction);
    std::vector<Element> elements;
    elements.reserve(f.n);
    for (int i=0;i<f.n;++i) elements.emplace_back(f.Z[i],f.sp[i],d,p);
    std::vector<Row<128>> iso(f.n);
    for (int i=0;i<f.n;++i) {
        Site& s=z.site[i];
        for (Bond& e:s.edges) radial(e,elements[i],elements[e.j],d,p);
        accumulate(s);
        if (d.variant==8) ridge<16>(s,false,deletion);
        else if (d.regression) ridge<8>(s,d.variant==4,deletion);
        else if (d.bridge) triplets(s.edges,d.variant==7);
        local_features(s,d);
        iso[i]=local(s,d,f.sp[i],f.head_id,p);
    }
    for (int i=0;i<f.n;++i) {
        Site& s=z.site[i];
        if (d.bridge) bridge(s,z.site,d);
        readout(s,iso[i],d,f.sp[i],f.head_id,p);
        z.energy+=s.energy;
    }
    return z;
}
} // namespace f4_oracle
