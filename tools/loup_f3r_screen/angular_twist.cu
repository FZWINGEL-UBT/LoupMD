// SPDX-License-Identifier: GPL-2.0-only
// Fixed-geometry V43 information-path diagnostic. No update, fit or timing.
// Include the same native FP64 EMA oracle used by loup_f_md --mode check.
#include <climits>
#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include "../loup_f_md/check.cuh"

namespace {
using namespace md;
using Vec = std::array<double,3>;
using Matrix = std::array<Vec,3>;
constexpr Matrix identity = {{{1,0,0},{0,1,0},{0,0,1}}};
constexpr double pi = 3.14159265358979323846, box = 32;
constexpr int count = 24;

Matrix roll(double a) {
    return {{{1,0,0},{0,cos(a),-sin(a)},{0,sin(a),cos(a)}}};
}
Vec rotate(const Matrix& r, const double* x) {
    Vec y{};
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) y[i]+=r[i][j]*x[j];
    return y;
}

// A+, B, C, D, E+, [A-, E-]. The graph is prescribed by atom labels,
// independently of coordinates, cutoffs and the oracle's neighbor builder.
bool adjacent(int i,int j) {
    if (i>j) std::swap(i,j);
    return (j<5 && j==i+1) || (i==1 && j==5) || (i==3 && j==6);
}
struct Fixture {
    bool paired;
    double x, radius;
    explicit Fixture(bool pairs):paired(pairs),x(pairs?4.65:5.1),radius(pairs?2.75:1.8) {}
    Vec point(int i,double a,double e,double left_shift=0) const {
        if (i>=1 && i<=3) return {2.8*(i-2),0,0};
        bool left=i==0 || i==5;
        double r=i>=5?-radius:radius, phi=left?a:e;
        return {left?-x+left_shift:x,r*cos(phi),r*sin(phi)};
    }
};

struct Sample {
    double energy, residual;
    std::vector<double> force;
    double torque(const Fixture& g,bool left,double phi) const {
        double value=0;
        for (int i:{left?0:4,left?5:6}) {
            if (i>=5 && !g.paired) break;
            const auto v=g.point(i,phi,phi);
            value+=v[1]*force[3*i+2]-v[2]*force[3*i+1];
        }
        return value;
    }
};

struct Probe {
    Oracle<double>& oracle;
    Fixture g;
    Frame f;
    double longest=0, nearest_other=box, support_margin=box;
    int queries=0;
    Probe(Oracle<double>& model,int head,bool pairs):oracle(model),g(pairs) {
        f.head_name="matpes"; f.head_id=head;
        f.n=pairs?7:5; f.Z={8,22,38,22,8,8,8}; f.Z.resize(f.n);
        f.pos.resize(3*f.n); f.vol=box*box*box;
        for (int i=0;i<3;++i) f.cell[4*i]=box;
        for (int z:f.Z) {
            int sp=oracle.model.vocab.z_to_sp[z];
            require(sp>=0,"O, Ti and Sr required");
            f.sp.push_back(sp);
        }
    }
    // All unwrapped positions lie within 6 A of C: every non-home
    // distance is >= 32-12 A. Also check the actual image displacement
    // in both lists, including after a one-cell shift of the E terminals.
    void audit(const EdgeList& edges,const Matrix& R,double a,double e,double shift) {
        for (int i=0;i<f.n;++i) {
            int seen=0;
            for (int k=edges.row[i]; k<edges.row[i+1]; ++k) {
                int j=edges.col[k];
                require(adjacent(i,j) && !(seen&(1<<j)),"unexpected edge or periodic duplicate");
                seen|=1<<j;
                auto u=g.point(i,a,e,shift),v=g.point(j,a,e,shift);
                for (int d=0;d<3;++d) v[d]-=u[d];
                auto w=rotate(R,v.data());
                require(std::hypot(w[0]-edges.dx[k],w[1]-edges.dy[k],w[2]-edges.dz[k])<1e-12,"wrong edge image");
            }
            for (int j=0;j<f.n;++j) if (j!=i) {
                auto u=g.point(i,a,e,shift),v=g.point(j,a,e,shift);
                double d=std::hypot(u[0]-v[0],u[1]-v[1],u[2]-v[2]);
                if (adjacent(i,j)) {
                    require(seen&(1<<j),"missing edge");
                    longest=std::max(longest,d);
                    support_margin=std::min(support_margin,oracle.model.cfg.s1_radius(f.sp[i],f.sp[j])-d);
                } else nearest_other=std::min(nearest_other,d);
            }
        }
        require(support_margin>0 && longest<5.2 && nearest_other>5.2,"invalid graph or empty spline support");
    }
    Sample eval(double a,double e,const Matrix& R=identity,bool image=false,double shift=0) {
        for (int i=0;i<f.n;++i) {
            auto v=rotate(R,g.point(i,a,e,shift).data());
            if (image && (i==4 || i==6)) v[0]+=box;
            std::copy(v.begin(),v.end(),f.pos.begin()+3*i);
        }
        auto y=oracle.eval(f);
        ++queries;
        audit(f.csr1,R,a,e,shift); audit(f.csr2,R,a,e,shift);
        // E0 is constant, and the radial core is unchanged by twist. Use
        // the residual for differences to avoid cancellation against E0.
        double residual;
        CUDA_CHECK_THROW(cudaMemcpy(&residual,oracle.model.d_E,sizeof(double),cudaMemcpyDeviceToHost));
        require(std::isfinite(residual),"nonfinite learned energy");
        return {y.E,residual,std::move(y.force)};
    }
    std::array<double,14> packet() const {
        std::array<double,14> x;
        CUDA_CHECK_THROW(cudaMemcpy(x.data(),oracle.model.d_X+2*16,sizeof(x),cudaMemcpyDeviceToHost));
        for (double v:x) require(std::isfinite(v),"nonfinite C packet");
        return x;
    }
};

struct Errors {
    double energy=0,force=0,fd=0,balance=0,mirror=0,half=0;
    void covariance(const Sample& base,const Sample& moved,const Matrix& R) {
        energy=std::max(energy,std::abs(moved.energy-base.energy));
        for (size_t j=0;j<base.force.size();j+=3) {
            auto v=rotate(R,base.force.data()+j);
            for (int k=0;k<3;++k) force=std::max(force,std::abs(moved.force[j+k]-v[k]));
        }
    }
};

// A shared V+Q norm would still feed the quadrupole into a retained
// vector if only the Q *output* gain were zeroed. Remove C(r) before
// normalization to test the sole |m|=2 edge route in the paired fixture.
enum class Mode { base, site, full, muted, rank0, rank1, noC, onlyA };
const char* names[]={"B0","V42","V43","gains_zero","rank0_only","rank1_only","no_Q_to_Q","v_to_v_only"};
void intervene(Oracle<double>& oracle,const Checkpoint& ck,Mode mode) {
    const auto& c=ck.cfg;
    if (mode<=Mode::full) return;
    const int first=c.angular_offset(0),radial=c.angular_offset(c.S);
    require(radial-first==40*c.S && radial+16==c.off.total,"unexpected V43 tail");
    std::vector<double> p(ck.dE.begin()+first,ck.dE.end());
    int changed=0;
    auto zero=[&](int i) { changed+=p.at(i-first)!=0; p[i-first]=0; };
    for (int r=0;r<2;++r) {
        if (mode==Mode::muted || (mode==Mode::rank0 && r==1) || (mode==Mode::rank1 && r==0))
            for (int s=0;s<c.S;++s) for (int k=16;k<20;++k) zero(c.angular_offset(s)+20*r+k);
        if (mode==Mode::noC) for (int k=4;k<6;++k) zero(radial+8*r+k);
        if (mode==Mode::onlyA) for (int k=2;k<8;++k) zero(radial+8*r+k);
    }
    require(changed>0,"inert V43 intervention");
    CUDA_CHECK_THROW(cudaMemcpy(oracle.ema.p+first,p.data(),p.size()*sizeof(double),cudaMemcpyHostToDevice));
    std::printf("intervention mode=%s changed=%d\n",names[int(mode)],changed);
}

// Independent host prediction in Cartesian 3-vectors and 3x3 matrices.
// The muted oracle supplies only the raw densities, not any message,
// gate, role projection or normalization. Check each rank separately.
struct Field {
    Vec v{};
    Matrix Q{};
    double dot(const Field& b) const {
        double d=0;
        for (int i=0;i<3;++i) {
            d+=v[i]*b.v[i];
            for (int j=0;j<3;++j) d+=Q[i][j]*b.Q[i][j];
        }
        return d;
    }
    void add(const Field& b,double a,double c) {
        for (int i=0;i<3;++i) {
            v[i]+=a*b.v[i];
            for (int j=0;j<3;++j) Q[i][j]+=c*b.Q[i][j];
        }
    }
};

Field field(const double* x,int k) {
    Field y;
    std::copy_n(x+EdgeS1D::OFF1+3*k,3,y.v.begin());
    const double* q=x+EdgeS1D::OFF2+5*k;
    double a=q[0]/std::sqrt(2.), b=q[1]/std::sqrt(6.);
    y.Q[0][0]=a-b; y.Q[1][1]=-a-b; y.Q[2][2]=2*b;
    y.Q[0][1]=y.Q[1][0]=q[2]/std::sqrt(2.);
    y.Q[0][2]=y.Q[2][0]=q[3]/std::sqrt(2.);
    y.Q[1][2]=y.Q[2][1]=q[4]/std::sqrt(2.);
    return y;
}

Field role(const double* x,const double* w) {
    Field y,normalized;
    for (int k=0;k<4;++k) y.add(field(x,k),w[k],w[k+4]);
    double inv=1/std::sqrt(.0625+y.dot(y));
    normalized.add(y,inv,inv);
    return normalized;
}

bool check_messages(Oracle<double>& oracle,const Checkpoint& ck,int head) {
    Probe p(oracle,head,false);
    const auto& c=ck.cfg;
    require(c.M1==EdgeS1D::M1 && c.CG==1,"unexpected density shape");
    // All axes active. The relative twist is 45 degrees.
    auto read=[&](Mode mode) {
        intervene(oracle,ck,mode);
        p.eval(.37,.37+pi/4);
        std::vector<double> x(p.f.n*c.M1);
        CUDA_CHECK_THROW(cudaMemcpy(x.data(),oracle.model.d_G1,x.size()*sizeof(double),cudaMemcpyDeviceToHost));
        return x;
    };
    auto raw=read(Mode::muted);
    bool ok=true;
    for (int r=0;r<2;++r) {
        auto updated=read(r?Mode::rank1:Mode::rank0);
        auto weights=[&](int i) { return ck.dE.data()+c.angular_offset(p.f.sp[i])+20*r; };
        const double* coefficients=ck.dE.data()+c.angular_offset(c.S)+8*r;
        double max_error=0,activity=0;
        for (int i=0;i<p.f.n;++i) {
            const double* w=weights(i);
            Field x=role(raw.data()+i*c.M1,w),sum;
            double den=1;
            for (int j=0;j<p.f.n;++j) if (adjacent(i,j)) {
                Field y=role(raw.data()+j*c.M1,weights(j)+8);
                Vec u{};
                for (int k=0;k<3;++k) u[k]=(p.f.pos[3*j+k]-p.f.pos[3*i+k])/5.2;
                double t=std::inner_product(u.begin(),u.end(),u.begin(),0.);
                double h=std::pow(1-t,3),dot=x.dot(y);
                double g=h*(1+dot/std::sqrt(1+4*dot*dot));
                double trace=std::inner_product(u.begin(),u.end(),y.v.begin(),0.)/3;
                Field cross;
                for (int a=0;a<3;++a) for (int b=0;b<3;++b) {
                    cross.v[a]+=y.Q[a][b]*u[b];
                    cross.Q[a][b]=(y.v[a]*u[b]+y.v[b]*u[a])/2-(a==b?trace:0.);
                }
                auto gain=[&](int k) { return g*(coefficients[k]+(2*t-1)*coefficients[k+1]); };
                sum.add(y,gain(0),gain(4));
                sum.add(cross,gain(2),gain(6));
                den+=h;
            }
            double inv=1/std::sqrt(den+sum.dot(sum));
            for (int k=0;k<2;++k) {
                Field residual=field(updated.data()+i*c.M1,k+4);
                residual.add(field(raw.data()+i*c.M1,k+4),-1,-1);
                activity=std::max(activity,std::sqrt(residual.dot(residual)));
                residual.add(sum,-inv*w[16+k],-inv*w[18+k]);
                double error=std::sqrt(residual.dot(residual));
                require(std::isfinite(error),"nonfinite transport");
                max_error=std::max(max_error,error);
            }
        }
        std::printf("message rank=%d max_error=%.12g max_update=%.12g\n",r,max_error,activity);
        ok &= max_error<1e-11 && activity>1e-9;
    }
    const int first=c.angular_offset(0);
    CUDA_CHECK_THROW(cudaMemcpy(oracle.ema.p+first,ck.dE.data()+first,(c.off.total-first)*sizeof(double),cudaMemcpyHostToDevice));
    return ok;
}

bool scan(Probe& p,Mode mode) {
    const auto& g=p.g;
    const char* label=names[int(mode)];
    constexpr double h=.006;
    std::array<double,count> E,T;
    Errors err;
    double peak=0,m1=0,m2=0;
    for (int j=0;j<count;++j) {
        double t=j*(2*pi/count);
        auto y=p.eval(0,t);
        auto x=p.packet();
        // P14 uses the orthonormal (xx-yy, 2zz-xx-yy, xy, xz, yz)
        // basis. About x the two |m|=2 coordinates are (yy-zz)/sqrt(2)
        // and sqrt(2)*yz; transverse vectors, xy and xz carry |m|=1.
        m2=std::max(m2,std::hypot(.5*x[9]+std::sqrt(.75)*x[10],x[13]));
        for (int k:{4,5,7,8,11,12}) m1=std::max(m1,std::abs(x[k]));
        E[j]=y.residual;
        T[j]=y.torque(g,false,t);
        const double left=y.torque(g,true,0);
        peak=std::max(peak,std::abs(T[j]));
        err.balance=std::max(err.balance,std::abs(T[j]+left));
        auto slope=[&](double d) { return (p.eval(0,t-d).residual-p.eval(0,t+d).residual)/(2*d); };
        double fd=(4*slope(h/2)-slope(h))/3;
        err.fd=std::max(err.fd,std::abs(fd-T[j]));
        err.covariance(y,p.eval(.37,t+.37),roll(.37));
        err.covariance(y,p.eval(-t/2,t/2),roll(-t/2));
        err.covariance(y,p.eval(0,t,identity,true),identity);
        for (int sign:{1,-1}) {
            Matrix R=identity;
            for (int a=0;a<3;++a) for (int b=0;b<3;++b) R[a][b]=sign*(R[a][b]-(a+1)*(b+1)/7.);
            err.covariance(y,p.eval(0,t,R),R);
        }
        std::printf("point %s %d %d %.17g %.17g %.17g %.17g %.17g\n",label,p.f.n,15*j,y.energy,E[j]-E[0],T[j],fd,left);
    }
    double c1=0,c2=0;
    for (int j=0;j<count;++j) {
        const int mirror=(count-j)%count,half=(j+count/2)%count;
        err.mirror=std::max({err.mirror,std::abs(E[j]-E[mirror]),std::abs(T[j]+T[mirror])});
        err.half=std::max({err.half,std::abs(E[j]-E[half]),std::abs(T[j]-T[half])});
        c1+=2*(E[j]-E[0])*std::cos(j*2*pi/count)/count;
        c2+=2*(E[j]-E[0])*std::cos(j*4*pi/count)/count;
    }
    const double span=*std::max_element(E.begin(),E.end())-*std::min_element(E.begin(),E.end());
    // Move either terminal independently through +/-45 degrees. Project
    // the force on the *stationary opposite terminal* onto the tangent.
    const double a=pi/4;
    double dA=p.eval(0,a).torque(g,true,0)-p.eval(0,-a).torque(g,true,0);
    double dE=p.eval(a,0).torque(g,false,0)-p.eval(-a,0).torque(g,false,0);
    // A twist null should not be mistaken for an inactive invariant path:
    // change AB length with A outside C's list and inspect C's packet.
    p.eval(0,0,identity,false,-.05); auto lo=p.packet();
    p.eval(0,0,identity,false,.05); auto hi=p.packet();
    double packet=0;
    for (int k=0;k<14;++k) packet=std::max(packet,std::abs(hi[k]-lo[k]));
    const bool flat=mode==Mode::base || mode==Mode::site || mode==Mode::muted ||
                    (g.paired && (mode==Mode::noC || mode==Mode::onlyA));
    constexpr double null=1e-10, signal=1e-9;
    bool ok=err.energy<null && err.force<null && err.balance<null && err.mirror<null &&
            err.fd<5e-11+1e-6*peak && std::abs(dA-dE)<null;
    if (g.paired) ok &= err.half<null && m1<null;
    if (flat) ok &= span<null && peak<null && std::abs(dA)<null && std::abs(dE)<null && m2<null;
    else ok &= span>signal && peak>signal && std::abs(g.paired?c2:c1)>signal &&
               std::min(std::abs(dA),std::abs(dE))>signal && peak>100*err.fd;
    if (g.paired && !flat) ok &= m2>signal;
    if (mode==Mode::site || mode==Mode::full) ok &= packet>signal;
    if (mode==Mode::base || mode==Mode::muted) ok &= packet<null;
    std::printf("summary mode=%s n=%d queries=%d span=%.12g peak=%.12g c1=%.12g c2=%.12g "
                "dA=%.12g dE=%.12g packet=%.12g m1=%.12g m2=%.12g cov_E=%.12g cov_F=%.12g "
                "fd=%.12g balance=%.12g mirror=%.12g half=%.12g longest=%.12g min_nonedge=%.12g "
                "S1_margin=%.12g %s\n",label,p.f.n,p.queries,span,peak,c1,c2,dA,dE,packet,m1,m2,
                err.energy,err.force,err.fd,err.balance,err.mirror,err.half,p.longest,p.nearest_other,
                p.support_margin,ok?"PASS":"FAIL");
    return ok;
}
} // namespace

int main(int argc,char** argv) try {
    using namespace md;
    require(argc==4,"usage: angular_twist V35.loupf V42.loupf V43.loupf");
    bool ok=true;
    for (bool paired:{false,true}) {
        Fixture g(paired);
        for (int i=0;i<(paired?7:5);++i) {
            auto p=g.point(i,0,0);
            std::printf("xyz n=%d i=%d x=%.12g y=%.12g z=%.12g\n",paired?7:5,i,p[0],p[1],p[2]);
        }
    }
    std::puts("# point mode n degrees E_eV delta_E_eV torque_E_eV_per_rad FD_eV_per_rad torque_A_eV_per_rad");
    for (int k=1;k<=3;++k) {
        Checkpoint ck;
        int head=read_checkpoint(argv[k],"matpes",ck);
        const auto& c=ck.cfg;
        const char* version=k==1?"LOUPFV35":k==2?"LOUPFV42":"LOUPFV43";
        require(!std::strcmp(version,c.checkpoint_magic()) && c.site_joint==(k==2) &&
                c.angular_transport==(k==3) && c.p_dim==14 && !c.message_pass && c.s1_kind==3 &&
                c.shell_phase==4 && c.rc1==5.2 && c.rc2==5.2,"wrong architecture or cutoff");
        upload_gaunt_tables(0,c.extra_gaunt);
        Oracle<double> oracle(ck);
        if (k==3) ok &= check_messages(oracle,ck,head);
        std::printf("model %s site_joint=%d angular_transport=%d path=%s\n",version,c.site_joint,c.angular_transport,argv[k]);
        for (int j=k-1;j<=(k==3?int(Mode::onlyA):k-1);++j) {
            Mode mode=Mode(j);
            intervene(oracle,ck,mode);
            for (bool paired:{false,true}) {
                Probe probe(oracle,head,paired);
                ok &= scan(probe,mode);
            }
        }
    }
    return ok?0:2;
} catch (const std::exception& e) {
    std::fprintf(stderr,"angular_twist: %s\n",e.what());
    return 1;
}
