// Qualify the production F3R evaluator and dual reverse, not a second CUDA model.
#include "loup_f3r/engine.cuh"
#include "model.hpp"
#include "oracle.cuh"
#include "../loup_f_gate1/common/extxyz_dataset.hpp"
#include <numeric>
#include <type_traits>

namespace {
using namespace f3r;
using loup_f_g1::Frame;
using Vec = std::vector<double>;
using Six = std::array<double,6>;
constexpr int voigt[3][3] = {{0,3,4},{3,1,5},{4,5,2}};
constexpr int a[6] = {0,1,2,0,0,1}, b[6] = {0,1,2,1,2,2};
constexpr double pi = 3.14159265358979323846;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
void near(const std::string& label, double x, double ref, double limit) {
    if (!(std::abs(x-ref) <= limit) || !std::isfinite(limit)) {
        std::fprintf(stderr,"%s got=%.16g ref=%.16g error=%.5g limit=%.5g\n",
                     label.c_str(),x,ref,std::abs(x-ref),limit);
        throw std::runtime_error(label);
    }
}

Frame molecule(const Config& c, int head, Vec pos) {
    Frame f;
    f.pos = std::move(pos);
    f.n = int(f.pos.size()/3);
    f.head_id = head;
    for (int i=0; i<f.n; ++i) f.sp.push_back(i % c.species.size());
    std::fill_n(f.pbc,3,0);
    return f;
}

// Keep Cartesian images separate so a coordinate perturbation moves all copies
// of an atom, but a homogeneous deformation also moves the image vectors.
struct Cell {
    Frame f;
    Vec image;
    Cell(Frame frame, double rc) : f(std::move(frame)) {
        auto& e = f.csr1;
        loup_f_g1::build_frame_csr(f,rc,e);
        if (f.pbc[0] || f.pbc[1] || f.pbc[2]) {
            image.resize(3*e.col.size());
            for (int i=0; i<f.n; ++i) for (int k=e.row[i]; k<e.row[i+1]; ++k) {
                const double d[] = {e.dx[k],e.dy[k],e.dz[k]};
                for (int j=0; j<3; ++j)
                    image[3*k+j] = d[j] - (f.pos[3*e.col[k]+j]-f.pos[3*i+j]);
            }
        }
        e.dx.clear(); e.dy.clear(); e.dz.clear();
    }
    Graph graph() const {
        return {f.n,int(f.csr1.col.size()),f.head_id,f.sp.data(),f.csr1.row.data(),
                f.csr1.col.data(),f.pos.data(),image.empty() ? nullptr : image.data()};
    }
};

struct Result {
    double E = 0;
    Vec F;
    Six W{};
    explicit Result(int n) : F(3*n) {}
};

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { CUDA_CHECK_THROW(loup::device_malloc(&p,n*sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    T* put(const T* src, size_t n) {
        if (!n) return nullptr;
        CUDA_CHECK_THROW(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice));
        return p;
    }
    void get(T* dst, size_t n) const {
        if (n) CUDA_CHECK_THROW(cudaMemcpy(dst,p,n*sizeof(T),cudaMemcpyDeviceToHost));
    }
};

template<class T> struct Runner {
    Engine<T> engine;
    int nmax, emax, params;
    Device<T> theta, grad;
    Device<int> sp, row, col;
    Device<double> xyz, image, out;
    Runner(const Weights& w, int n, int e, bool mixed=true)
        : engine(w.config,n,e,mixed), nmax(n), emax(e), params(int(w.theta.size())),
          theta(params), grad(mixed ? params : 1), sp(n), row(n+1), col(e),
          xyz(3*n), image(3*e), out(7+3*n) {
        if constexpr (std::is_same_v<T,double>) theta.put(w.theta.data(),params);
        else theta.put(std::vector<T>(w.theta.begin(),w.theta.end()).data(),params);
    }
    Graph upload(const Cell& c) {
        auto g = c.graph();
        require(g.n <= nmax && g.edges <= emax,"fixture exceeds engine capacity");
        g.species = sp.put(g.species,g.n);
        g.row = row.put(g.row,g.n+1);
        g.col = col.put(g.col,g.edges);
        g.xyz = xyz.put(g.xyz,3*g.n);
        if (g.image) g.image = image.put(g.image,3*g.edges);
        return g;
    }
    void forward(Graph g, cudaStream_t stream=nullptr) {
        CUDA_CHECK_THROW(cudaMemsetAsync(out.p,0xff,(7+3*g.n)*sizeof(double),stream));
        engine.evaluate(g,theta.p,{out.p,out.p+7,out.p+1},stream);
    }
    Result eval(Graph g, cudaGraphExec_t replay=nullptr) {
        Result y(g.n);
        if (replay) CUDA_CHECK_THROW(cudaGraphLaunch(replay,nullptr));
        else forward(g);
        CUDA_CHECK_THROW(cudaGetLastError());
        CUDA_CHECK_THROW(cudaMemcpy(&y.E,out.p,sizeof(double),cudaMemcpyDeviceToHost));
        CUDA_CHECK_THROW(cudaMemcpy(y.W.data(),out.p+1,6*sizeof(double),cudaMemcpyDeviceToHost));
        if (g.n) CUDA_CHECK_THROW(cudaMemcpy(y.F.data(),out.p+7,3*g.n*sizeof(double),cudaMemcpyDeviceToHost));
        require(std::isfinite(y.E),"nonfinite energy");
        for (double x:y.F) require(std::isfinite(x),"nonfinite force");
        for (double x:y.W) require(std::isfinite(x),"nonfinite strain");
        return y;
    }
    Result operator()(const Cell& c) { return eval(upload(c)); }
    // Use null pointers for inactive terms. Accumulation across calls is part
    // of the trainer's interface, not an implementation detail.
    std::vector<T> vjp(Graph g, const Result& seed, int mask, bool add=false) {
        if (!add) CUDA_CHECK_THROW(cudaMemset(grad.p,0,params*sizeof(T)));
        if (mask&1) out.put(&seed.E,1);
        if (mask&2) CUDA_CHECK_THROW(cudaMemcpy(out.p+7,seed.F.data(),3*g.n*sizeof(double),cudaMemcpyHostToDevice));
        if (mask&4) CUDA_CHECK_THROW(cudaMemcpy(out.p+1,seed.W.data(),6*sizeof(double),cudaMemcpyHostToDevice));
        engine.mixed(g,theta.p,{mask&1 ? out.p : nullptr,mask&2 ? out.p+7 : nullptr,
                               mask&4 ? out.p+1 : nullptr},grad.p);
        CUDA_CHECK_THROW(cudaGetLastError());
        std::vector<T> y(params);
        grad.get(y.data(),params);
        for (T x:y) require(std::isfinite(x),"nonfinite parameter VJP");
        return y;
    }
};

// No independent FP32 baseline for this new family: enforce the legacy
// absolute floors themselves rather than defining a 3x gate against itself.
void precision(const char* label, const Result& x, const Result& ref, double volume) {
    double sq=0, bias=0, stress=0, net[3]={};
    const int n = int(x.F.size()/3);
    for (int k=0; k<3*n; ++k) {
        const double err = x.F[k]-ref.F[k];
        sq += err*err;
        bias += err*((ref.F[k]>0)-(ref.F[k]<0));
        net[k%3] += x.F[k];
    }
    for (int i=0; i<6; ++i) stress=std::max(stress,std::abs(x.W[i]-ref.W[i])/volume);
    const double rms=std::sqrt(sq/(3*n));
    std::printf("%s FP32-FP64 dE/at=%+.4e F_rms=%.4e F_signed=%+.4e S_max=%.4e\n",
                label,(x.E-ref.E)/n,rms,bias/(3*n),stress);
    near("FP32 energy/atom",x.E/n,ref.E/n,1e-5);
    near("FP32 force RMS",rms,0,1e-5);
    near("FP32 stress",stress,0,1e-7);
    for (double v:net) near("FP32 net F/atom",v/n,0,1e-5);
}

void same(const std::string& label, const Result& x, const Result& y) {
    near(label+" E",x.E,y.E,1e-12);
    for (size_t j=0; j<x.F.size(); ++j) near(label+" F",x.F[j],y.F[j],1e-12);
    for (int j=0; j<6; ++j) near(label+" W",x.W[j],y.W[j],1e-12);
}

// Static per-head offsets are removed before differencing, never from primal
// parity. A sixth-order stencil avoids subtracting energies a few ulps apart.
template<class Fn> double derivative(Fn value, double h) {
    auto diff = [&](int j) { return value(j*h)-value(-j*h); };
    return (45*diff(1)-9*diff(2)+diff(3))/(60*h);
}
void derivatives(const char* label, Weights& w, const Cell& c, const Result& y, bool real=false) {
    auto g = c.graph();
    near(std::string(label)+" oracle E",y.E,oracle(w,g),1e-12*std::max(1,g.n));
    double net[3]={};
    for (size_t k=0; k<y.F.size(); ++k) net[k%3] += y.F[k];
    near("Newton III",std::hypot(net[0],net[1],net[2]),0,1e-13);
    auto saved = std::move(w.config.e0);
    w.config.e0.assign(saved.size(),0.);
    Vec xyz=c.f.pos, images=c.image;
    g.xyz=xyz.data(); g.image=images.empty() ? nullptr : images.data();
    double max_f=0, max_w=0;
    int first=0, last=3*g.n;
    if (real) {
        first=int(std::max_element(y.F.begin(),y.F.end(),[](double x,double y){return std::abs(x)<std::abs(y);})-y.F.begin());
        last=first+1;
    }
    for (int k=first; k<last; ++k) {
        const double fd=-derivative([&](double h){
            xyz[k]=c.f.pos[k]+h;
            return oracle(w,g);
        },1e-3);
        xyz[k]=c.f.pos[k];
        const double err=std::abs(y.F[k]-fd);
        max_f=std::max(max_f,err);
        near(std::string(label)+" force["+std::to_string(k)+"]",y.F[k],fd,
             std::max(real ? 5e-5 : 1e-12,1e-6*std::abs(fd)));
    }
    for (int k=0; k<6; ++k) {
        const double fd=derivative([&](double h){
            auto strain=[&](Vec& dst,const Vec& src) {
                for (size_t i=0; i<src.size(); i+=3) dst[i+a[k]]=src[i+a[k]]+h*src[i+b[k]];
            };
            strain(xyz,c.f.pos); strain(images,c.image);
            return oracle(w,g);
        },3e-4);
        std::copy(c.f.pos.begin(),c.f.pos.end(),xyz.begin());
        std::copy(c.image.begin(),c.image.end(),images.begin());
        max_w=std::max(max_w,std::abs(y.W[k]-fd));
        near(std::string(label)+" strain["+std::to_string(k)+"]",y.W[k],fd,
             std::max(real ? 2e-7*c.f.vol : 1e-12,1e-6*std::abs(fd)));
    }
    w.config.e0=std::move(saved);
    std::printf("%s n=%d edges=%d oracle_FD F[%d]_max=%.3e W[6]_max=%.3e\n",
                label,g.n,g.edges,last-first,max_f,max_w);
}

void symmetry(Runner<double>& run, const Cell& c, const Result& y) {
    // Quaternion (1,2,3,4)/sqrt(30); flip one output axis for det=-1.
    for (int sign:{1,-1}) {
        double q[3][3]={{-20.,4.,22.},{20.,-10.,20.},{10.,28.,4.}};
        for (int i=0; i<3; ++i) for (double& x:q[i]) x*=(i==0 ? sign : 1)/30.;
        auto transform=[&](Vec& v){
            for (size_t j=0; j<v.size(); j+=3) {
                const double x=v[j], u=v[j+1], z=v[j+2];
                for (int i=0; i<3; ++i) v[j+i]=q[i][0]*x+q[i][1]*u+q[i][2]*z;
            }
        };
        auto rotated=c;
        transform(rotated.f.pos); transform(rotated.image);
        Result ref=y; transform(ref.F); ref.W.fill(0);
        for (int k=0; k<6; ++k) for (int i=0; i<3; ++i) for (int j=0; j<3; ++j)
            ref.W[k]+=q[a[k]][i]*y.W[voigt[i][j]]*q[b[k]][j];
        same(sign==1 ? "rotation" : "reflection",run(rotated),ref);
    }
    auto moved=c;
    for (size_t j=0; j<moved.f.pos.size(); ++j) moved.f.pos[j]+=0.31*(int(j%3)-1)+1.2;
    same("translation",run(moved),y);
    auto perm=c.f;
    auto ref=y;
    std::reverse(perm.sp.begin(),perm.sp.end());
    for (int i=0; i<perm.n; ++i) for (int d=0; d<3; ++d) {
        perm.pos[3*i+d]=c.f.pos[3*(perm.n-1-i)+d];
        ref.F[3*i+d]=y.F[3*(perm.n-1-i)+d];
    }
    same("permutation",run(Cell(std::move(perm),c.f.csr1.cutoff)),ref);
    if (!c.image.empty()) {
        auto wrapped=c.f;
        for (int d=0; d<3; ++d) wrapped.pos[d]+=wrapped.cell[d];
        same("periodic rewrap",run(Cell(std::move(wrapped),c.f.csr1.cutoff)),y);
    }
}

// Thousands of fixed-shape perturbations use a single production graph. The
// weight address is stable, but each launch sees the newly uploaded direction.
struct PrimalGraph {
    cudaGraphExec_t exec=nullptr;
    PrimalGraph(Runner<double>& ref, Graph g) {
        cudaStream_t stream;
        CUDA_CHECK_THROW(cudaStreamCreate(&stream));
        CUDA_CHECK_THROW(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        ref.forward(g,stream);
        cudaGraph_t graph;
        CUDA_CHECK_THROW(cudaStreamEndCapture(stream,&graph));
        CUDA_CHECK_THROW(cudaStreamDestroy(stream));
        auto status=cudaGraphInstantiate(&exec,graph,0);
        CUDA_CHECK_THROW(cudaGraphDestroy(graph));
        CUDA_CHECK_THROW(status);
    }
    ~PrimalGraph() { cudaGraphExecDestroy(exec); }
};

void mixed(const Weights& w, Runner<double>& ref, Runner<float>& fast, const Cell& c) {
    const auto g=ref.upload(c), g32=fast.upload(c);
    Result seed(g.n);
    seed.E=-0.37;
    for (int j=0; j<3*g.n; ++j) seed.F[j]=std::sin(0.7+1.23*j);
    seed.W={0.37,-0.73,0.12,0.45,-0.29,0.62};
    const Vec ge=ref.vjp(g,seed,1), gf=ref.vjp(g,seed,2), gw=ref.vjp(g,seed,4);
    const Vec sum=ref.vjp(g,seed,7,true); // previous gw must survive the second call
    const Vec all=ref.vjp(g,seed,7);
    const auto fp32=fast.vjp(g32,seed,7);
    for (int j=0; j<ref.params; ++j) {
        near("dual superposition",all[j],ge[j]+gf[j]+gw[j],1e-12);
        near("mixed adds",sum[j],gw[j]+all[j],1e-12);
    }
    Layout layout(w.config);
    // Only the selected method and species rows are populated. Demand
    // sensitivity in every block, not in every row of sparse lookups.
    int active=0;
    for (const auto& block:layout.blocks) {
        bool live=false;
        for (int j=block.offset; j<block.offset+block.rows*block.cols; ++j)
            if (ge[j]!=0 || gf[j]!=0 || gw[j]!=0) { live=true; break; }
        if (live) ++active;
        else std::fprintf(stderr,"R%d dead parameter block: %s (%d x %d)\n",
                          w.config.variant,block.name.c_str(),block.rows,block.cols);
    }
    PrimalGraph graph(ref,g);
    same("primal graph replay",ref.eval(g,graph.exec),ref.eval(g));
    double worst=0, max_rel=0;
    int count=0;
    loup_f_g1::Rng64 rng(223);
    for (const auto& block:layout.blocks) {
        const int n=block.rows*block.cols, i=block.offset;
        double norm=0, err=0;
        int peak=0;
        for (int j=0; j<n; ++j) {
            const double delta=fp32[i+j]-all[i+j];
            norm+=all[i+j]*all[i+j]; err+=delta*delta;
            if (std::abs(all[i+j])>std::abs(all[i+peak])) peak=j;
        }
        norm=std::sqrt(norm); err=std::sqrt(err);
        near(block.name+" FP32 mixed L2",err,0,5e-4*norm+1e-7);
        max_rel=std::max(max_rel,err/(5e-4*norm+1e-7));
        // One active coordinate and an independent dense sign direction per
        // block. Differentiate the gated primal, never a dual loss routine.
        Vec dir(n), trial(n);
        for (int probe=0; probe<2; ++probe) {
            if (!probe) dir[peak]=1.;
            else for (double& x:dir) x=(rng.next()&1 ? 1. : -1.)/std::sqrt(double(block.cols));
            auto project=[&](const Vec& v) { return std::inner_product(dir.begin(),dir.end(),v.begin()+i,0.); };
            const double target[]={project(ge),project(gf),project(gw)};
            double fd[3]={};
            constexpr double h=8e-4;
            for (int m:{-2,-1,1,2}) {
                for (int j=0; j<n; ++j) trial[j]=w.theta[i+j]+m*h*dir[j];
                CUDA_CHECK_THROW(cudaMemcpy(ref.theta.p+i,trial.data(),n*sizeof(double),cudaMemcpyHostToDevice));
                const auto y=ref.eval(g,graph.exec);
                const double coeff=(std::abs(m)==1 ? 8. : -1.)*(m<0 ? -1 : 1);
                fd[0]+=coeff*y.E*seed.E;
                fd[1]+=coeff*std::inner_product(y.F.begin(),y.F.end(),seed.F.begin(),0.);
                fd[2]+=coeff*std::inner_product(y.W.begin(),y.W.end(),seed.W.begin(),0.);
            }
            for (int k=0; k<3; ++k) {
                fd[k]/=12*h;
                const double scale=std::max(1e-4,std::abs(fd[k]));
                worst=std::max(worst,std::abs(target[k]-fd[k])/scale);
                near(block.name+" FD_"+"EFW"[k],target[k],fd[k],scale*1e-6);
            }
        }
        CUDA_CHECK_THROW(cudaMemcpy(ref.theta.p+i,w.theta.data()+i,n*sizeof(double),cudaMemcpyHostToDevice));
        ++count;
    }
    std::printf("mixed blocks=%d active=%d probes=%d E/F/W max_scaled_FD=%.4g FP32_max_fraction_of_limit=%.4g\n",
                count,active,2*count,worst,max_rel);
    require(active==count,"inactive mixed parameter blocks");
}

void interventions(const Weights& w, Runner<double>& run, const Cell& c, const Result& base) {
    Layout layout(w.config);
    for (const std::string path:{"dynamic","joint"}) {
        int r=w.config.variant;
        if (!(path=="dynamic" ? r==4 || r==6 : r>=5)) continue;
        if (path=="joint") {
            // With both directional projectors removed, bilinearity moves
            // CG(A_i, B_j) outside the weighted sum over j. Keep all other
            // paths (including dynamic transport) and learned weights fixed.
            const double collapsed=oracle(w,c.graph(),4,true);
            const double gap=base.E-collapsed;
            std::printf("joint directional-minus-collapsed E=%+.7e\n",gap);
            require(std::isfinite(gap) && std::abs(gap)>1e-11,
                    "joint indistinguishable from collapsed product");
        }
        auto muted=w.theta;
        for (const auto& block:layout.blocks) for (int i=1; i<=3; ++i)
            if (block.name=="transport"+std::to_string(i)+"."+path)
                std::fill_n(muted.begin()+block.offset,block.rows*block.cols,0.);
        run.theta.put(muted.data(),muted.size());
        const auto y=run(c);
        near(path+" intervention oracle E",y.E,oracle({w.config,std::move(muted)},c.graph()),1e-12);
        run.theta.put(w.theta.data(),w.theta.size());
        double diff=0;
        for (size_t j=0; j<y.F.size(); ++j) diff=std::max(diff,std::abs(y.F[j]-base.F[j]));
        std::printf("mute=%s dE=%+.6g max_dF=%.6g\n",path.c_str(),y.E-base.E,diff);
        require(diff>1e-13,"no force response to muting "+path);
    }
}

// The only bridge is -4 -> 0 -> +4. Each C3 triangle sees only its own
// axial site and triangle. Scalar communication cannot convey its phase.
void torsion(Weights& w, Runner<double>& run, int head) {
    const auto& cfg=w.config;
    auto bridge=[&](double phi){
        Vec x={0,0,-4, 0,0,0, 0,0,4};
        for (int s:{-1,1}) for (int k=0; k<3; ++k) {
            const double t=2*pi*k/3+(s>0 ? phi : 0.);
            x.insert(x.end(),{2*std::cos(t),2*std::sin(t),7.*s});
        }
        for (double& v:x) v*=cfg.cutoff/6;
        auto f=molecule(cfg,head,std::move(x));
        std::fill(f.sp.begin()+3,f.sp.end(),0);
        return Cell(std::move(f),cfg.cutoff);
    };
    const double angle=pi/7;
    auto c=bridge(angle);
    const auto y=run(c);
    const auto& x=c.f.pos;
    auto torque=[&](int i) {
        double t=0;
        for (int j=i; j<i+3; ++j) t+=x[3*j]*y.F[3*j+1]-x[3*j+1]*y.F[3*j];
        return t;
    };
    const double right=torque(6);
    const double fd=-derivative([&](double h){return oracle(w,bridge(angle+h).graph());},0.004);
    near("C3 action/reaction",right,-torque(3),1e-12);
    near("C3 oracle torque",right,fd,std::max(1e-11,1e-6*std::abs(fd)));
    near("C3 phase period",run(bridge(angle+2*pi/3)).E,y.E,1e-12);
    const double gap=run(bridge(0)).E-run(bridge(pi/3)).E;
    const double masked=oracle(w,bridge(0).graph(),2);
    for (double phi:{angle,pi/3})
        near("C3 |m|<=2 leakage",oracle(w,bridge(phi).graph(),2),masked,1e-12);
    std::printf("C3 E(0)-E(pi/3)=%+.7e torque=%+.7e oracle=%+.7e masked_phase_invariant=yes\n",gap,right,fd);
    if (cfg.variant<=2) {
        near("scalar C3 leakage",right,0,1e-12);
        near("scalar C3 phase",gap,0,1e-12);
    } else {
        require(std::abs(right)>1e-12 && std::abs(gap)>1e-12,"unresolved C3 bridge torque or energy");
        require(right*fd>0,"C3 torque sign disagrees with phase derivative");
    }
}

// Change D in A--B--C--D without changing either A's or B's first shell.
// With only local readouts the force at A cannot respond. Test both ends.
void propagation(const Config& cfg, Runner<double>& run, int head) {
    auto chain=molecule(cfg,head,{0,0,0, .52,.08,.04, 1.05,.14,-.04, 1.60,.14,.12});
    for (double& x:chain.pos) x*=cfg.cutoff;
    const auto ref=run(Cell(chain,cfg.cutoff));
    for (int i:{0,3}) {
        auto shifted=chain;
        shifted.pos[3*i+1]+=0.06*cfg.cutoff;
        const auto y=run(Cell(std::move(shifted),cfg.cutoff));
        double response=0;
        for (int j=3*(3-i); j<3*(4-i); ++j)
            response=std::max(response,std::abs(ref.F[j]-y.F[j]));
        std::printf("chain moved=%d opposite_dF=%.6g\n",i,response);
        if (cfg.variant==1) near("nonlocal leakage",response,0,1e-12);
        else require(response>1e-13,"missing interatomic propagation");
    }
}
void boundaries(const Weights& w, Runner<double>& run, int head) {
    const auto& cfg=w.config;
    const auto rc=cfg.cutoff;
    auto atom=molecule(cfg,head,{0,0,0});
    auto empty=Cell(molecule(cfg,head,{}),rc);
    same("empty",run(empty),Result(0));
    Result seed(0); seed.E=1; seed.W.fill(1);
    auto grad=run.vjp(run.upload(empty),seed,5);
    for (double x:grad) near("empty VJP",x,0,0);
    auto one=Cell(atom,rc);
    Result iso(1); iso.E=oracle(w,one.graph());
    same("isolated",run(one),iso);
    // Six equivalent axial neighbors: the central force, transverse forces
    // and shear must vanish even at a symmetry-degenerate environment.
    auto oct=molecule(cfg,head,Vec(21,0));
    std::fill(oct.sp.begin(),oct.sp.end(),0);
    for (int j=0; j<6; ++j) oct.pos[3*(1+j)+j/2]=(j%2 ? -1 : 1)*rc*.76;
    const auto shell=run(Cell(std::move(oct),rc));
    for (int j=0; j<3; ++j) {
        near("symmetric center",shell.F[j],0,1e-12);
        near("symmetric stress",shell.W[j],shell.W[0],1e-12);
        near("symmetric shear",shell.W[3+j],0,1e-12);
    }
    for (int j=0; j<6; ++j) for (int d=0; d<3; ++d)
        near("equivalent neighbors",shell.F[3*(1+j)+d],d==j/2 ? (j%2 ? -1 : 1)*shell.F[3] : 0.,1e-12);
    // A molecule plus a disconnected atom must be additive, including
    // residual atomic energies; the isolated row follows nonempty CSR rows.
    auto pair=molecule(cfg,head,{0,0,0, 1.17,-0.8,0.24});
    auto total=run(Cell(pair,rc));
    pair.pos.insert(pair.pos.end(),{0,0,2*rc}); pair.sp.push_back(0); ++pair.n;
    total.F.resize(9); total.E+=iso.E;
    same("disconnected",run(Cell(std::move(pair),rc)),total);
    // Keep an edge in the skin at and outside rc; compare with actual removal.
    auto point=[&](double d,double skin) {
        return run(Cell(molecule(cfg,head,{0,0,0, d,0,0}),rc+skin));
    };
    const auto outside=point(rc+0.01,0);
    same("skin",point(rc+0.01,0.02),outside);
    same("cutoff",point(rc,0.02),outside);
    const auto far=point(rc-0.01,0), close=point(rc-0.001,0);
    near("cutoff E",close.E,outside.E,0.02*std::abs(far.E-outside.E)+1e-12);
    near("cutoff F",close.F[0],0,0.03*std::abs(far.F[0])+1e-12);
    near("cutoff W",close.W[0],0,0.03*std::abs(far.W[0])+1e-12);
    // At zero learned parameters the explicit offsets alone survive for
    // separated atoms; check that a previous graph's activations do not leak.
    CUDA_CHECK_THROW(cudaMemset(run.theta.p,0,run.params*sizeof(double)));
    Result offsets(2);
    for (int i=0; i<2; ++i) offsets.E+=cfg.e0[head*cfg.species.size()+i%cfg.species.size()];
    same("zero parameters",point(rc+0.01,0),offsets);
    run.theta.put(w.theta.data(),w.theta.size());
    // Collapse an existing edge, not its topology: a new CSR would omit it.
    // Start from finite buffers so a skipped write cannot look like rejection.
    Cell clash(molecule(cfg,head,{0,0,0, 1,0,0}),rc);
    clash.f.pos[3]=0;
    auto g=run.upload(clash);
    double fields[13]={};
    run.out.put(fields,13);
    run.engine.evaluate(g,run.theta.p,{run.out.p,run.out.p+7,run.out.p+1});
    run.out.get(fields,13);
    for (double value:fields) require(!std::isfinite(value),"coincident atoms returned finite E/F/W");
    CUDA_CHECK_THROW(cudaMemset(run.grad.p,0,run.params*sizeof(double)));
    double energy_seed=1.;
    run.engine.mixed(g,run.theta.p,{run.out.put(&energy_seed,1),nullptr,nullptr},run.grad.p);
    run.grad.get(grad.data(),grad.size());
    require(std::any_of(grad.begin(),grad.end(),[](double x){return !std::isfinite(x);}),
            "coincident atoms returned finite mixed gradient");
}

void synthetic(Weights& w, int head) {
    auto& cfg=w.config;
    const double rc=cfg.cutoff;
    Runner<double> run(w,9,80);
    Runner<float> fast(w,9,80);
    // An asymmetric periodic chain with two images of each self, distinct
    // image replicas of neighbors, and a skew cell to exercise all shears.
    auto f=molecule(cfg,head,{0.12,0.25,0.32, 1.9,-0.27,0.76, 0.07,2.1,-0.53, 0.5,-1.7,-1.83});
    f.pbc[0]=1;
    f.cell[0]=0.68*rc; f.cell[1]=0.17*rc; f.cell[2]=-0.19*rc;
    f.vol=std::abs(loup_f_g1::det3x3(f.cell));
    Cell c(f,rc);
    auto y=run(c);
    derivatives("periodic",w,c,y);
    precision("periodic",fast(c),y,f.vol);
    symmetry(run,c,y);
    interventions(w,run,c,y);
    // An isolated cell with a sub-angstrom pair and no image array.
    f.pbc[0]=0; f.pos[3]=0.72;
    Cell contact(f,rc);
    y=run(contact);
    derivatives("contact",w,contact,y);
    precision("contact",fast(contact),y,f.vol);
    symmetry(run,contact,y);
    f.pbc[0]=1; f.n=1; f.pos.resize(3); f.sp.resize(1);
    Cell self(f,rc);
    y=run(self);
    derivatives("self",w,self,y);
    for (double x:y.F) near("self-image net force",x,0,1e-13);
    boundaries(w,run,head);
    propagation(cfg,run,head);
    // E0 is constant w.r.t. parameters and torsion. Remove it in both primal
    // and oracle before differencing; the separate parity checks above use it.
    auto offsets=std::move(cfg.e0);
    cfg.e0.assign(offsets.size(),0.);
    Runner<double> residual(w,9,80);
    // Prefer small-core species to minimize cancellation in the mixed FD.
    std::vector<int> species(cfg.species.size());
    std::iota(species.begin(),species.end(),0);
    std::stable_sort(species.begin(),species.end(),[&](int i,int j) {
        return loup_f_g1::kCovRad[cfg.species[i]] < loup_f_g1::kCovRad[cfg.species[j]];
    });
    for (int i=0; i<c.f.n; ++i) c.f.sp[i]=species[i%species.size()];
    mixed(w,residual,fast,c);
    torsion(w,residual,head);
    cfg.e0=std::move(offsets);
}

void fixture(Weights& w, int head, const std::string& file, int frame) {
    auto frames=loup_f_g1::load_extxyz(file);
    require(frame>=0 && frame<int(frames.size()),"frame out of range");
    auto& f=frames[frame];
    f.head_id=head;
    for (int z:f.Z) f.sp.push_back(w.config.element(z));
    // Include a skin to keep the graph fixed through each FD stencil.
    Cell c(std::move(f),w.config.cutoff+0.02);
    auto g=c.graph();
    Runner<double> ref(w,g.n,std::max(1,g.edges),false);
    Runner<float> fast(w,g.n,std::max(1,g.edges),false);
    const auto y=ref(c);
    derivatives("geometry",w,c,y,true);
    precision("geometry",fast(c),y,c.f.vol);
    symmetry(ref,c,y);
}

int number(const std::string& arg) {
    size_t pos;
    int x=std::stoi(arg,&pos);
    require(pos==arg.size(),"invalid integer: "+arg);
    return x;
}
} // namespace

int main(int argc, char** argv) try {
    int variant=0, frame=0;
    bool full=false;
    std::string checkpoint, xyz, head;
    for (int i=1; i<argc; ++i) {
        std::string key=argv[i];
        if (key=="--full") { full=true; continue; }
        require(++i<argc,"missing value for "+key);
        if (key=="--variant") {
            variant=number(argv[i]);
            require(variant>=1 && variant<=6,"expected --variant 1..6");
        } else if (key=="--checkpoint") checkpoint=argv[i];
        else if (key=="--head") head=argv[i];
        else if (key=="--xyz") xyz=argv[i];
        else if (key=="--frame") frame=number(argv[i]);
        else throw std::runtime_error("unknown argument: "+key);
    }
    if (!checkpoint.empty()) {
        require(!variant && !full,"checkpoint determines variant and widths");
        auto w=f3r::Weights::load(checkpoint);
        const auto& c=w.config;
        require(!head.empty() || c.heads.size()==1,"select --head NAME");
        int h=head.empty() ? 0 : c.head(head);
        std::printf("checkpoint=%s R%d head=%s width=%d rank=%d widths=%d,%d,%d,%d,%d chemical=%d cutoff=%.17g\n",
                    checkpoint.c_str(),c.variant,c.heads[h].c_str(),c.width[0],c.rank,
                    c.width[0],c.width[1],c.width[2],c.width[3],c.width[4],c.chemical,c.cutoff);
        if (xyz.empty()) synthetic(w,h);
        else fixture(w,h,xyz,frame);
    } else {
        require(xyz.empty() && head.empty() && frame==0,"geometry and head selection require --checkpoint");
        for (int r=1; r<=6; ++r) {
            if (variant && variant!=r) continue;
            f3r::Config c;
            c.variant=r;
            if (!full) c.narrow();
            c.species={8,6,7}; c.heads={"A","B"}; c.e0={0.3,-1.1,0.72,-0.27,0.33,-0.45};
            f3r::Weights w{c,f3r::Layout(c).initialize(20261217)};
            std::printf("R%d %s numerical smoke only (initialized parameters)\n",r,full ? "full" : "narrow");
            synthetic(w,1);
        }
    }
    std::puts("F3R numerical checks PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"F3R numerical checks FAIL: %s\n",e.what());
    return 1;
}
