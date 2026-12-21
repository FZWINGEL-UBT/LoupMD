// SPDX-License-Identifier: GPL-2.0-only
#pragma once
// Included by f4_check.cu after the shared trained FP64 checks. Do not infer
// learned sensitivity from a geometric distinction: report both independently.
namespace f4qa {
namespace adversarial {
constexpr double pi=3.14159265358979323846;

void equivalent(const char* name,const Prediction& a,const Prediction& b) {
    const double e=magnitude(a.e-b.e),f=maxdiff(a.f,b.f),w=maxdiff(a.w,b.w);
    std::printf("invariance=%s E=%.12g F=%.12g W=%.12g",name,e,f,w);
    gate(e<1e-12 && f<1e-12 && w<1e-11);
}

void invariance(Probe& p) {
    // Dense orthogonal maps including reflections, with the *cell* transformed
    // too. Then isolate permutation and lattice wrapping from each other.
    Frame f=fixture();
    prepare(p,f,0);
    auto y=p.predict();
    symmetry(p,f,y);
    for (int test=0;test<3;++test) {
        Frame g=f;
        Prediction expected=y;
        for (int i=0;i<f.n;++i) {
            int j=test==2?(i+3)%f.n:i;
            g.Z[i]=f.Z[j]; g.sp[i]=f.sp[j];
            for (int k=0;k<3;++k) {
                double d=0;
                if (test==0) d=.417-.73*k;
                if (test==1) for (int a=0;a<3;++a) d+=((2*i+a)%5-2)*f.cell[3*a+k];
                g.pos[3*i+k]=f.pos[3*j+k]+d;
                expected.f[3*i+k]=y.f[3*j+k];
            }
        }
        p.geometry(g);
        equivalent(test==0?"translation":test==1?"images":"permutation",expected,p.predict());
    }

    Frame a=cluster({14,8,8},{0,0,0, 1.8,.12,0, -.38,1.63,.37});
    Frame b=cluster({22,38},{10,.04,-.5, 11.6,1.3,-1.7});
    Frame both=a;
    both.Z.insert(both.Z.end(),b.Z.begin(),b.Z.end());
    both.pos.insert(both.pos.end(),b.pos.begin(),b.pos.end());
    both.n+=b.n;
    auto x=check_frame(p,a,0),z=check_frame(p,b,0);
    x.e+=z.e;
    x.f.insert(x.f.end(),z.f.begin(),z.f.end());
    for (int k=0;k<6;++k) x.w[k]+=z.w[k];
    equivalent("disconnected",x,check_frame(p,both,0));
}

void compressed(Probe& p) {
    // Many images of BOTH species; the independent ridge dual solves in
    // neighbor space, so use a smaller (still >64 neighbors) ridge fixture.
    const int arm=variant(p);
    const bool ridge=arm==3 || arm==4 || arm==6 || arm==8;
    const double d=ridge?2.75:1.86;
    Frame f=cluster({8,14},{0,0,0,.43*d,.39*d,.47*d});
    const Mat cell={d,.08,-.13, .02,d,.11, -.09,.04,d};
    std::copy(cell.begin(),cell.end(),f.cell);
    check_frame(p,f,0);
    const auto& g=f.csr1.cutoff>=f.csr2.cutoff?f.csr1:f.csr2;
    const int degree=g.row[1],self=int(std::count(g.col.begin(),g.col.begin()+degree,0));
    std::printf("compression neighbors=%d self=%d others=%d",degree,self,degree-self);
    gate(degree>(ridge?64:256) && self>1 && degree-self>1);
}

// Two equal-radius arms: the l=1 and l=2 trained powers recover their
// pair P_l after removing the two diagonal terms. On a quadratic the
// secant across [-2/3,0] is exactly the derivative at the tetrahedral angle.
void alias(Probe& p) {
    double old[3],repaired[3];
    for (int i=0;i<3;++i) {
        const double t=-i/3.,r=4.4;
        Frame f=cluster({14,8,8},{0,0,0, r,0,0, r*t,r*std::sqrt(1-t*t),0});
        check_frame(p,f,0);
        const auto ref=reference(p,f);
        const auto& edge=ref.site[0].edges.at(0);
        double u=edge.weight[1].v,v=edge.weight[0].v;
        double p1=32*activation(p,false,0,80)/(u*u)-1;
        double p2=32*activation(p,false,0,81)/(v*v)-1;
        old[i]=(1+p1+p2)/3;
        repaired[i]=(13+12*p1+2*p2)/27;
        std::printf("two_bonds cos=%.12g P1=%.12g P2=%.12g",t,p1,p2);
        gate(magnitude(p1-t)<1e-12 && magnitude(p2-(3*t*t-1)/2)<1e-12);
    }
    double a=1.5*(old[0]-old[2]),b=1.5*(repaired[0]-repaired[2]);
    std::printf("tetrahedral slope_equal=%.12g slope_monotone=%.12g",a,b);
    gate(magnitude(a)<1e-12 && magnitude(b-10./27)<1e-12);
}

void prisms(Probe& p) {
    // Radius 5.5 excludes all rim-rim edges and all 4.2 A communication.
    // Both have zero dipole and quadrupole. The staggered shell is octahedral.
    double energy[5];
    for (int twist=0;twist<=4;++twist) {
        const double phi=twist*pi/12;
        Values pos={0,0,0};
        double h=5.5/std::sqrt(3.),r=h*std::sqrt(2.);
        for (int i=0;i<6;++i) {
            double t=2*(i%3)*pi/3+(i/3)*phi;
            pos.insert(pos.end(),{r*std::cos(t),r*std::sin(t),i<3?h:-h});
        }
        Frame f=cluster({22,8,8,8,8,8,8},std::move(pos));
        energy[twist]=check_frame(p,f,0).e;
        auto ref=reference(p,f);
        require(ref.site[0].edges.size()==6,"missing prism edge");
        for (int j=1;j<=6;++j) require(ref.site[j].edges.size()==1,"unexpected prism edge");
        double w=ref.site[0].edges.front().weight[1].v;
        double l3=64*activation(p,false,0,82)/(w*w);
        double chi=ref.site[0].edges.front().chi.v;
        double l4=64*activation(p,false,0,83)/(chi*chi);
        // Sum P_l over all 36 ordered pairs. Cross-ring dot products are
        // (2*cos(phi+2*pi*j/3)-1)/3 with multiplicity six for each j.
        double c=std::cos(3*phi);
        std::printf("prism angle=%.12g Y3_power=%.12g Y4_power=%.12g E=%.12g",phi,l3,l4,energy[twist]);
        gate(magnitude(activation(p,false,0,80))<1e-24 && magnitude(activation(p,false,0,81))<1e-24 &&
             magnitude(l3-10*(1+c)/3)<1e-11 && magnitude(l4-(119-70*c)/9)<1e-11);
    }
    std::printf("prism_minus_octahedron_E=%.12g\n",energy[0]-energy[4]);
}

void cube(Probe& p) {
    // Reverse the colors of the eight corners while keeping a fixed query
    // along (+++). The parity pattern cancels through l=2. Its projection
    // sum sign(xyz)*P3(query.corner)=40/9, so the change in normalized
    // power is 2*(40/9)/64 times the query and color-difference weights.
    double power[2],energy[2],expected=0;
    double support[2]={},support_delta=0,even=0,odd=0;
    std::array<double,8> contrast{};
    const int arm=variant(p);
    const bool banks=arm==2 || arm==5 || arm==7;
    std::array<double,80> raw{};
    double leak=0;
    for (int flip=0;flip<2;++flip) {
        double r=3.75/std::sqrt(3.),q=1.83/std::sqrt(3.);
        Values pos={0,0,0,q,q,q};
        std::vector<int> z={14,38};
        for (int i:{-1,1}) for (int j:{-1,1}) for (int k:{-1,1}) {
            pos.insert(pos.end(),{i*r,j*r,k*r});
            z.push_back((i*j*k>0)!=bool(flip)?22:8);
        }
        Frame f=cluster(std::move(z),std::move(pos));
        energy[flip]=check_frame(p,f,0).e;
        power[flip]=activation(p,false,0,82);
        const auto ref=reference(p,f);
        const auto& s=ref.site[0];
        require(s.edges.size()==9,"missing cube corner or query");
        if (!flip) {
            double wq=0,plus=0,minus=0;
            for (const auto& e:s.edges) {
                double w=e.weight[1].v;
                if (e.j==1) wq=w;
                else if (f.Z[e.j]==22) plus=w;
                else minus=w;
            }
            expected=5*wq*(plus-minus)/36;
            support_delta=8*(plus-minus)/9;
        }
        // Only the cubic term survives the parity sum for the actual query.
        // check_frame also matches each resulting GPU packet to this oracle.
        if (banks) for (const auto& e:s.edges) if (e.j==1) {
            double rho=e.rho[1].v;
            support[flip]=rho/(1-rho);
            if (!flip) support_delta*=1-e.query[1].v;
            for (int i=0;i<8;++i) {
                if (!flip) contrast[i]=e.contrast[i].v;
                else {
                    double& delta=i<4?even:odd;
                    delta=std::max(delta,magnitude(contrast[i]-e.contrast[i].v));
                }
            }
        }
        for (int i=0;i<80;++i) {
            if (!flip) raw[i]=s.x[i].v;
            else leak=std::max(leak,magnitude(raw[i]-s.x[i].v));
        }
    }
    double delta=power[0]-power[1];
    std::printf("alternating_cube raw_leak=%.12g delta_Y3=%.12g expected=%.12g delta_E=%.12g",leak,delta,expected,energy[0]-energy[1]);
    gate(leak<1e-12 && magnitude(delta-expected)<1e-12);
    if (banks) {
        double d=support[0]-support[1];
        std::printf("cube_query delta_D=%.12g expected=%.12g even_J=%.12g odd_J=%.12g",d,support_delta,even,odd);
        gate(magnitude(d-support_delta)<1e-12 && even<1e-12);
    }
}

// B,D, optional C, then n oxygens per end. For n=1,2 all and only
// terminal-parent and parent-center bonds exist, with both cutoffs. The
// 3/4-fold probes instead put the parents in direct communication: only
// a projected overlap of degree >= n can carry the relative orientation.
Frame twisted(int n,double theta) {
    const bool chain=n<=2;
    const double b=chain?3.3:1.8,x=chain?5.4:4.6,r=chain?3.1:2.3;
    std::vector<int> z={22,22};
    Values pos={-b,0,0,b,0,0};
    if (chain) { z.push_back(38); pos.insert(pos.end(),{0,0,0}); }
    for (int side:{-1,1}) for (int k=0;k<n;++k) {
        const double t=2*pi*k/n+(side>0?theta:0);
        z.push_back(8);
        pos.insert(pos.end(),{side*x,r*std::cos(t),r*std::sin(t)});
    }
    return cluster(std::move(z),std::move(pos));
}

void torsion(Probe& p,int n) {
    const int arm=variant(p);
    const bool chain=n<=2,transverse=chain && arm>=5 && arm<=7;
    const bool null=chain?!transverse:arm!=8;
    double initial=0,spin[2]={},overlap[3]={};
    for (int step=0;step<3;++step) {
        const double theta=step*pi/(2*n);
        Frame f=twisted(n,theta);
        const auto y=check_frame(p,f,0);
        const auto& g=f.csr1.cutoff>=f.csr2.cutoff?f.csr1:f.csr2;
        for (int i=0;i<2;++i) {
            require(g.row[i+1]-g.row[i]==n+1,"unexpected torsion coordination");
            for (int e=g.row[i];e<g.row[i+1];++e) {
                int j=g.col[e];
                require(j==(chain?2:1-i) || (j>=f.n-2*n && (j-(f.n-2*n))/n==i),
                        "torsion sees opposite group");
            }
        }
        if (chain) require(int(g.col.size())==4+4*n,"unexpected four-edge path");
        double tau[2]={};
        for (int j=0;j<2*n;++j) {
            int k=3*(f.n-2*n+j);
            tau[j/n]+=f.pos[k+1]*y.f[k+2]-f.pos[k+2]*y.f[k+1];
        }
        if (!step) initial=y.e;
        std::printf("torsion n=%d angle=%.12g delta_E=%.12g torque=%.12g balance=%.12g",
                    n,theta,y.e-initial,tau[1],tau[0]+tau[1]);
        gate(magnitude(tau[0]+tau[1])<1e-11 &&
             (!null || (magnitude(tau[1])<1e-11 && magnitude(y.e-initial)<1e-11)));

        if (transverse) {
            // At zero twist the two incoming fields coincide. Therefore the
            // isolated cross term is half their pooled power at zero, times
            // cos(m*theta). A paired terminal has zero spin-1 component.
            for (int k=0;k<2;++k) {
                double norm=activation(p,true,2,120+k),cross=activation(p,true,2,122+k);
                if (!step) spin[k]=norm/2;
                double target=spin[k]*std::cos((k+1)*theta);
                double err=magnitude(cross-target);
                std::printf("center spin=%d pooled=%.12g cross=%.12g expected=%.12g",k+1,norm,cross,target);
                if (n==2 && !k) gate(magnitude(norm)+magnitude(cross)<1e-24);
                else gate(spin[k]>0 && err<1e-10*spin[k] && magnitude(norm-cross-spin[k])<1e-10*spin[k]);
            }
        } else if (!chain && arm==8) {
            // The projected degree-n overlap removes m=0. Only m=±n
            // survives the terminal ring, so its midpoint is the mean.
            overlap[step]=activation(p,true,0,n-1);
            if (step==2) {
                double d=overlap[0]-overlap[2],err=magnitude(overlap[0]+overlap[2]-2*overlap[1]);
                std::printf("alignment n=%d delta_scalar=%.12g midpoint_error=%.12g",n,d,err);
                gate(err<1e-12);
            }
        }
        if (step==1) {
            // Independent central angular derivative of exactly the learned
            // energy (the radial core and atomic references are constant).
            auto energy=[&](double dt) {
                for (int j=0;j<n;++j) {
                    const double a=theta+dt+2*pi*j/n;
                    const int k=3*(f.n-n+j);
                    f.pos[k+1]=(chain?3.1:2.3)*std::cos(a);
                    f.pos[k+2]=(chain?3.1:2.3)*std::sin(a);
                }
                return p.energy(f);
            };
            const double h=.006;
            const double slope=(8*(energy(h/2)-energy(-h/2))-(energy(h)-energy(-h)))/(6*h);
            std::printf("torsion n=%d torque_FD=%.12g error=%.12g",n,-slope,tau[1]+slope);
            gate(magnitude(tau[1]+slope)<5e-11+1e-6*magnitude(slope));
        }
    }
}

} // namespace adversarial

void geometry_suite(Probe& p) {
    adversarial::invariance(p);
    adversarial::compressed(p);
    adversarial::alias(p);
    adversarial::prisms(p);
    adversarial::cube(p);
    for (int n=1;n<=4;++n) adversarial::torsion(p,n);
}
} // namespace f4qa
