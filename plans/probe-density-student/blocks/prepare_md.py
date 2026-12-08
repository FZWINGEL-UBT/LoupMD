from pathlib import Path
import shutil
import sys

root=Path(__file__).resolve().parent
src=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root.parent.parent/"src/train/loupt"
work=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else root/"native"
work.mkdir(exist_ok=True)
def replace(txt,old,new):
    if txt.count(old)!=1:
        raise ValueError(f"Native hook appears {txt.count(old)} times: {old}")
    return txt.replace(old,new)
shutil.copyfile(src/"loupt.cu",work/"loupt.cu")
md=(src/"loupt_ws_md.cuh").read_text()
md=replace(md,"namespace ws {","namespace ws {\nnamespace molecule_trial { void start(const WsLaunchCtx&,const std::vector<int>&,const std::vector<int>&,bool); void refresh(const WsLaunchCtx&,int); void bypass(bool); void finish(); }")
md=replace(md,"    const WsLaunchCtx saved_ctx = ctx;","    molecule_trial::start(ctx, wl.perm, Z_atom, need_csr2);\n    const WsLaunchCtx saved_ctx = ctx;")
anchor="    };\n\n    // Pure-GPU (graph-capturable!) L1-only rebuild emitter"
md=replace(md,anchor,"        molecule_trial::refresh(ctx, il2_cap);\n"+anchor)
md=replace(md,"    ctx = saved_ctx;","    molecule_trial::finish();\n    ctx = saved_ctx;")
at="    double max_df = 0.0, ss_df = 0.0;"
dump='''    if (const char* path = std::getenv("LOUPT_MOL_STEP0_FILE")) {
        FILE* file=std::fopen(path,"wb");
        if(!file || std::fwrite(Fs_gpu.data(),sizeof(float),Fs_gpu.size(),file)!=Fs_gpu.size())
            throw std::runtime_error("failed to write identical-initial-state force fixture");
        std::fclose(file);
    }
    if(std::getenv("LOUPT_MOL_DIRECT") && std::atoi(std::getenv("LOUPT_MOL_DIRECT"))==1) {
        std::vector<float> stock(Fs_gpu.size()), repeated(Fs_gpu.size());
        molecule_trial::bypass(true);
        auto evaluate = [&](std::vector<float>& F) {
            run_k(false); run_zbl_red(); CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(F.data(),ctx.Fs,F.size()*sizeof(float),cudaMemcpyDeviceToHost));
        };
        evaluate(stock); evaluate(repeated);
        double diff=0,maxdiff=0,repeat=0; int num=0;
        for(int i=0;i<Np;++i) if(wl.perm[i]>=0) for(int c=0;c<3;++c) {
            int j=3*i+c;
            double a=1e3*(double(Fs_gpu[j])-stock[j]), b=1e3*(double(repeated[j])-stock[j]);
            diff+=a*a; repeat+=b*b; maxdiff=std::max(maxdiff,std::abs(a)); ++num;
        }
        std::printf("MOLECULE_SAME_LIST n=%d rms_mev=%.9g max_mev=%.9g repeated_stock_rms_mev=%.9g\\n",
                    num,std::sqrt(diff/num),maxdiff,std::sqrt(repeat/num));
        molecule_trial::bypass(false);
        run_k(false); run_zbl_red(); CK(cudaStreamSynchronize(st));
    }
'''
md=replace(md,at,dump+at)
(work/"loupt_ws_md.cuh").write_text(md)
part=(src/"loupt_ws_part.cu").read_text()
part=replace(part,"namespace ws {","namespace ws {\nnamespace molecule_trial { bool forward(const WsLaunchCtx&); }")
hook="            k_ws_b2r_gather_f16<CMV, CVV, 128, SPB, CQV, STV, DQB, EFGV>"
part=replace(part,hook,"            if constexpr(CMV==2 && CVV==1 && SPB && CQV==0 && STV==2 && !DQB && EFGV==0) { if(molecule_trial::forward(x)) return; }\n"+hook)
(work/"part.cu").write_text(part)
