// SPDX-License-Identifier: GPL-2.0-only
// CPU audit only. Parse exactly as the frozen Gate 1 trainer does, including
// fresh vocabulary discovery on G and strict vocabulary reuse on S and L.
#include "common/extxyz_dataset.hpp"
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace loup_f_g1;
namespace {
constexpr int base=315276, ordinary=1474560, tail=229325, total=base+ordinary+tail;
constexpr int samples=1048576, replay=65536;
constexpr uint64_t basis=14695981039346656037ULL, prime=1099511628211ULL;
constexpr char arms[]="GSL";
constexpr const char* heads[]={"matpes","omat24"};

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct Entry {
    uint64_t uid=basis;
    int n;
    bool low;
    double w[3];
};

std::vector<Entry> read_index(const std::string& path) {
    std::ifstream input(path);
    std::string line;
    std::getline(input,line);
    check(line=="head,index,block,frame,uid,parent,sites,low_eligible,strict_drop,G,S,L","index header");
    std::vector<Entry> rows(total);
    for (int i=0;i<total;++i) {
        check(bool(std::getline(input,line)),"short TRAIN index");
        std::array<std::string,12> col;
        size_t pos=0;
        for (size_t j=0;j<col.size();++j) {
            size_t end=line.find(',',pos);
            check((end==line.npos)==(j+1==col.size()),"wrong column count");
            col[j]=line.substr(pos,end-pos);
            pos=end+1;
        }
        auto& row=rows[i];
        check(col[0]==heads[i>=base] && std::stoi(col[1])==(i<base?i:i-base) && !col[4].empty(),"index order");
        for (unsigned char ch:col[4]) row.uid=(row.uid^ch)*prime;
        row.n=std::stoi(col[6]);
        row.low=col[7]=="1";
        check(row.low || col[7]=="0","invalid low indicator");
        for (int a=0;a<3;++a) check(parse_strict_double(col[9+a],row.w[a]) && row.w[a]>0,"invalid frame weight");
        for (int a=1;a<3;++a)
            check(row.w[0]==1 ? row.w[a]>=.5 && row.w[a]<=2 : row.w[a]==row.w[0],"changed downweight or factor outside limits");
    }
    check(!std::getline(input,line),"extra TRAIN index rows");
    return rows;
}

void parse(const std::string& root,const std::vector<Entry>& rows) {
    Vocab vocab;
    int down[2]={}, changed[3]={};
    for (int a=0;a<3;++a) for (int h=0;h<2;++h) {
        std::vector<Frame> frames;
        std::string err, path=root+"/"+arms[a]+"/"+heads[h]+".xyz";
        if (!read_extxyz_checked(path,vocab,heads[h],1.,a==0,frames,&err,8)) throw std::runtime_error(err);
        check(int(frames.size())==(h?total-base:base),path+": count");
        for (int i=0;i<int(frames.size());++i) {
            const Frame& f=frames[i];
            const Entry& row=rows[i+(h?base:0)];
            if (!(f.head_id==h && f.head_name==heads[h] && f.n==row.n && f.has_E && f.has_F && f.has_S &&
                  f.vol>1e-9 && f.weight==row.w[a] && float(f.weight)>0 && std::isfinite(float(f.weight))))
                throw std::runtime_error(path+": label or weight mismatch at "+std::to_string(i));
            if (!a) down[h]+=f.weight!=1;
            changed[a]+=float(f.weight)!=float(row.w[0]);
            int quiet=0;
            if (!h) for (int j=0;j<f.n;++j) {
                const double* v=&f.F[3*j];
                quiet+=v[0]*v[0]+v[1]*v[1]+v[2]*v[2]<.25;
            }
            check((2*quiet>=f.n)==row.low,"low-force classification");
        }
        std::cerr<<path<<": "<<frames.size()<<" native rows verified\n";
    }
    check(vocab.S==83 && vocab.n_heads==2 && down[0]==117 && down[1]==27264 && changed[1] && changed[2],"unexpected coverage or base weights");
    for (int z:vocab.sp_z) std::cerr<<z<<' ';
    std::cerr<<'\n';
}

struct Mass {
    int count=0,atoms=0;
    double w=0,w2=0,nw=0;
    void add(const Entry& row,int a) {
        // FP32 frame weights as uploaded by DevBatch<float>, accumulated in FP64.
        const double weight=float(row.w[a]);
        ++count; atoms+=row.n; w+=weight; w2+=weight*weight; nw+=row.n*weight;
    }
};

// Independent replay of BalancedDraw: low and ordinary pools retain the prior
// epoch's permutations. Required rows return to file order before every draw.
void audit(const std::vector<Entry>& rows,int seed) {
    std::vector<int> low,pool(ordinary),batch(samples);
    for (int i=base-1;i>=0;--i) if (rows[i].low) low.push_back(i);
    check(low.size()==132598,"low pool size");
    std::iota(pool.rbegin(),pool.rend(),base);
    Rng64 rng(seed+777);
    for (int epoch=1;epoch<=24;++epoch) {
        shuffle_indices(low,rng);
        shuffle_indices(pool,rng);
        auto it=std::copy_n(low.begin(),replay,batch.begin());
        std::iota(it,it+base,0); it+=base;
        std::iota(it,it+tail,base+ordinary); it+=tail;
        std::copy(pool.end()-(batch.end()-it),pool.end(),it);
        shuffle_indices(batch,rng);
        uint64_t draw=basis,uid=basis;
        Mass mass[3][2];
        for (int i:batch) {
            const auto& row=rows[i];
            draw=(draw^uint64_t(i))*prime;
            uid=(uid^row.uid)*prime;
            for (int a=0;a<3;++a) mass[a][i>=base].add(row,a);
        }
        for (int a=0;a<3;++a) for (int h=0;h<2;++h) {
            const auto& m=mass[a][h];
            std::cout<<seed<<','<<epoch<<','<<arms[a]<<','<<heads[h]<<','<<std::hex<<std::setfill('0')
                     <<std::setw(16)<<draw<<','<<std::setw(16)<<uid<<std::dec<<','<<m.count<<','<<m.atoms
                     <<','<<m.w<<','<<m.w2<<','<<m.nw<<','<<m.w*m.w/m.w2<<'\n';
        }
    }
}
} // namespace

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    const std::string root=argv[1];
    const auto rows=read_index(root+"/index.csv");
    parse(root,rows);
    std::cout<<std::setprecision(17)<<"seed,epoch,arm,head,draw,uid_fnv,frames,atoms,sum_w,sum_w2,sum_nw,presentation_ess\n";
    for (int seed:{42,43,44}) audit(rows,seed);
    return !std::cout;
}
