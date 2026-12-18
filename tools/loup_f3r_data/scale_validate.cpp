// SPDX-License-Identifier: GPL-2.0-only
// Independent, CPU-only verification of the released TRAIN bytes. Reuse the
// full periodic-image and ExtXYZ parser from the original integrity audit.
#include "integrity.cpp"
#include <fstream>
#include <openssl/evp.h>
#include <memory>

namespace {
using Text=std::string_view;
using Hash=std::array<unsigned char,32>;
struct Digest {
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx{EVP_MD_CTX_new(),EVP_MD_CTX_free};
    void start() { if(EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)!=1) std::abort(); }
    void add(const void* p,size_t n) { if(EVP_DigestUpdate(ctx.get(),p,n)!=1) std::abort(); }
    void finish(unsigned char* h) { if(EVP_DigestFinal_ex(ctx.get(),h,nullptr)!=1) std::abort(); }
};
bool match(const Hash& h,Text hex) {
    if(hex.size()!=64) return false;
    const char* digits="0123456789abcdef";
    for(int i=0;i<32;++i) if(hex[2*i]!=digits[h[i]>>4] || hex[2*i+1]!=digits[h[i]&15]) return false;
    return true;
}
bool equal(Text value,double actual,double eps=0) {
    double x;
    return number(value,x) && value.empty() && std::abs(x-actual)<=eps;
}
bool within(const Text* a,const double* x) {
    char expected[32];
    std::snprintf(expected,sizeof(expected),"%.9g",x[10]>35?std::pow(35/x[10],1.5):1.);
    // The raw labels use ASE stress (eV/A^3). Check the full symmetric matrix
    // in parse(), maximum magnitude and weight from the released forces here.
    return x[0]<=64 && x[1]>=3-1e-10 && x[1]<=120+1e-10 && x[2]<=1+1e-12 && x[3]>=.75-1e-12 &&
           x[7]>=-30 && x[7]<=5 && x[8]<=2 && x[10]<=50 && x[13]<=.001 &&
           equal(a[7],x[0]) && equal(a[8],x[10],1e-10) && equal(a[9],x[3],1e-10) &&
           equal(a[10],x[1],1e-10) && equal(a[11],x[2],1e-10) && equal(a[12],x[16]) &&
           equal(expected,x[16]) && equal(a[21],x[14]) && equal(a[22],x[15]) && equal(a[25],x[13],1e-11) &&
           equal(a[26],x[8]);
}
}

// Original G uses the old integrity trace, in which the six removed MatPES
// UIDs still occur. Their signed exclusion list precedes the body read.
extern "C" long verify(const char* body,const char* index,long offset,long count,int head,bool legacy,
                       const char* const* symbols,const double* radii,const char* const* removed,
                       unsigned char* serialized,unsigned char* sha) {
    std::ifstream xyz(body,std::ios::binary),csv(index,std::ios::binary);
    if(!xyz || !csv || !csv.seekg(offset)) return -1;
    Digest all,one;
    all.start();
    std::string row,bytes,formula;
    long pos=0;
    Frame f;
    for(long i=0;i<count;) {
        if(!std::getline(csv,row)) return -2;
        Text a[39],rest=row;
        for(int j=0;j<(legacy?39:27);++j) {
            size_t end=rest.find(',');
            a[j]=rest.substr(0,end);
            if(end==rest.npos && j!=(legacy?38:26)) return -3;
            rest.remove_prefix(end==rest.npos?rest.size():end+1);
        }
        if(!rest.empty()) return -4;
        auto uid=a[legacy?7:3];
        if(legacy && head==0 && std::find(removed,removed+6,uid)!=removed+6) continue;
        if(!legacy && !equal(a[19],pos)) return i+1;
        auto length=a[legacy?19:20];
        int n;
        if(std::from_chars(length.begin(),length.end(),n).ec!=std::errc{} || n<1 || n>100000) return i+1;
        bytes.resize(n);
        if(!xyz.read(bytes.data(),n)) return i+1;
        pos+=n;
        all.add(bytes.data(),n);
        Hash h;
        one.start(); one.add(bytes.data(),n); one.finish(h.data());
        if(!match(h,a[legacy?17:14])) return i+1;
        auto header=Text(bytes).substr(bytes.find('\n')+1);
        header=header.substr(0,header.find('\n'));
        if(head && field(header," sid=")!=uid) return i+1;
        formula=a[legacy?9:5];
        f.pairs.clear(); f.support.clear(); f.formula.clear();
        double x[columns];
        if(!parse(f,bytes,head,formula.c_str(),symbols,radii,x)) return i+1;
        if(!legacy && (field(header," source=")!="dft" || field(header," weight=")!=a[12] || !within(a,x))) return i+1;
        int64_t v=std::llrint(f.volume*1e6);
        one.start(); one.add(&v,sizeof(v)); one.add(f.pairs.data(),f.pairs.size()*sizeof(int64_t));
        one.finish(serialized+32*i);
        ++i;
    }
    if(xyz.peek()!=EOF) return -5;
    all.finish(sha);
    return 0;
}
