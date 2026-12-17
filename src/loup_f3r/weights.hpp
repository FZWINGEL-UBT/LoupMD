#pragma once
#include "plan.hpp"
#include <fstream>
#include <random>
#include <type_traits>

namespace f3r {
namespace detail {
template<class T> int index(const std::vector<T>& entries,const T& target) {
    auto it=std::find(entries.begin(),entries.end(),target);
    require(it!=entries.end(),"unknown F3R species or head");
    return int(it-entries.begin());
}
// Little-endian, IEEE binary64, no native struct padding. The checksum also
// covers the architecture, vocabulary, per-head offsets and parameter count.
template<bool Read> struct Archive {
    std::conditional_t<Read,std::ifstream,std::ofstream> file;
    uint64_t hash=14695981039346656037ull;
    explicit Archive(const std::string& path):file(path,std::ios::binary) {
        file.exceptions(std::ios::badbit|std::ios::failbit);
    }
    template<class T> void bytes(T* p,size_t n=1) {
        auto data=reinterpret_cast<std::conditional_t<Read,char*,const char*>>(p);
        size_t len=sizeof(T)*n;
        if constexpr (Read) file.read(data,len);
        else file.write(data,len);
        for (size_t j=0;j<len;++j) hash=(hash^uint8_t(data[j]))*1099511628211ull;
    }
    template<class Model> void transfer(Model& model) {
        static_assert(sizeof(int)==4 && sizeof(double)==8);
        uint32_t magic=0x5233464c,version=1;
        bytes(&magic); bytes(&version);
        require(magic==0x5233464c && version==1,"unsupported F3R format");
        auto& c=model.config;
        bytes(&c.variant); bytes(c.width.data(),5); bytes(&c.chemical); bytes(&c.rank); bytes(&c.cutoff);
        int ns=int(c.species.size()),nh=int(c.heads.size());
        bytes(&ns); bytes(&nh);
        require(ns>=1 && ns<=89 && nh>=1 && nh<=256,"bad F3R vocabulary");
        if constexpr (Read) { c.species.resize(ns); c.heads.resize(nh); c.e0.resize(ns*nh); }
        bytes(c.species.data(),ns);
        for (auto& h:c.heads) {
            uint8_t n=uint8_t(h.size()); bytes(&n);
            if constexpr (Read) h.resize(n);
            bytes(h.data(),n);
        }
        bytes(c.e0.data(),ns*nh);
        int count=int(model.theta.size()); bytes(&count);
        require(count==Plan(c).count,"F3R shape mismatch");
        if constexpr (Read) model.theta.resize(count);
        bytes(model.theta.data(),count);
        uint64_t expected=hash, stored=hash; bytes(&stored);
        require(stored==expected,"corrupt F3R weights");
        if constexpr (Read) require(file.peek()==EOF,"trailing checkpoint data");
        file.close();
    }
};
inline void validate_values(const Weights& w) {
    for (double v:w.theta) require(std::isfinite(v) && std::isfinite(float(v)),"non-finite F3R parameter");
}
} // namespace detail
int Config::head(const std::string& name) const { return detail::index(heads,name); }
int Config::element(int z) const { return detail::index(species,z); }
Layout::Layout(const Config& cfg):species_(cfg.species) { detail::Plan plan(cfg,this); }
std::vector<double> Layout::initialize(uint64_t seed) const {
    std::vector<double> v(size);
    // Key by block name so ablations preserve every shared initial coordinate.
    for (const auto& b:blocks) {
        uint64_t key=seed;
        for (char c:b.name) key=(key^uint8_t(c))*1099511628211ull;
        std::mt19937_64 rng(key);
        double scale=1./std::sqrt(b.rows);
        auto suffix=b.name.substr(b.name.rfind('.')+1);
        if (suffix=="element" || suffix=="method" || suffix=="radial") scale=.55;
        if (suffix=="quad" || suffix=="cubic" || suffix=="quartic" || suffix=="static" ||
            suffix=="dynamic" || suffix=="joint") scale=.24;
        if (suffix=="energy") scale=.6/std::sqrt(b.cols);
        if (suffix=="coord") scale=.1;
        std::normal_distribution<double> normal(0.,scale);
        for (int j=0;j<b.rows*b.cols;++j) v[b.offset+j]=normal(rng);
        // Smooth initialization only, not a frozen descriptor at inference.
        // Transfer atomic size, period and periodic-table column; lanthanides
        // share group 3. All coordinates remain freely optimizable.
        if (suffix=="element") for (int j=0;j<b.rows;++j) {
            int z=species_[j];
            constexpr int end[]={2,10,18,36,54,86,118};
            int period=1+int(std::lower_bound(end,end+7,z)-end);
            int pos=z-(period==1 ? 0 : end[period-2]);
            int group=pos;
            if (period==1 && z==2) group=18;
            if ((period==2 || period==3) && pos>2) group+=10;
            if (period==6 && pos>2) group=std::max(3,pos-14);
            double* row=v.data()+b.offset+j*b.cols;
            row[0]+=loup_f_g1::kCovRad[z]-1.4;
            if (b.cols>1) row[1]+=(period-4)*.2;
            if (b.cols>2) row[2]+=(group-9)*.07;
        }
    }
    return v;
}
void Weights::save(const std::string& path) const {
    detail::require(theta.size()==size_t(detail::Plan(config).count),"F3R shape mismatch");
    detail::validate_values(*this);
    detail::Archive<false>(path).transfer(*this);
}
Weights Weights::load(const std::string& path) {
    Weights result;
    detail::Archive<true>(path).transfer(result);
    detail::validate_values(result);
    return result;
}
} // namespace f3r
