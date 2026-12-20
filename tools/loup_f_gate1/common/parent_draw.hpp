#pragma once

#include "extxyz_dataset.hpp"
#include <climits>
#include <numeric>
#include <unordered_map>

namespace loup_f_g1 {

// Host-only TRAIN sampler. Its inputs are the native reverse ordinary pool,
// reverse low-eligible pool and forward mandatory frame indices. Returned
// indices address the original TRAIN array, never a compressed subcorpus.
class ParentDraw {
    struct Group {
        Rng64 rng;
        int begin, end, next;
    };
    std::vector<Group> groups_;
    std::vector<int> members_, deck_, initial_low_;
    uint64_t seed_ = 0;
    int quota_ = 0, period_ = 0, epoch_ = 0, cursor_ = 0;
    Rng64 low_rng_{0}, parent_rng_{0}, mix_rng_{0};

    static void shuffle(std::vector<int>& rows, int begin, int end, Rng64& rng) {
        for (int i=end-1; i>begin; --i)
            std::swap(rows[i],rows[begin + int(rng.next()%uint64_t(i-begin+1))]);
    }

    int next_frame(int parent) {
        auto& g = groups_[parent];
        if (g.end-g.begin == 1) return members_[g.begin];
        if (g.next == g.end) {
            // Every later cycle is a permutation conditional on not repeating
            // the last item. Do not synchronize every parent's G phase.
            const int last = members_[g.end-1];
            shuffle(members_,g.begin,g.end,g.rng);
            if (members_[g.begin] == last) {
                int other = g.begin+1 + int(g.rng.next()%uint64_t(g.end-g.begin-1));
                std::swap(members_[g.begin],members_[other]);
            }
            g.next = g.begin;
        }
        return members_[g.next++];
    }

    void next_round(int already) {
        // If the epoch straddles a round, its first `already` parents are
        // exactly the suffix of the old deck. Take the new prefix uniformly
        // from the complement, then shuffle ALL remaining cards together.
        const int n = parents(), needed = quota_-already;
        for (int i=0; i<needed; ++i) {
            int j = i + int(parent_rng_.next()%uint64_t(n-already-i));
            std::swap(deck_[i],deck_[j]);
        }
        shuffle(deck_,needed,n,parent_rng_);
        cursor_ = 0;
    }

public:
    int parents() const { return int(groups_.size()); }
    int eligible() const { return int(members_.size()); }
    const std::vector<int>& members() const { return members_; }

    bool prepare(const std::vector<ParentKey>& keys, const std::vector<int>& pool,
                 int anchor, int quota, uint64_t seed, const std::string& mode,
                 std::string& error, int period = 0) {
        auto fail = [&](const char* reason) { error=reason; return false; };
        if (mode!="base" && mode!="rotate") return fail("expected base or rotate");
        if (keys.size()>INT_MAX || pool.empty() || pool.size()>keys.size() ||
            anchor<=0 || size_t(anchor)>pool.size() || period<0 || quota<=0)
            return fail("invalid parent pool, anchor, period or quota");
        const int begin = pool.back();
        if (begin<0 || size_t(begin)>keys.size()-pool.size()) return fail("misaligned ordinary pool");
        for (size_t i=0; i<pool.size(); ++i)
            if (pool[pool.size()-1-i] != begin+int(i)) return fail("expected reverse contiguous ordinary pool");
        for (size_t i=0; i<keys.size(); ++i) {
            const auto& key = keys[i];
            if (key.sites<=0 || (i<size_t(begin) ? (key.agm!=UINT32_MAX || !key.tag.empty()) :
                                 (key.agm>999999999 || !valid_parent_tag(key.tag))))
                return fail("misaligned or malformed MatPES/OMat24 TRAIN key");
        }

        // Assign dense IDs strictly by first G occurrence, not hash-table
        // iteration order. A G parent seen only in the tail has no anchor.
        *this = ParentDraw{};
        seed_ = seed;
        period_ = period;
        quota_ = quota;
        std::unordered_map<uint32_t,int> ids;
        ids.reserve(anchor);
        groups_.reserve(anchor);
        const int stop = mode=="base" ? begin+anchor : begin+int(pool.size());
        for (int i=begin; i<begin+int(pool.size()); ++i) {
            const auto& k = keys[i];
            auto it = ids.find(k.agm);
            if (it==ids.end()) {
                if (i>=begin+anchor) continue;
                it = ids.emplace(k.agm,parents()).first;
                // Independent state keyed by the exact AGM, not the group
                // ordinal, seed-dependent visit order or candidate count.
                Rng64 key(seed ^ 0x434f4e4600000000ULL ^ k.agm);
                groups_.push_back({Rng64(key.next()),i,0,0});
            }
            Group& g = groups_[it->second];
            const auto& first = keys[g.begin];
            if (k.sites!=first.sites || k.tag!=first.tag) return fail("AGM changed site count or full parent tag");
            if (i<stop) ++g.end;
        }
        if (quota>parents()) return fail("ordinary quota exceeds distinct anchored parents");
        int count = 0;
        for (auto& g : groups_) {
            g.begin = g.next = count;
            count += g.end;
            g.end = count;
        }
        members_.resize(count);
        for (int i=begin; i<stop; ++i) {
            auto it = ids.find(keys[i].agm);
            if (it!=ids.end()) members_[groups_[it->second].next++] = i;
        }
        for (auto& g : groups_) {
            g.next = g.begin;
            // Visit the canonical G row first, then its shuffled siblings.
            shuffle(members_,g.begin+1,g.end,g.rng);
        }
        deck_.resize(parents());
        return true;
    }

    void draw(std::vector<int>& order, std::vector<int>& low,
              const std::vector<int>& fixed, int replay) {
        if (!epoch_ || (period_ && epoch_%period_==0)) {
            if (period_) {
                if (!epoch_) initial_low_ = low;
                else low = initial_low_;
            }
            low_rng_ = Rng64(seed_+777); // same first replay as BalancedDraw
            parent_rng_ = Rng64(seed_^0x504152454e54ULL);
            mix_rng_ = Rng64(seed_^0x4d4958ULL);
            std::iota(deck_.begin(),deck_.end(),0);
            cursor_ = parents();
            // Do NOT reset any per-parent cursor, permutation or RNG.
        }
        ++epoch_;
        shuffle_indices(low,low_rng_);
        order.clear();
        order.reserve(size_t(replay)+fixed.size()+quota_);
        order.insert(order.end(),low.begin(),low.begin()+replay);
        order.insert(order.end(),fixed.begin(),fixed.end());
        order.insert(order.end(),quota_,-1);
        shuffle_indices(order,mix_rng_);
        // Fill shuffled ordinary slots in deck order. This preserves prefix
        // balance even inside an epoch that crosses a round boundary.
        int used = 0;
        for (int& i : order) if (i<0) {
            if (cursor_==parents()) next_round(used);
            i = next_frame(deck_[cursor_++]);
            ++used;
        }
    }
};

} // namespace loup_f_g1
