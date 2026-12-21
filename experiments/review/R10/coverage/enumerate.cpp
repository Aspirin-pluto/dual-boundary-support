// Independent exhaustive check. At each node, 'values' already contains every
// labeling of the omitted views for one action, with all other labels at truth.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

struct Scores {
    std::array<int,5> old{}, next{};
    int p = 0;
    bool pass() const {
        if (p == 0 || p == 32) return true;
        int b = 2000, a = 2000;
        for (int r = 0; r < 5; ++r) {
            if (next[r] < old[r]) return false;
            b = std::min(b,old[r]);
            a = std::min(a,next[r]);
        }
        return 50*(a-b) >= p*(32-p);
    }
};

struct Search {
    const int32_t *base, *action, *truth, *free;
    int n;
    uint8_t *win;
    std::vector<Scores> values;

    Scores change(const Scores& v, int i, int sign) const {
        Scores w = v;
        w.p += sign;
        for (int r = 0; r < 5; ++r) {
            w.old[r] += sign*base[32*r+i];
            w.next[r] += sign*action[32*r+i];
        }
        return w;
    }
    // Failed subsets prune only their supersets for this same fixed action.
    void visit(int first, uint32_t omitted, size_t length) {
        win[omitted] = 1;
        if (first == n) return;
        if (values.size() < length*2) values.resize(length*2);
        for (int j = first; j < n; ++j) {
            int i = free[j], sign = 1-2*truth[i];
            size_t k = 0;
            for (; k < length; ++k) {
                auto w = change(values[k],i,sign);
                if (!w.pass()) break;
                values[length+k] = w;
            }
            if (k == length) visit(j+1, omitted | (uint32_t(1)<<j), 2*length);
        }
    }
    void run() {
        Scores initial;
        for (int i = 0; i < 32; ++i) if (truth[i]) initial = change(initial,i,1);
        if (!initial.pass()) return;
        values.push_back(initial);
        visit(0,0,1);
    }
};

extern "C" int enumerate_sets(const int32_t *base, const int32_t *actions, int count,
                              const int32_t *truth, const int32_t *free, int n, uint8_t *win) {
    try {
        if (n<0 || n>22 || count<1) return 0;
        for (int a = 0; a < count; ++a) {
            Search s{base,actions+160*a,truth,free,n,win,{}};
            s.run();
        }
        return 1;
    } catch (...) {return 0;}
}
