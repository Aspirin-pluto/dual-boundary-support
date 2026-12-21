// Compiles the unchanged minimum search with a mandatory disclosure prefix.
#include "../minimum/engine.cpp"

extern "C" int conditioned(int cells, const int16_t* B, const int16_t* A,
                           Bits truth, Bits prefix, int64_t *out) {
    try {
        Solver s(cells,B,A,truth,true,300.0);
        for (Action& a:s.actions){
            a.fixed |= prefix;
            a.lb=max(a.lb,sizeb(a.fixed));
        }
        stable_sort(s.actions.begin(),s.actions.end(),
                    [](const Action&a,const Action&b){return a.lb<b.lb;});
        return s.run(out);
    } catch(...){return -1;}
}
