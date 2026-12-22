// LANDER: fixed-order timing and adaptive joint repair. See lander.py for the API.
// g++ -O3 -std=c++17 -shared -fPIC lander.cpp -o _lander.so
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
using namespace std;
using Order = vector<int>;
using Cost = int64_t;  // hundredths of one cost unit
using Clock = chrono::steady_clock;
constexpr Cost INF = Cost{1} << 61;
static_assert(sizeof(int) == 4);

struct Block {
    int first, last, lo, hi, value, head;
    Cost early_weight;
};

struct Solver {
    int n;
    const int *data;
    vector<int> offset, target, next, outgoing, incoming;
    vector<Cost> weight;
    vector<Block> blocks;
    Clock::time_point start = Clock::now();
    double budget;

    Solver(int count, const int *rows, double seconds)
        : n(count), data(rows), offset(n), target(n), next(n), outgoing(n),
          incoming(n), weight(n), blocks(n), budget(seconds) {}

    // Each row contains E, T, L, early rate, late rate, then the directed gaps.
    const int *row(int i) const { return data + i * (n + 5); }
    int gap(int i, int j) const { return row(i)[5 + j]; }
    bool expired() const {
        return chrono::duration<double>(Clock::now() - start).count() >= budget;
    }

    bool eligible() const {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (i == j) continue;
                int ij = gap(i, j);
                for (int k = 0; k < n; ++k)
                    if (k != i && k != j && gap(i, k) > ij + gap(j, k))
                        return false;
            }
        }
        return true;
    }

    // Merge the sorted breakpoint lists. The first knot attaining the required
    // cumulative weight gives the earliest minimizer, including on flat segments.
    bool pool(Block &left, const Block &right) {
        left.last = right.last;
        left.lo = max(left.lo, right.lo);
        left.hi = min(left.hi, right.hi);
        if (left.lo > left.hi) return false;
        left.early_weight += right.early_weight;
        int a = left.head, b = right.head;
        int *tail = &left.head;
        while (a >= 0 && b >= 0) {
            int &pick = target[a] <= target[b] ? a : b;
            *tail = pick;
            tail = &next[pick];
            pick = next[pick];
        }
        *tail = a < 0 ? b : a;
        int k = left.head;
        Cost need = left.early_weight;
        while (need > weight[k]) {
            need -= weight[k];
            k = next[k];
        }
        left.value = clamp(target[k], left.lo, left.hi);
        return true;
    }

    // Bounded weighted PAVA on a full order or a subsequence. Breakpoint lists
    // use O(n) scratch space and take O(n^2) time in the worst case.
    Cost decode(const Order &p, int *times = nullptr) {
        int size = 0, shift = 0;
        for (int k = 0; k < int(p.size()); ++k) {
            const int *a = row(p[k]);
            if (k) shift += gap(p[k - 1], p[k]);
            offset[k] = shift;
            target[k] = a[1] - shift;
            weight[k] = Cost(a[3]) + a[4];
            next[k] = -1;
            blocks[size++] = {k, k, a[0] - shift, a[2] - shift, target[k], k, a[3]};
            while (size > 1 && blocks[size - 2].value > blocks[size - 1].value) {
                --size;
                if (!pool(blocks[size - 1], blocks[size])) return INF;
            }
        }
        Cost cost = 0;
        for (int j = 0; j < size; ++j) {
            const Block &b = blocks[j];
            for (int k = b.first; k <= b.last; ++k) {
                int i = p[k];
                Cost delta = b.value - target[k];
                cost += delta >= 0 ? row(i)[4] * delta : -row(i)[3] * delta;
                if (times) times[i] = b.value + offset[k];
            }
        }
        return cost;
    }

    static void insert_at(Order &p, int from, int to) {
        auto a = p.begin() + from, b = p.begin() + to;
        if (from < to) rotate(a, a + 1, b + 1);
        if (from > to) rotate(b, a, a + 1);
    }

    bool initialize(Order &p) {
        iota(p.begin(), p.end(), 0);
        stable_sort(p.begin(), p.end(), [&](int i, int j) { return row(i)[1] < row(j)[1]; });
        Cost best = decode(p);
        if (best == INF) return false;
        for (bool reverse_pass : {false, true}) {
            for (int k = 0; k < n; ++k) {
                int i = reverse_pass ? n - 1 - k : k, dest = i;
                for (int j = max(0, i - 5); j <= min(n - 1, i + 5); ++j) {
                    if (i == j) continue;
                    insert_at(p, i, j);
                    Cost cost = decode(p);
                    insert_at(p, j, i);
                    if (cost < best) { best = cost; dest = j; }
                }
                insert_at(p, i, dest);
            }
        }
        return true;
    }

    // Equal outgoing (incoming) gap vectors are interchangeable for
    // forward (backward) timing transitions.
    void classify() {
        for (int i = 0; i < n; ++i) {
            outgoing[i] = incoming[i] = i;
            for (int j = 0; j < i; ++j) {
                if (equal(row(i) + 5, row(i) + n + 5, row(j) + 5)) {
                    outgoing[i] = outgoing[j];
                    break;
                }
            }
            for (int j = 0; j < i; ++j) {
                int k = 0;
                while (k < n && gap(k, i) == gap(k, j)) ++k;
                if (k == n) { incoming[i] = incoming[j]; break; }
            }
        }
    }

    Order beam(const Order &initial, int width, int horizon, bool back) {
        struct Node { Cost cost; Order p; };
        constexpr int limit = 12;
        int m = int(initial.size());
        vector<Node> pool{{decode(initial), initial}};
        if (back) reverse(pool[0].p.begin(), pool[0].p.end());
        vector<int> index(n);
        for (int i = 0; i < m; ++i) index[pool[0].p[i]] = i;
        for (int k = 0; k < m - 1; ++k) {
            if (expired()) return initial;
            vector<Node> trials;
            trials.reserve(pool.size() * (horizon + 1));
            for (const Node &node : pool) {
                trials.push_back(node);
                if (index[node.p[k]] <= k - limit) continue;
                Order p = node.p;
                for (int j = k + 1; j < m && index[p[j]] <= k + horizon; ++j) {
                    insert_at(p, j, k);
                    if (back) reverse(p.begin(), p.end());
                    Cost cost = decode(p);
                    if (back) reverse(p.begin(), p.end());
                    if (cost < INF) trials.push_back({cost, p});
                    insert_at(p, k, j);
                }
            }
            stable_sort(trials.begin(), trials.end(),
                        [](const Node &a, const Node &b) { return a.cost < b.cost; });
            pool.clear();
            unordered_set<uint64_t> seen;
            for (Node &node : trials) {
                const Order &p = node.p;
                uint64_t key = (back ? p[k] : outgoing[p[k]]) + 1;
                for (int j = k + 1; j < min(m, k + 2 + horizon + limit); ++j)
                    key = key * 541 + p[j] + 1;
                if (seen.insert(key).second) pool.push_back(std::move(node));
                if (int(pool.size()) == width) break;
            }
        }
        Order &result = pool.front().p;
        if (back) reverse(result.begin(), result.end());
        return result;
    }

    // A label stores the cheapest prefix ending no later than its grid time.
    // The grid restricts order generation only. Final timing always uses decode().
    Order temporal(Order order, const Order &times, bool back) {
        constexpr int width = 24, radius = 4, span = 128, grid = 2 * span + 1;
        struct Link { int prev, id; };
        struct Label { Cost cost; int link, id; };
        struct State { int mask, last, slot; Cost price; };
        const int m = int(order.size()), sign = back ? -1 : 1;
        if (back) reverse(order.begin(), order.end());
        const auto &group = back ? incoming : outgoing;
        auto separation = [&](int i, int j) { return back ? gap(j, i) : gap(i, j); };
        vector<Link> history;
        history.reserve(width * m * grid);
        vector<Label> curr(width * grid), dst(width * (radius + 1) * grid);
        vector<State> states{{(1 << radius) - 1, -1, 0, 0}}, candidates;
        fill_n(curr.begin(), grid, Label{0, -1, -1});
        int origin = 0;
        for (int k = 0; k < m; ++k) {
            if (expired()) return {};
            const int lo = sign * times[order[k]] - span, hi = lo + 2 * span;
            candidates.clear();
            unordered_map<int, int> slots;
            for (int h = 0; h < int(states.size()); ++h) {
                const State &state = states[h];
                int free = ((1 << (2 * radius + 1)) - 1) ^ state.mask;
                if (free & 1) free = 1;  // The oldest position must leave the window.
                const Label *base = &curr[h * grid];
                for (int bits = free; bits; bits &= bits - 1) {
                    int bit = __builtin_ctz(bits), j = k - radius + bit;
                    if (j < 0 || j >= m) continue;
                    int i = order[j];
                    const int *a = row(i);
                    int sep = state.last < 0 ? 0 : separation(state.last, i);
                    int low = max(lo, back ? -a[2] : a[0]);
                    if (state.last >= 0) low = max(low, origin + sep);
                    int high = min(hi, back ? -a[0] : a[2]);
                    if (low > high) continue;
                    int mask = (state.mask | (1 << bit)) >> 1;
                    auto [it, created] = slots.try_emplace(mask * n + group[i], int(candidates.size()));
                    int slot = it->second;
                    Label *out = &dst[slot * grid];
                    if (created) {
                        candidates.push_back({mask, i, slot, INF});
                        fill_n(out, grid, Label{INF, -1, -1});
                    }
                    int z = sign * a[1];
                    Cost left = back ? a[4] : a[3], right = back ? a[3] : a[4];
                    for (int t = low; t <= high; ++t) {
                        const Label &prefix = base[state.last < 0 ? 0 : min(t - sep - origin, grid - 1)];
                        Cost value = prefix.cost + (t < z ? left * (z - t) : right * (t - z));
                        Label &label = out[t - lo];
                        if (value < label.cost) label = {value, prefix.link, i};
                    }
                }
            }
            // One-aircraft lookahead for pruning. Do not add it to the true cost.
            for (State &s : candidates) {
                const Label *labels = &dst[s.slot * grid];
                int earliest = numeric_limits<int>::max(), urgent = -1;
                for (int b = 0; b < 2 * radius; ++b) {
                    if ((s.mask >> b) & 1) continue;
                    int j = k + 1 - radius + b;
                    if (j >= m) break;
                    if (j < 0) continue;
                    int i = order[j], due = sign * row(i)[1] - separation(s.last, i);
                    if (due < earliest) { earliest = due; urgent = i; }
                }
                Cost rate = urgent < 0 ? 0 : row(urgent)[back ? 3 : 4];
                for (int d = 0; d < grid; ++d) {
                    if (labels[d].cost == INF) continue;
                    Cost extra = urgent < 0 ? 0 : rate * max(0, lo + d - earliest);
                    s.price = min(s.price, labels[d].cost + extra);
                }
            }
            int keep = min(width, int(candidates.size()));
            partial_sort(candidates.begin(), candidates.begin() + keep, candidates.end(),
                         [](const State &a, const State &b) { return a.price < b.price; });
            states.clear();
            for (int h = 0; h < keep && candidates[h].price < INF; ++h) {
                states.push_back(candidates[h]);
                const Label *labels = &dst[candidates[h].slot * grid];
                Label best{INF, -1, -1};
                for (int d = 0; d < grid; ++d) {
                    if (labels[d].cost < best.cost) {
                        history.push_back({labels[d].link, labels[d].id});
                        best = {labels[d].cost, int(history.size()) - 1, labels[d].id};
                    }
                    curr[h * grid + d] = best;
                }
            }
            if (states.empty()) return {};
            origin = lo;
        }
        Order result;
        for (int j = curr[grid - 1].link; j >= 0; j = history[j].prev)
            result.push_back(history[j].id);
        if (!back) reverse(result.begin(), result.end());
        return result;
    }

    struct Stage { int threshold, width, horizon; bool backward; };

    void repair(Order &p, const Stage &stage) {
        Order times(n), cuts{0}, proposed = p;
        Cost cost = decode(p, times.data());
        for (int k = 1; k < n; ++k) {
            int i = p[k - 1], j = p[k];
            if (times[j] - times[i] - gap(i, j) > stage.threshold) cuts.push_back(k);
        }
        cuts.push_back(n);
        for (size_t b = 1; b < cuts.size() && !expired(); ++b) {
            int l = cuts[b - 1], r = cuts[b];
            if (r - l < 2) continue;
            Order block(p.begin() + l, p.begin() + r);
            Order trial = stage.horizon
                ? beam(block, stage.width, stage.horizon, stage.backward)
                : temporal(block, times, stage.backward);
            if (!trial.empty()) copy(trial.begin(), trial.end(), proposed.begin() + l);
        }
        Cost combined = decode(proposed);
        if (combined < cost) p.swap(proposed);
        if (combined <= cost) return;
        // A worse or infeasible combination may still contain good blocks.
        for (size_t b = 1; b < cuts.size(); ++b) {
            int l = cuts[b - 1], r = cuts[b];
            Order trial = p;
            copy(proposed.begin() + l, proposed.begin() + r, trial.begin() + l);
            Cost value = decode(trial);
            if (value < cost) { cost = value; p.swap(trial); }
        }
    }
};

Order edited(const Order &base, const int *move) {
    Order trial = base;
    if (move[2]) swap(trial[move[0]], trial[move[1]]);
    else Solver::insert_at(trial, move[0], move[1]);
    return trial;
}
}  // namespace

// Internal bridge. The Python entry point checks array layout and numeric bounds.
extern "C" int lander_init(int n, const int *data, int *order, int *times) try {
    Solver solver(n, data, 0);
    if (!solver.eligible()) return 1;
    Order p(n);
    if (!solver.initialize(p)) return 2;
    copy(p.begin(), p.end(), order);
    solver.decode(p, times);
    return 0;
} catch (...) { return -1; }

extern "C" int64_t lander_repair(int n, const int *data, int *order, int *times,
                                 const int *moves, int count, double seconds) try {
    Solver solver(n, data, seconds);
    const Order start(order, order + n);
    Order best = start;
    Cost cost = solver.decode(start);
    // Evaluate every shortlisted edit against the same initial order.
    for (int k = 0; k < count; ++k) {
        Order trial = edited(start, moves + 3 * k);
        Cost value = solver.decode(trial);
        if (value < cost) { cost = value; best.swap(trial); }
    }
    solver.classify();
    constexpr Solver::Stage stages[] = {
        {20, 6, 6, true}, {35, 12, 8, false}, {50, 12, 8, true},
        {55, 24, 0, false}, {55, 24, 0, true}
    };
    for (const auto &stage : stages) {
        if (solver.expired()) break;
        solver.repair(best, stage);
    }
    copy(best.begin(), best.end(), order);
    return solver.decode(best, times);
} catch (...) { return -1; }

// Offline labels use exactly the same move semantics and fixed-order decoder.
extern "C" int64_t lander_evaluate(int n, const int *data, const int *order, int *times,
                                   const int *moves, int count, int64_t *costs) try {
    Solver solver(n, data, 0);
    if (!count && !solver.eligible()) return -2;
    const Order base(order, order + n);
    Cost q = solver.decode(base, times);
    if (q == INF) return -3;
    for (int k = 0; k < count; ++k) {
        Cost trial = solver.decode(edited(base, moves + 3 * k));
        costs[k] = trial == INF ? -1 : trial;
    }
    return q;
} catch (...) { return -1; }
