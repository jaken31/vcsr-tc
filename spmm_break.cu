#include <cuda.h>
#include "sparse_common.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <utility>
#include <vector>
#include <cusparse.h>
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;

template <typename T>
T* to_device(const std::vector<T>& h) {
        T* d = nullptr;
        size_t bytes = std::max((size_t)1, h.size()) * sizeof(T);
        CUDA_CHECK(cudaMalloc(&d, bytes));
        if (!h.empty()) {
                CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
        return d;
}

// Sort each row's entries by column and sum duplicate (row, col) entries.
// The SegVCSR packer, the TC tile builders and cuSPARSE all rely on sorted,
// duplicate-free rows. Explicit zeros are kept. Returns the number of merged entries.
int normalize_csr(int num_rows, std::vector<int>& row_ptr,
                  std::vector<int>& col_idx, std::vector<float>& values)
{
        std::vector<std::pair<int, float>> row;
        std::vector<int> new_ptr(num_rows + 1, 0);
        int out = 0, merged = 0;
        for (int r = 0; r < num_rows; r++) {
                row.clear();
                for (int p = row_ptr[r]; p < row_ptr[r + 1]; p++) {
                        row.push_back({col_idx[p], values[p]});
                }
                std::stable_sort(row.begin(), row.end(),
                                 [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
                                         return a.first < b.first;
                                 });
                for (size_t q = 0; q < row.size(); q++) {
                        if (q > 0 && row[q].first == row[q - 1].first) {
                                values[out - 1] += row[q].second;
                                merged++;
                                continue;
                        }
                        col_idx[out] = row[q].first;
                        values[out]  = row[q].second;
                        out++;
                }
                new_ptr[r + 1] = out;
        }
        col_idx.resize(out);
        values.resize(out);
        row_ptr.swap(new_ptr);
        return merged;
}

// Struct for the Segmented VCSR
struct SegVCSR {
        int num_rows, num_cols, num_bundles, bundle_size, S;
        std::vector<int> order;
        std::vector<int> bseg_ptr;
        std::vector<int> seg_ids;
        std::vector<int> blk_ptr;
        std::vector<uint8_t> delta;
        std::vector<float> val;
        std::vector<uint16_t> row_depth;
};

// Segmented VCSR builder, converting CSR to VCSR. Expects normalized CSR (see normalize_csr).
//
// Bundling is greedy: each bundle is seeded with the lowest unbundled row, then filled
// from a pool holding the pool_cap lowest-numbered unbundled rows. A candidate scores
// 3*shared - c_segs (shared = its segments already in the bundle, c_segs = its segment
// count); ties go to the smaller |c_segs - bundle_seg_count|, then the lower row id.
// Instead of rescoring every pool row (and every segment of it) for every pick, rows
// sharing no segment with the bundle sit in an ordered set whose first element is their
// best, shared counts are updated only when a segment joins the bundle, and only rows
// that share a segment are scanned. Output is identical to rescoring the whole pool.
SegVCSR csr_to_seg_vcsr(const int* row_ptr, const int* col_idx, const float* val,
                        int num_rows, int num_cols,
                        int bundle_size, int S, int window_bundles)
{
        SegVCSR out;
        out.num_rows    = num_rows;
        out.num_cols    = num_cols;
        out.bundle_size = bundle_size;
        out.S           = S;
        out.num_bundles = (num_rows + bundle_size - 1) / bundle_size;
        out.order.resize(num_rows);

        if (num_rows == 0) {
                out.bseg_ptr.assign(1, 0);
                out.blk_ptr.assign(1, 0);
                return out;
        }

        // Precompute unique sorted segment IDs per row
        std::vector<int> rseg_ptr(num_rows + 1, 0);
        std::vector<int> rseg_ids;
        rseg_ids.reserve(row_ptr[num_rows]);
        for (int r = 0; r < num_rows; r++) {
                int prev_seg = -1;
                for (int p = row_ptr[r]; p < row_ptr[r + 1]; p++) {
                        if (val[p] == 0.0f) continue;
                        int s = col_idx[p] / S;
                        if (s != prev_seg) {
                                rseg_ids.push_back(s);
                                prev_seg = s;
                        }
                }
                rseg_ptr[r + 1] = (int)rseg_ids.size();
        }
        auto num_segs_of = [&](int r) { return rseg_ptr[r + 1] - rseg_ptr[r]; };

        int num_all_segs = (num_cols + S - 1) / S;
        std::vector<int> seg_stamp(num_all_segs, -1);
        std::vector<uint8_t> used(num_rows, 0);
        std::vector<uint8_t> in_pool(num_rows, 0);
        std::vector<int> shared(num_rows, 0);
        std::vector<std::vector<int>> seg_pool_rows(num_all_segs); // may hold rows that left the pool
        std::set<std::pair<int, int>> untouched;                    // (c_segs, row) of pool rows with shared == 0
        std::vector<int> touched;                                   // rows that got shared > 0 this bundle

        int pool_cap     = std::max(bundle_size, bundle_size * window_bundles);
        int pool_size    = 0;
        int next_row     = 0;
        int first_unused = 0;
        int g            = 0;
        int bundle_seg_count = 0;

        auto add_to_pool = [&](int r) {
                in_pool[r] = 1;
                pool_size++;
                int sh = 0;
                for (int p = rseg_ptr[r]; p < rseg_ptr[r + 1]; p++) {
                        int s = rseg_ids[p];
                        seg_pool_rows[s].push_back(r);
                        if (seg_stamp[s] == g) sh++;
                }
                shared[r] = sh;
                if (sh > 0) touched.push_back(r);
                else        untouched.insert({num_segs_of(r), r});
        };

        auto refill_pool = [&]() {
                while (pool_size < pool_cap && next_row < num_rows) {
                        add_to_pool(next_row++);
                }
        };

        auto take_row = [&](int r) {
                if (shared[r] == 0) untouched.erase({num_segs_of(r), r});
                in_pool[r] = 0;
                used[r]    = 1;
                pool_size--;
        };

        // Highest score; then c_segs closest to bundle_seg_count; then lowest row id.
        // Every untouched row scores -c_segs, so the best of them is the set's first element.
        auto best_row = [&]() {
                int best = -1, best_score = INT_MIN, best_diff = INT_MAX;
                auto consider = [&](int r) {
                        int c_segs = num_segs_of(r);
                        int score  = 3 * shared[r] - c_segs;
                        int diff   = std::abs(c_segs - bundle_seg_count);
                        if (score > best_score ||
                            (score == best_score &&
                             (diff < best_diff || (diff == best_diff && r < best)))) {
                                best_score = score;
                                best_diff  = diff;
                                best       = r;
                        }
                };
                if (!untouched.empty()) consider(untouched.begin()->second);
                size_t keep = 0;
                for (int r : touched) {
                        if (!in_pool[r]) continue;
                        touched[keep++] = r;
                        consider(r);
                }
                touched.resize(keep);
                return best;
        };

        // Mark segment s as part of bundle g and update the pool rows that contain it
        auto add_segment = [&](int s) {
                seg_stamp[s] = g;
                bundle_seg_count++;
                std::vector<int>& rows = seg_pool_rows[s];
                size_t keep = 0;
                for (int r : rows) {
                        if (!in_pool[r]) continue;
                        rows[keep++] = r;
                        if (shared[r]++ == 0) {
                                untouched.erase({num_segs_of(r), r});
                                touched.push_back(r);
                        }
                }
                rows.resize(keep);
        };

        int out_pos = 0;
        for (g = 0; g < out.num_bundles; g++) {
                refill_pool();
                if (pool_size == 0) break;

                // Anchor bundle with the earliest unbundled row in the window
                while (used[first_unused]) first_unused++;
                int seed = first_unused;
                take_row(seed);
                out.order[out_pos++] = seed;

                bundle_seg_count = 0;
                for (int p = rseg_ptr[seed]; p < rseg_ptr[seed + 1]; p++) {
                        add_segment(rseg_ids[p]);
                }

                int target = std::min(bundle_size, num_rows - (out_pos - 1));
                for (int member = 1; member < target; member++) {
                        refill_pool();
                        if (pool_size == 0) break;

                        int chosen = best_row();
                        take_row(chosen);
                        out.order[out_pos++] = chosen;

                        for (int p = rseg_ptr[chosen]; p < rseg_ptr[chosen + 1]; p++) {
                                int s = rseg_ids[p];
                                if (seg_stamp[s] != g) add_segment(s);
                        }
                }

                // Bundle done: rows that shared segments with it start from zero again
                for (int r : touched) {
                        if (in_pool[r]) {
                                shared[r] = 0;
                                untouched.insert({num_segs_of(r), r});
                        }
                }
                touched.clear();
        }

        // Pack each bundle's segments into SegVCSR arrays
        out.bseg_ptr.resize(out.num_bundles + 1, 0);
        out.blk_ptr.push_back(0);

        struct Entry { int seg; uint8_t d; float v; };
        std::vector<std::vector<Entry>> row_entries(bundle_size);
        std::vector<int> row_cursor(bundle_size);

        for (int gb = 0; gb < out.num_bundles; gb++) {
                int r_begin = gb * bundle_size;
                int r_end   = std::min(num_rows, r_begin + bundle_size);
                int active_rows = r_end - r_begin;

                std::vector<int> active_seg_list;
                for (int r = 0; r < active_rows; r++) {
                        int orig = out.order[r_begin + r];
                        row_entries[r].clear();
                        row_cursor[r] = 0;
                        for (int p = row_ptr[orig]; p < row_ptr[orig + 1]; p++) {
                                int c = col_idx[p];
                                int s = c / S;
                                row_entries[r].push_back({s, (uint8_t)(c % S), val[p]});
                                active_seg_list.push_back(s);
                        }
                }

                std::sort(active_seg_list.begin(), active_seg_list.end());
                active_seg_list.erase(
                        std::unique(active_seg_list.begin(), active_seg_list.end()),
                        active_seg_list.end());

                for (int s : active_seg_list) {
                        int max_depth = 0;
                        for (int r = 0; r < bundle_size; r++) {
                                int cnt = 0;
                                if (r < active_rows) {
                                        int cur = row_cursor[r];
                                        while (cur + cnt < (int)row_entries[r].size() &&
                                               row_entries[r][cur + cnt].seg == s) {
                                                cnt++;
                                        }
                                        if (cnt > max_depth) max_depth = cnt;
                                }
                                out.row_depth.push_back((uint16_t)cnt);
                        }

                        out.seg_ids.push_back(s);
                        for (int d_step = 0; d_step < max_depth; d_step++) {
                                for (int r = 0; r < bundle_size; r++) {
                                        if (r < active_rows &&
                                            row_cursor[r] < (int)row_entries[r].size() &&
                                            row_entries[r][row_cursor[r]].seg == s) {
                                                out.delta.push_back(row_entries[r][row_cursor[r]].d);
                                                out.val.push_back(row_entries[r][row_cursor[r]].v);
                                                row_cursor[r]++;
                                        } else {
                                                out.delta.push_back(0);
                                                out.val.push_back(0.0f);
                                        }
                                }
                        }
                        out.blk_ptr.push_back((int)out.val.size());
                }
                out.bseg_ptr[gb + 1] = (int)out.seg_ids.size();
        }
        return out;
}

std::vector<float> build_tc_tiles(const SegVCSR& seg) {
        size_t active_segs = seg.seg_ids.size();
        size_t tile_elems = (size_t)seg.bundle_size * seg.S;
        std::vector<float> tc_val(active_segs * tile_elems, 0.0f);

        for (size_t i = 0; i < active_segs; i++) {
                int start = seg.blk_ptr[i];
                int end = seg.blk_ptr[i + 1];
                float* dst = &tc_val[i * tile_elems];
                for (int idx = 0; idx < end - start; idx++) {
                        float a = seg.val[start + idx];
                        if (a != 0.0f) {
                                int r = idx % seg.bundle_size;
                                int d = seg.delta[start + idx];
                                dst[r * seg.S + d] += a;
                        }
                }
        }
        return tc_val;
}

std::vector<__half> build_tc_tiles_fp16(const SegVCSR& seg) {
        std::vector<float> tiles = build_tc_tiles(seg);
        std::vector<__half> tc_val(tiles.size());
        for (size_t i = 0; i < tiles.size(); i++) {
                tc_val[i] = __float2half(tiles[i]);
        }
        return tc_val;
}

CUtensorMap create_b_tensor_map_fp16(const __half* d_B, int num_cols, int K, int S, int T_K) {
        CUtensorMap tensor_map{};
        // TMA requires global byte strides to be 16-byte aligned (K * 2 bytes % 16 == 0)
        if ((K * sizeof(__half)) % 16 != 0) {
                fprintf(stderr, "Error: K (%d) must be a multiple of 8 for FP16 TMA.\n", K);
                exit(1);
        }

        // Dimension 0 is innermost (columns = K), dimension 1 is outermost (rows = num_cols)
        cuuint64_t global_dim[2]     = {(cuuint64_t)K, (cuuint64_t)num_cols};
        cuuint64_t global_strides[1] = {(cuuint64_t)K * sizeof(__half)};
        cuuint32_t box_dim[2]        = {(cuuint32_t)T_K, (cuuint32_t)S};
        cuuint32_t elem_strides[2]   = {1, 1};

        CUresult res = cuTensorMapEncodeTiled(
                &tensor_map,
                CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                2,
                const_cast<__half*>(d_B),
                global_dim,
                global_strides,
                box_dim,
                elem_strides,
                CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE); // Zero-fills out-of-bounds coordinates

        if (res != CUDA_SUCCESS) {
                const char* err_str = nullptr;
                cuGetErrorString(res, &err_str);
                fprintf(stderr, "cuTensorMapEncodeTiled failed: %s\n", err_str ? err_str : "unknown");
                exit(1);
        }
        return tensor_map;
}

bool spmm_seg_vcsr_cpu(const SegVCSR& A, int num_cols, int K,
                       const std::vector<float>& B,
                       std::vector<float>& C)
{
        C.assign((size_t)A.num_rows * K, 0.0f);
        std::vector<double> acc((size_t)A.bundle_size * K);

        for (int g = 0; g < A.num_bundles; g++) {
                int first = g * A.bundle_size;
                int last  = std::min(first + A.bundle_size, A.num_rows);
                int nr    = last - first;

                std::fill(acc.begin(), acc.begin() + (size_t)nr * K, 0.0);

                int seg_begin = A.bseg_ptr[g];
                int seg_end   = A.bseg_ptr[g + 1];
                int prev_s    = -1;

                for (int idx = seg_begin; idx < seg_end; idx++) {
                        int s = A.seg_ids[idx];
                        if (s <= prev_s) {
                                printf("SegVCSR ERROR: non-increasing seg_id %d after %d in bundle %d\n",
                                       s, prev_s, g);
                                return false;
                        }
                        prev_s = s;

                        int b_s   = s * A.S;
                        int start = A.blk_ptr[idx];
                        int end   = A.blk_ptr[idx + 1];
                        if ((end - start) % A.bundle_size != 0) {
                                printf("SegVCSR ERROR: block size %d not divisible by bundle_size %d\n",
                                       end - start, A.bundle_size);
                                return false;
                        }
                        int depth = (end - start) / A.bundle_size;

                        for (int n = 0; n < depth; n++) {
                                for (int r = 0; r < nr; r++) {
                                        int slot = start + n * A.bundle_size + r;
                                        float a  = A.val[slot];
                                        if (a == 0.0f) continue;

                                        int d = A.delta[slot];
                                        int j = b_s + d;
                                        if (d < 0 || d >= A.S || j >= num_cols) {
                                                printf("SegVCSR ERROR: invalid delta=%d (j=%d) in bundle %d seg %d\n",
                                                       d, j, g, s);
                                                return false;
                                        }

                                        const float* Bj = &B[(size_t)j * K];
                                        double* row_acc = &acc[(size_t)r * K];
                                        for (int k = 0; k < K; k++) {
                                                row_acc[k] += (double)a * Bj[k];
                                        }
                                }
                        }
                }

                for (int r = 0; r < nr; r++) {
                        int i = A.order[first + r];
                        const double* row_acc = &acc[(size_t)r * K];
                        float* Ci = &C[(size_t)i * K];
                        for (int k = 0; k < K; k++) {
                                Ci[k] = (float)row_acc[k];
                        }
                }
        }

        return true;
}
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
        uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
        asm volatile(
                "cp.async.cg.shared.global [%0], [%1], 16;\n"
                :: "r"(smem_addr), "l"(gmem_ptr)
        );
}

__device__ __forceinline__ void cp_async_commit() {
        asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_all() {
        asm volatile("cp.async.wait_group 0;\n" ::);
}
template <int S, int T_K>
__device__ __forceinline__ void stage_b_tile_async(
        float* __restrict__ dst_tile,
        const float* __restrict__ B,
        int b_s, int k0, int num_cols, int K, int tid)
{
        float4* dst4 = reinterpret_cast<float4*>(dst_tile);
        for (int e = tid; e < (S * T_K) / 4; e += 256) {
                int tile_row   = e / (T_K / 4);
                int tile_col   = (e % (T_K / 4)) * 4;
                int global_row = b_s + tile_row;
                int global_col = k0 + tile_col;

                uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&dst4[e]));
                const void* gmem_ptr = B;
                int src_bytes = 0;

                if (global_row < num_cols && global_col < K) {
                        gmem_ptr = &B[(size_t)global_row * K + global_col];
                        int valid_elems = min(4, K - global_col);
                        src_bytes = valid_elems * (int)sizeof(float);
                }

                asm volatile(
                        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
        }
}

// Copies one dense BUNDLE_SIZE x S A tile into shared memory with row stride A_STRIDE
template <int BUNDLE_SIZE, int S, int A_STRIDE>
__device__ __forceinline__ void stage_a_tile_async(
        float* __restrict__ dst_a,
        const float* __restrict__ A_tile,
        int tid)
{
        for (int e = tid; e < (BUNDLE_SIZE * S) / 4; e += 256) {
                int a_row = e / (S / 4);
                int a_col = (e % (S / 4)) * 4;
                uint32_t smem_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&dst_a[a_row * A_STRIDE + a_col]));
                asm volatile(
                        "cp.async.cg.shared.global [%0], [%1], 16;\n"
                        :: "r"(smem_addr), "l"(&A_tile[a_row * S + a_col]));
        }
}

template <int BUNDLE_SIZE, int S, int T_K>
__global__ void spmm_seg_vcsr(int num_rows, int num_cols, int K,
                              const int* __restrict__ order,
                              const int* __restrict__ bseg_ptr,
                              const int* __restrict__ seg_ids,
                              const int* __restrict__ blk_ptr,
                              const uint16_t* __restrict__ row_depth,
                              const uint8_t* __restrict__ delta,
                              const float* __restrict__ val,
                              const float* __restrict__ B,
                              float* __restrict__ C)
{
        int tx  = threadIdx.x;
        int r   = threadIdx.y;
        int tid = r * 32 + tx;
        int g   = blockIdx.x;
        int k0  = blockIdx.y * T_K;

        constexpr int COLS_PER_THREAD = T_K / 32;
        float reg[COLS_PER_THREAD];
        #pragma unroll
        for (int c = 0; c < COLS_PER_THREAD; c++) {
                reg[c] = 0.0f;
        }

        bool valid_row = (g * BUNDLE_SIZE + r < num_rows);
        extern __shared__ __align__(16) float smem[];
        float* B_hat[2] = { smem, smem + S * T_K };

        auto stage_tile = [&](int stage, int s_id) {
                int b_s = s_id * S;
                float4* dst4 = reinterpret_cast<float4*>(B_hat[stage]);
                for (int e = tid; e < (S * T_K) / 4; e += BUNDLE_SIZE * 32) {
                        int tile_row   = e / (T_K / 4);
                        int tile_col   = (e % (T_K / 4)) * 4;
                        int global_row = b_s + tile_row;
                        int global_col = k0 + tile_col;

                        uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&dst4[e]));
                        const void* gmem_ptr = B;
                        int src_bytes = 0;

                        if (global_row < num_cols && global_col < K) {
                                gmem_ptr = &B[(size_t)global_row * K + global_col];
                                int valid_elems = min(4, K - global_col);
                                src_bytes = valid_elems * (int)sizeof(float);
                        }

                        asm volatile(
                                "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                                :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
                }
        };

        int seg_begin = bseg_ptr[g];
        int seg_end   = bseg_ptr[g + 1];
        int num_segs  = seg_end - seg_begin;

        if (num_segs > 0) {
                stage_tile(0, seg_ids[seg_begin]);
                asm volatile("cp.async.commit_group;\n" ::);

                for (int step = 0; step < num_segs; step++) {
                        int cur_stage  = step & 1;
                        int next_stage = cur_stage ^ 1;
                        int i          = seg_begin + step;

                        if (step + 1 < num_segs) {
                                stage_tile(next_stage, seg_ids[i + 1]);
                                asm volatile("cp.async.commit_group;\n" ::);
                                asm volatile("cp.async.wait_group 1;\n" ::);
                        } else {
                                asm volatile("cp.async.wait_group 0;\n" ::);
                        }
                        __syncthreads();

                        if (valid_row) {
                                int start    = blk_ptr[i];
                                int my_depth = row_depth[(size_t)i * BUNDLE_SIZE + r];
                                int idx      = start + r;

                                // my_depth counts only this row's real entries, so every slot
                                // visited is real; stored zeros must not end the loop early.
                                #pragma unroll 4
                                for (int n = 0; n < my_depth; n++, idx += BUNDLE_SIZE) {
                                        float a = val[idx]; if (a == 0.0f) break;
                                        int d = delta[idx];
                                        if constexpr (COLS_PER_THREAD % 4 == 0) {
                                                const float4* b_row4 = reinterpret_cast<const float4*>(
                                                        &B_hat[cur_stage][d * T_K]);
                                                #pragma unroll
                                                for (int c4 = 0; c4 < COLS_PER_THREAD / 4; c4++) {
                                                        float4 b4 = b_row4[c4 * 32 + tx];
                                                        reg[c4 * 4 + 0] = fmaf(a, b4.x, reg[c4 * 4 + 0]);
                                                        reg[c4 * 4 + 1] = fmaf(a, b4.y, reg[c4 * 4 + 1]);
                                                        reg[c4 * 4 + 2] = fmaf(a, b4.z, reg[c4 * 4 + 2]);
                                                        reg[c4 * 4 + 3] = fmaf(a, b4.w, reg[c4 * 4 + 3]);
                                                }
                                        } else {
                                                const float2* b_row2 = reinterpret_cast<const float2*>(
                                                        &B_hat[cur_stage][d * T_K]);
                                                #pragma unroll
                                                for (int c2 = 0; c2 < COLS_PER_THREAD / 2; c2++) {
                                                        float2 b2 = b_row2[c2 * 32 + tx];
                                                        reg[c2 * 2 + 0] = fmaf(a, b2.x, reg[c2 * 2 + 0]);
                                                        reg[c2 * 2 + 1] = fmaf(a, b2.y, reg[c2 * 2 + 1]);
                                                }
                                        }
                                }
                        }
                        __syncthreads();
                }
        }

        if (valid_row) {
                int orig_row = order[g * BUNDLE_SIZE + r];
                if constexpr (COLS_PER_THREAD % 4 == 0) {
                        #pragma unroll
                        for (int c4 = 0; c4 < COLS_PER_THREAD / 4; c4++) {
                                int base_col = k0 + c4 * 128 + tx * 4;
                                if (base_col + 3 < K && (K & 3) == 0) {
                                        *reinterpret_cast<float4*>(&C[(size_t)orig_row * K + base_col]) =
                                                make_float4(reg[c4 * 4 + 0], reg[c4 * 4 + 1],
                                                            reg[c4 * 4 + 2], reg[c4 * 4 + 3]);
                                } else {
                                        for (int j = 0; j < 4; j++) {
                                                if (base_col + j < K) {
                                                        C[(size_t)orig_row * K + base_col + j] = reg[c4 * 4 + j];
                                                }
                                        }
                                }
                        }
                } else {
                        #pragma unroll
                        for (int c2 = 0; c2 < COLS_PER_THREAD / 2; c2++) {
                                int base_col = k0 + c2 * 64 + tx * 2;
                                if (base_col + 1 < K && (K & 1) == 0) {
                                        *reinterpret_cast<float2*>(&C[(size_t)orig_row * K + base_col]) =
                                                make_float2(reg[c2 * 2 + 0], reg[c2 * 2 + 1]);
                                } else {
                                        for (int j = 0; j < 2; j++) {
                                                if (base_col + j < K) {
                                                        C[(size_t)orig_row * K + base_col + j] = reg[c2 * 2 + j];
                                                }
                                        }
                                }
                        }
                }
        }
}
__device__ __forceinline__ float4 load_float4_with_bounds_check(
        const float* __restrict__ B,
        int global_row, int global_col,
        int num_cols, int K)
{
        if (global_row < num_cols && global_col + 3 < K && (K & 3) == 0) {
                return *reinterpret_cast<const float4*>(
                        &B[(size_t)global_row * K + global_col]);
        }

        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (global_row < num_cols) {
                size_t base = (size_t)global_row * K + global_col;
                if (global_col + 0 < K) v.x = B[base + 0];
                if (global_col + 1 < K) v.y = B[base + 1];
                if (global_col + 2 < K) v.z = B[base + 2];
                if (global_col + 3 < K) v.w = B[base + 3];
        }
        return v;
}

// VCSR-TC kernel
template <int BUNDLE_SIZE, int S, int T_K>
__global__ void spmm_vcsr_tc(int num_rows, int num_cols, int K,
                             const int* __restrict__ order,
                             const int* __restrict__ bseg_ptr,
                             const int* __restrict__ seg_ids,
                             const float* __restrict__ tc_val,
                             const float* __restrict__ B,
                             float* __restrict__ C)
{
        static_assert(BUNDLE_SIZE == 16 && T_K == 8 * 16 && S % 8 == 0,
                      "TF32 VCSR-TC expects 16-row bundles, 8 warps x 16 columns and S % 8 == 0");
        int tx      = threadIdx.x;
        int warp_id = threadIdx.y;
        int tid     = warp_id * 32 + tx;
        int g       = blockIdx.x;
        int k0      = blockIdx.y * T_K;
        constexpr int WMMA_K   = 8;
        constexpr int A_STRIDE = S + 4; // padding against shared-memory bank conflicts

        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc_frag;
        wmma::fill_fragment(acc_frag, 0.0f);

        __shared__ __align__(128) float B_hat[2][S * T_K];
        __shared__ __align__(128) float A_hat[2][BUNDLE_SIZE * A_STRIDE];

        int seg_begin = bseg_ptr[g];
        int seg_end   = bseg_ptr[g + 1];
        int num_segs  = seg_end - seg_begin;

        if (num_segs > 0) {
                // Prologue: issue async loads for segment 0 into stage 0
                stage_b_tile_async<S, T_K>(
                        B_hat[0], B, seg_ids[seg_begin] * S, k0, num_cols, K, tid);
                stage_a_tile_async<BUNDLE_SIZE, S, A_STRIDE>(
                        A_hat[0], &tc_val[(size_t)seg_begin * BUNDLE_SIZE * S], tid);
                asm volatile("cp.async.commit_group;\n" ::);

                for (int step = 0; step < num_segs; step++) {
                        int cur_stage  = step & 1;
                        int next_stage = cur_stage ^ 1;
                        int i          = seg_begin + step;

                        // Overlap segment (step + 1) fetch with segment (step) compute
                        if (step + 1 < num_segs) {
                                stage_b_tile_async<S, T_K>(
                                        B_hat[next_stage], B, seg_ids[i + 1] * S, k0, num_cols, K, tid);
                                stage_a_tile_async<BUNDLE_SIZE, S, A_STRIDE>(
                                        A_hat[next_stage], &tc_val[(size_t)(i + 1) * BUNDLE_SIZE * S], tid);
                                asm volatile("cp.async.commit_group;\n" ::);
                                asm volatile("cp.async.wait_group 1;\n" ::);
                        } else {
                                asm volatile("cp.async.wait_group 0;\n" ::);
                        }
                        __syncthreads();

                        #pragma unroll
                        for (int ks = 0; ks < S; ks += WMMA_K) {
                                wmma::load_matrix_sync(a_frag, &A_hat[cur_stage][ks], A_STRIDE);
                                wmma::load_matrix_sync(
                                        b_frag, &B_hat[cur_stage][ks * T_K + warp_id * 16], T_K);

                                #pragma unroll
                                for (int t = 0; t < a_frag.num_elements; t++) {
                                        a_frag.x[t] = wmma::__float_to_tf32(a_frag.x[t]);
                                }
                                #pragma unroll
                                for (int t = 0; t < b_frag.num_elements; t++) {
                                        b_frag.x[t] = wmma::__float_to_tf32(b_frag.x[t]);
                                }

                                wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                        }
                        __syncthreads();
                }
        }

        float* C_hat = B_hat[0];
        wmma::store_matrix_sync(&C_hat[warp_id * 16], acc_frag, T_K, wmma::mem_row_major);
        __syncthreads();

        for (int e = tid; e < BUNDLE_SIZE * T_K; e += 256) {
                int r   = e / T_K;
                int kk  = e % T_K;
                int col = k0 + kk;
                if (g * BUNDLE_SIZE + r < num_rows && col < K) {
                        int orig_row = order[g * BUNDLE_SIZE + r];
                        C[(size_t)orig_row * K + col] = C_hat[e];
                }
        }
}

template <int BUNDLE_SIZE, int S, int T_K, int B_STRIDE, int A_STRIDE>
__device__ __forceinline__ void stage_b_and_a_async_fp16(
        __half* __restrict__ dst_b,
        __half* __restrict__ dst_a,
        const __half* __restrict__ B,
        const __half* __restrict__ A_tile,
        int b_s, int k0, int num_cols, int K, int tid)
{
        for (int e = tid; e < (S * T_K) / 8; e += 256) {
                int tile_row   = e / (T_K / 8);
                int tile_col   = (e % (T_K / 8)) * 8;
                int global_row = b_s + tile_row;
                int global_col = k0 + tile_col;

                uint32_t smem_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&dst_b[tile_row * B_STRIDE + tile_col]));
                const void* gmem_ptr = B;
                int src_bytes = 0;

                if (global_row < num_cols && global_col < K) {
                        gmem_ptr = &B[(size_t)global_row * K + global_col];
                        int valid_elems = min(8, K - global_col);
                        src_bytes = valid_elems * (int)sizeof(__half);
                }

                asm volatile(
                        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
        }

        for (int e = tid; e < (BUNDLE_SIZE * S) / 8; e += 256) {
                int a_row = e / (S / 8);
                int a_col = (e % (S / 8)) * 8;
                uint32_t a_smem_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&dst_a[a_row * A_STRIDE + a_col]));
                const void* a_gmem_ptr = &A_tile[a_row * S + a_col];
                asm volatile(
                        "cp.async.cg.shared.global [%0], [%1], 16;\n"
                        :: "r"(a_smem_addr), "l"(a_gmem_ptr));
        }
}
template <int BUNDLE_SIZE, int S, int T_K>
__global__ void spmm_vcsr_tc_fp16(int num_rows, int num_cols, int K,
                                  const int* __restrict__ order,
                                  const int* __restrict__ bseg_ptr,
                                  const int* __restrict__ seg_ids,
                                  const __half* __restrict__ tc_val,
                                  const __half* __restrict__ B,
                                  float* __restrict__ C)
{
        static_assert(BUNDLE_SIZE == 16 && T_K == 8 * 16 && S % 16 == 0,
                      "FP16 VCSR-TC expects 16-row bundles, 8 warps x 16 columns and S % 16 == 0");
        int tx      = threadIdx.x;
        int warp_id = threadIdx.y;
        int tid     = warp_id * 32 + tx;
        int g       = blockIdx.x;
        int k0      = blockIdx.y * T_K;
        constexpr int WMMA_K   = 16;
        constexpr int B_STRIDE = T_K + 8;
        constexpr int A_STRIDE = S + 8;

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
        wmma::fill_fragment(acc_frag, 0.0f);

        __shared__ __align__(16) __half B_hat[2][S * B_STRIDE];
        __shared__ __align__(16) __half A_hat[2][BUNDLE_SIZE * A_STRIDE];

        int seg_begin = bseg_ptr[g];
        int seg_end   = bseg_ptr[g + 1];
        int num_segs  = seg_end - seg_begin;

        if (num_segs > 0) {
                stage_b_and_a_async_fp16<BUNDLE_SIZE, S, T_K, B_STRIDE, A_STRIDE>(
                        B_hat[0], A_hat[0], B,
                        &tc_val[(size_t)seg_begin * BUNDLE_SIZE * S],
                        seg_ids[seg_begin] * S, k0, num_cols, K, tid);
                asm volatile("cp.async.commit_group;\n" ::);

                for (int step = 0; step < num_segs; step++) {
                        int cur_stage  = step & 1;
                        int next_stage = cur_stage ^ 1;
                        int i          = seg_begin + step;

                        if (step + 1 < num_segs) {
                                stage_b_and_a_async_fp16<BUNDLE_SIZE, S, T_K, B_STRIDE, A_STRIDE>(
                                        B_hat[next_stage], A_hat[next_stage], B,
                                        &tc_val[(size_t)(i + 1) * BUNDLE_SIZE * S],
                                        seg_ids[i + 1] * S, k0, num_cols, K, tid);
                                asm volatile("cp.async.commit_group;\n" ::);
                                asm volatile("cp.async.wait_group 1;\n" ::);
                        } else {
                                asm volatile("cp.async.wait_group 0;\n" ::);
                        }
                        __syncthreads();

                        #pragma unroll
                        for (int ks = 0; ks < S; ks += WMMA_K) {
                                wmma::load_matrix_sync(a_frag, &A_hat[cur_stage][ks], A_STRIDE);
                                wmma::load_matrix_sync(
                                        b_frag, &B_hat[cur_stage][ks * B_STRIDE + warp_id * 16], B_STRIDE);
                                wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                        }
                        __syncthreads();
                }
        }

        float* C_hat = reinterpret_cast<float*>(B_hat);
        wmma::store_matrix_sync(&C_hat[warp_id * 16], acc_frag, T_K, wmma::mem_row_major);
        __syncthreads();

        for (int e = tid; e < BUNDLE_SIZE * T_K; e += 256) {
                int r   = e / T_K;
                int kk  = e % T_K;
                int col = k0 + kk;
                if (g * BUNDLE_SIZE + r < num_rows && col < K) {
                        int orig_row = order[g * BUNDLE_SIZE + r];
                        C[(size_t)orig_row * K + col] = C_hat[e];
                }
        }
}

// TMA and mbarrier transaction counts need sm_90 (Hopper) or newer. On older targets
// these compile to empty stubs and the host skips the TMA benchmark.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define VCSR_HAS_TMA 1
#else
#define VCSR_HAS_TMA 0
#endif

__device__ __forceinline__ void tma_load_b_and_a(
        __half* dst_b_smem,
        __half* dst_a_smem,
        const CUtensorMap* tensor_map_B,
        const __half* src_a_gmem,
        uint64_t* mbar_ptr,
        int32_t coord_x,
        int32_t coord_y,
        uint32_t b_bytes,
        uint32_t a_bytes)
{
#if VCSR_HAS_TMA
        uint32_t b_smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_b_smem));
        uint32_t a_smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_a_smem));
        uint32_t mbar_addr   = static_cast<uint32_t>(__cvta_generic_to_shared(mbar_ptr));
        uint32_t total_bytes = b_bytes + a_bytes;

        asm volatile(
                "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                " [%2], [%3, {%4, %5}], [%0];\n"
                "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
                " [%6], [%7], %8, [%0];\n"
                :: "r"(mbar_addr), "r"(total_bytes),
                   "r"(b_smem_addr), "l"(tensor_map_B), "r"(coord_x), "r"(coord_y),
                   "r"(a_smem_addr), "l"(src_a_gmem), "r"(a_bytes)
                : "memory");
#endif
}

__device__ __forceinline__ void wait_mbarrier_parity(uint64_t* mbar_ptr, uint32_t phase) {
#if VCSR_HAS_TMA
        uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar_ptr));
        asm volatile(
                "{\n"
                ".reg .pred p;\n"
                "WAIT_MBAR_%=:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
                "@!p bra WAIT_MBAR_%=;\n"
                "}\n"
                :: "r"(mbar_addr), "r"(phase)
                : "memory");
#endif
}

template <int BUNDLE_SIZE, int S, int T_K>
__global__ void spmm_vcsr_tc_fp16_tma(int num_rows, int K,
                                      const int* __restrict__ order,
                                      const int* __restrict__ bseg_ptr,
                                      const int* __restrict__ seg_ids,
                                      const __half* __restrict__ tc_val,
                                      const __grid_constant__ CUtensorMap tensor_map_B,
                                      float* __restrict__ C)
{
#if VCSR_HAS_TMA
        static_assert(BUNDLE_SIZE == 16 && T_K == 8 * 16 && S % 16 == 0,
                      "FP16 VCSR-TC expects 16-row bundles, 8 warps x 16 columns and S % 16 == 0");
        int tx      = threadIdx.x;
        int warp_id = threadIdx.y;
        int tid     = warp_id * 32 + tx;
        int g       = blockIdx.x;
        int k0      = blockIdx.y * T_K;
        constexpr int WMMA_K = 16;
        constexpr uint32_t B_TILE_BYTES = S * T_K * sizeof(__half);
        constexpr uint32_t A_TILE_BYTES = BUNDLE_SIZE * S * sizeof(__half);

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
        wmma::fill_fragment(acc_frag, 0.0f);

        __shared__ __align__(128) __half B_hat[2][S * T_K];
        __shared__ __align__(128) __half A_hat[2][BUNDLE_SIZE * S];
        __shared__ __align__(8) uint64_t mbar[2];

        if (tid == 0) {
                uint32_t m0 = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[0]));
                uint32_t m1 = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[1]));
                uint32_t arrive_count = 1u;
                asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(m0), "r"(arrive_count));
                asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(m1), "r"(arrive_count));
                asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
        }
        __syncthreads();

        int seg_begin = bseg_ptr[g];
        int seg_end   = bseg_ptr[g + 1];
        int num_segs  = seg_end - seg_begin;

        if (num_segs > 0) {
                if (tid == 0) {
                        tma_load_b_and_a(
                                B_hat[0], A_hat[0], &tensor_map_B,
                                &tc_val[(size_t)seg_begin * BUNDLE_SIZE * S],
                                &mbar[0], k0, seg_ids[seg_begin] * S,
                                B_TILE_BYTES, A_TILE_BYTES);
                }

                for (int step = 0; step < num_segs; step++) {
                        int cur_stage  = step & 1;
                        int next_stage = cur_stage ^ 1;
                        int i          = seg_begin + step;

                        if (step + 1 < num_segs && tid == 0) {
                                tma_load_b_and_a(
                                        B_hat[next_stage], A_hat[next_stage], &tensor_map_B,
                                        &tc_val[(size_t)(i + 1) * BUNDLE_SIZE * S],
                                        &mbar[next_stage], k0, seg_ids[i + 1] * S,
                                        B_TILE_BYTES, A_TILE_BYTES);
                        }

                        uint32_t phase = (step >> 1) & 1;
                        wait_mbarrier_parity(&mbar[cur_stage], phase);

                        #pragma unroll
                        for (int ks = 0; ks < S; ks += WMMA_K) {
                                wmma::load_matrix_sync(a_frag, &A_hat[cur_stage][ks], S);
                                wmma::load_matrix_sync(
                                        b_frag, &B_hat[cur_stage][ks * T_K + warp_id * 16], T_K);
                                wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                        }

                        __syncthreads();
                }
        }

        float* C_hat = reinterpret_cast<float*>(B_hat);
        wmma::store_matrix_sync(&C_hat[warp_id * 16], acc_frag, T_K, wmma::mem_row_major);
        __syncthreads();

        for (int e = tid; e < BUNDLE_SIZE * T_K; e += 256) {
                int r   = e / T_K;
                int kk  = e % T_K;
                int col = k0 + kk;
                if (g * BUNDLE_SIZE + r < num_rows && col < K) {
                        int orig_row = order[g * BUNDLE_SIZE + r];
                        C[(size_t)orig_row * K + col] = C_hat[e];
                }
        }
#endif
}
void spmm_cpu_ref(int num_rows, int K,
                const std::vector<int>& row_ptr,
                const std::vector<int>& col_idx,
                const std::vector<float>& values,
                const std::vector<float>& B,
                std::vector<float>& C)
{
        C.assign((size_t)num_rows * K, 0.0f);
        std::vector<double> acc(K);
        for (int i = 0; i < num_rows; i++) {
                std::fill(acc.begin(), acc.end(), 0.0);
                for (int p = row_ptr[i]; p < row_ptr[i + 1]; p++) {
                        int j = col_idx[p];
                        double a = values[p];
                        const float* Bj = &B[(size_t)j * K];
                        for (int k = 0; k < K; k++) {
                                acc[k] += a * Bj[k];
                        }
                }
                for (int k = 0; k < K; k++) C[(size_t)i * K + k] = (float)acc[k];
        }
}

void spmm_ref_row(int i, int K,
                  const std::vector<int>& row_ptr,
                  const std::vector<int>& col_idx,
                  const std::vector<float>& values,
                  const std::vector<float>& B,
                  float* out)
{
        std::vector<double> acc(K, 0.0);
        for (int p = row_ptr[i]; p < row_ptr[i + 1]; p++) {
                int    j = col_idx[p];
                double a = values[p];
                const float* Bj = &B[(size_t)j * K];
                for (int k = 0; k < K; k++)
                        acc[k] += a * Bj[k];
        }
        for (int k = 0; k < K; k++) out[k] = (float)acc[k];
}

std::vector<float> spmm_ref_rows(const std::vector<int>& rows, int K,
                                 const std::vector<int>& row_ptr,
                                 const std::vector<int>& col_idx,
                                 const std::vector<float>& values,
                                 const std::vector<float>& B)
{
        std::vector<float> ref(rows.size() * (size_t)K);
        for (size_t s = 0; s < rows.size(); s++)
                spmm_ref_row(rows[s], K, row_ptr, col_idx, values, B, &ref[s * K]);
        return ref;
}

inline float float_to_tf32_host(float x) {
        uint32_t u;
        std::memcpy(&u, &x, sizeof(u));
        if ((u & 0x7f800000u) == 0x7f800000u) return x; // NaN or Inf
        u = (u + 0x1000u) & 0xffffe000u;                // round-to-nearest-away
        float out;
        std::memcpy(&out, &u, sizeof(out));
        return out;
}

enum class RefPrec { FP32, TF32, FP16 };

std::vector<float> spmm_ref_rows_prec(const std::vector<int>& rows, int K,
                                      const std::vector<int>& row_ptr,
                                      const std::vector<int>& col_idx,
                                      const std::vector<float>& values,
                                      const std::vector<float>& B,
                                      RefPrec prec,
                                      std::vector<float>* abs_sum_out = nullptr)
{
        std::vector<float> ref(rows.size() * (size_t)K, 0.0f);
        if (abs_sum_out) abs_sum_out->assign(rows.size() * (size_t)K, 0.0f);

        auto quant = [&](float x) -> double {
                if (prec == RefPrec::FP16) return (double)__half2float(__float2half(x));
                if (prec == RefPrec::TF32) return (double)float_to_tf32_host(x);
                return (double)x;
        };

        std::vector<double> acc(K), abs_acc(K);
        for (size_t s = 0; s < rows.size(); s++) {
                int i = rows[s];
                std::fill(acc.begin(), acc.end(), 0.0);
                std::fill(abs_acc.begin(), abs_acc.end(), 0.0);
                for (int p = row_ptr[i]; p < row_ptr[i + 1]; p++) {
                        int j = col_idx[p];
                        double a = quant(values[p]);
                        const float* Bj = &B[(size_t)j * K];
                        for (int k = 0; k < K; k++) {
                                double b = quant(Bj[k]);
                                acc[k] += a * b;
                                abs_acc[k] += std::fabs(a * b);
                        }
                }
                for (int k = 0; k < K; k++) {
                        ref[s * K + k] = (float)acc[k];
                        if (abs_sum_out) (*abs_sum_out)[s * K + k] = (float)abs_acc[k];
                }
        }
        return ref;
}

// Reference for one input precision: inputs rounded the way the kernel rounds them,
// plus sum(|a*b|) per output so the tolerance scales with accumulation error.
struct PrecRef {
        std::vector<float> val;
        std::vector<float> abs_sum;
};

// Tolerances are relative to sum(|a*b|). FP32 kernels accumulate the same FP32 inputs;
// TF32/FP16 kernels are compared against a reference with identically rounded inputs.
constexpr float TOL_FP32    = 1e-4f;
constexpr float TOL_REDUCED = 1e-3f;

bool check_rows_diag(const char* name, const std::vector<float>& C,
                     const std::vector<int>& rows,
                     const std::vector<float>& ref_quant,
                     const std::vector<float>& abs_sum,
                     int K, float tol_scale)
{
        float max_err = 0.0f;
        int worst_i = -1, worst_k = -1;
        float worst_got = 0.0f, worst_want = 0.0f, worst_cond = 0.0f;

        for (size_t s = 0; s < rows.size(); s++) {
                int i = rows[s];
                for (int k = 0; k < K; k++) {
                        float want = ref_quant[s * K + k];
                        float got  = C[(size_t)i * K + k];
                        float err  = fabsf(got - want);
                        // Scale tolerance by sum(|a*b|) to account for FP32 accumulation order
                        float tol  = tol_scale * fmaxf(1.0f, abs_sum[s * K + k]);
                        if (err > max_err) {
                                max_err    = err;
                                worst_i    = i;
                                worst_k    = k;
                                worst_got  = got;
                                worst_want = want;
                                worst_cond = abs_sum[s * K + k];
                        }
                        if (!std::isfinite(got) || err > tol) {
                                printf("%-12s MISMATCH at C[%d][%d]: got %g, want_quant %g "
                                       "(err=%g, sum|ab|=%g)\n",
                                       name, i, k, got, want, err, abs_sum[s * K + k]);
                                return false;
                        }
                }
        }
        printf("%-12s MATCH vs quantized ref (max_err=%.2e at C[%d][%d], "
               "got=%g, want=%g, sum|ab|=%.2e)\n",
               name, max_err, worst_i, worst_k, worst_got, worst_want, worst_cond);
        return true;
}

bool check_rows_diag(const char* name, const std::vector<float>& C,
                     const std::vector<int>& rows, const PrecRef& ref,
                     int K, float tol_scale)
{
        return check_rows_diag(name, C, rows, ref.val, ref.abs_sum, K, tol_scale);
}

// Appended to timing lines of kernels whose output did not match the reference
const char* invalid_tag(bool ok) {
        return ok ? "" : "  [INVALID: failed correctness check]";
}

std::vector<float> make_B(int N, int K) {
        std::vector<float> B((size_t)N * K);
        for (size_t j = 0; j < (size_t)N; j++)
                for (int k = 0; k < K; k++)
                        B[j * K + k] = (float)((int)((j * 7 + k) % 13) - 6) / 8.0f;
        return B;
}
std::vector<int> sample_rows(int M, int count) {
        std::vector<int> rows = {0, 1, 15, 16, 17, 31, 32, 33, M / 2, M - 2, M - 1};
        for (int s = 0; s < count; s++) rows.push_back((int)((long long)s * M / count));
        std::vector<int> out;
        for (int r : rows) if (r >= 0 && r < M) out.push_back(r);
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
}
bool self_test() {
        std::vector<int>   row_ptr = {0, 2, 3, 5, 5};
        std::vector<int>   col_idx = {0, 3, 2, 1, 3};
        std::vector<float> values  = {2, 1, 3, 4, 5};
        std::vector<float> B       = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<float> want    = {9, 12, 15, 18, 47, 56, 0, 0};

        std::vector<float> got = spmm_ref_rows({0, 1, 2, 3}, 2, row_ptr, col_idx, values, B);
        bool ok = (got == want);
        printf("Reference self-test: %s\n", ok ? "pass" : "FAIL");
        if (!ok)
                for (int i = 0; i < 8; i++) printf("  [%d] got %g want %g\n", i, got[i], want[i]);
        return ok;
}

float bench_cusparse(int num_rows, int num_cols, int K,
                     const std::vector<int>& row_ptr,
                     const std::vector<int>& col_idx,
                     const std::vector<float>& values,
                     const float* d_B, float* d_C,
                     const std::vector<int>& rows,
                     const PrecRef& ref,
                     bool& ok)
{
        int*   d_row_ptr = to_device(row_ptr);
        int*   d_col_idx = to_device(col_idx);
        float* d_values  = to_device(values);

        cusparseHandle_t handle;
        CUSPARSE_CHECK(cusparseCreate(&handle));

        cusparseSpMatDescr_t matA;
        cusparseDnMatDescr_t matB, matC;
        CUSPARSE_CHECK(cusparseCreateCsr(
                &matA, num_rows, num_cols, (int64_t)values.size(),
                d_row_ptr, d_col_idx, d_values,
                CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
        CUSPARSE_CHECK(cusparseCreateDnMat(
                &matB, num_cols, K, K, (void*)d_B, CUDA_R_32F, CUSPARSE_ORDER_ROW));
        CUSPARSE_CHECK(cusparseCreateDnMat(
                &matC, num_rows, K, K, (void*)d_C, CUDA_R_32F, CUSPARSE_ORDER_ROW));

        float alpha = 1.0f, beta = 0.0f;
        size_t buf_size = 0;
        CUSPARSE_CHECK(cusparseSpMM_bufferSize(
                handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matB, &beta, matC, CUDA_R_32F,
                CUSPARSE_SPMM_ALG_DEFAULT, &buf_size));

        void* d_buf = nullptr;
        if (buf_size > 0) CUDA_CHECK(cudaMalloc(&d_buf, buf_size));

        // Correctness run
        size_t C_elems = (size_t)num_rows * K;
        CUDA_CHECK(cudaMemset(d_C, 0, C_elems * sizeof(float)));
        CUSPARSE_CHECK(cusparseSpMM(
                handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, matB, &beta, matC, CUDA_R_32F,
                CUSPARSE_SPMM_ALG_DEFAULT, d_buf));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> C_cusp(C_elems);
        CUDA_CHECK(cudaMemcpy(C_cusp.data(), d_C, C_elems * sizeof(float), cudaMemcpyDeviceToHost));
        ok = check_rows_diag("cuSPARSE", C_cusp, rows, ref, K, TOL_FP32);

        // Warmup + 10 timed runs
        for (int w = 0; w < 3; w++) {
                CUSPARSE_CHECK(cusparseSpMM(
                        handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha, matA, matB, &beta, matC, CUDA_R_32F,
                        CUSPARSE_SPMM_ALG_DEFAULT, d_buf));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t ev_start, ev_stop;
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_stop));

        constexpr int ITERS = 10;
        std::vector<float> times_ms(ITERS);
        for (int it = 0; it < ITERS; it++) {
                CUDA_CHECK(cudaEventRecord(ev_start));
                CUSPARSE_CHECK(cusparseSpMM(
                        handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha, matA, matB, &beta, matC, CUDA_R_32F,
                        CUSPARSE_SPMM_ALG_DEFAULT, d_buf));
                CUDA_CHECK(cudaEventRecord(ev_stop));
                CUDA_CHECK(cudaEventSynchronize(ev_stop));
                CUDA_CHECK(cudaEventElapsedTime(&times_ms[it], ev_start, ev_stop));
        }

        std::sort(times_ms.begin(), times_ms.end());
        float median_ms = 0.5f * (times_ms[ITERS / 2 - 1] + times_ms[ITERS / 2]);
        double gflops = (2.0 * (double)values.size() * (double)K) / (median_ms * 1e6);
        printf("cuSPARSE:    median = %.3f ms, %.1f GFLOP/s%s\n", median_ms, gflops, invalid_tag(ok));

        CUDA_CHECK(cudaEventDestroy(ev_start));
        CUDA_CHECK(cudaEventDestroy(ev_stop));
        if (d_buf) CUDA_CHECK(cudaFree(d_buf));
        CUSPARSE_CHECK(cusparseDestroySpMat(matA));
        CUSPARSE_CHECK(cusparseDestroyDnMat(matB));
        CUSPARSE_CHECK(cusparseDestroyDnMat(matC));
        CUSPARSE_CHECK(cusparseDestroy(handle));
        CUDA_CHECK(cudaFree(d_row_ptr));
        CUDA_CHECK(cudaFree(d_col_idx));
        CUDA_CHECK(cudaFree(d_values));
        return median_ms;
}
template <int BUNDLE_SIZE, int S_TUNE, int TK_TUNE>
bool bench_seg_vcsr_tuned(
        int num_rows, int num_cols, int K, int window_bundles,
        const std::vector<int>& row_ptr,
        const std::vector<int>& col_idx,
        const std::vector<float>& values,
        const float* d_B, float* d_C,
        const std::vector<int>& rows,
        const PrecRef& ref,
        float cusp_ms)
{
        size_t smem_bytes = 2ULL * S_TUNE * TK_TUNE * sizeof(float);
        int device = 0, smem_limit = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&smem_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        if (smem_bytes > (size_t)smem_limit) {
                printf("SegVCSR(S=%d,TK=%d): skipped (needs %zu KB shared memory, GPU allows %d KB)\n",
                       S_TUNE, TK_TUNE, smem_bytes / 1024, smem_limit / 1024);
                return true;
        }

        SegVCSR seg = csr_to_seg_vcsr(
                row_ptr.data(), col_idx.data(), values.data(),
                num_rows, num_cols, BUNDLE_SIZE, S_TUNE, window_bundles);
        int* d_order       = to_device(seg.order);
        int* d_bseg_ptr    = to_device(seg.bseg_ptr);
        int* d_seg_ids     = to_device(seg.seg_ids);
        int* d_blk_ptr     = to_device(seg.blk_ptr);
        uint16_t* d_row_depth = to_device(seg.row_depth);
        uint8_t* d_delta   = to_device(seg.delta);
        float* d_val       = to_device(seg.val);

        CUDA_CHECK(cudaFuncSetAttribute(
                spmm_seg_vcsr<BUNDLE_SIZE, S_TUNE, TK_TUNE>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)smem_bytes));

        dim3 block(32, BUNDLE_SIZE);
        dim3 grid(seg.num_bundles, (K + TK_TUNE - 1) / TK_TUNE);

        size_t C_elems = (size_t)num_rows * K;
        CUDA_CHECK(cudaMemset(d_C, 0, C_elems * sizeof(float)));
        spmm_seg_vcsr<BUNDLE_SIZE, S_TUNE, TK_TUNE><<<grid, block, smem_bytes>>>(
                num_rows, num_cols, K,
                d_order, d_bseg_ptr, d_seg_ids, d_blk_ptr, d_row_depth, d_delta, d_val,
                d_B, d_C);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> C_host(C_elems);
        CUDA_CHECK(cudaMemcpy(C_host.data(), d_C, C_elems * sizeof(float), cudaMemcpyDeviceToHost));
        char label[64];
        snprintf(label, sizeof(label), "SegVCSR(S=%d,TK=%d)", S_TUNE, TK_TUNE);
        bool ok = check_rows_diag(label, C_host, rows, ref, K, TOL_FP32);

        for (int w = 0; w < 3; w++) {
                spmm_seg_vcsr<BUNDLE_SIZE, S_TUNE, TK_TUNE><<<grid, block, smem_bytes>>>(
                        num_rows, num_cols, K,
                        d_order, d_bseg_ptr, d_seg_ids, d_blk_ptr, d_row_depth, d_delta, d_val,
                        d_B, d_C);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t st, sp;
        CUDA_CHECK(cudaEventCreate(&st));
        CUDA_CHECK(cudaEventCreate(&sp));
        std::vector<float> times(10);
        for (int it = 0; it < 10; it++) {
                CUDA_CHECK(cudaEventRecord(st));
                spmm_seg_vcsr<BUNDLE_SIZE, S_TUNE, TK_TUNE><<<grid, block, smem_bytes>>>(
                        num_rows, num_cols, K,
                        d_order, d_bseg_ptr, d_seg_ids, d_blk_ptr, d_row_depth, d_delta, d_val,
                        d_B, d_C);
                CUDA_CHECK(cudaEventRecord(sp));
                CUDA_CHECK(cudaEventSynchronize(sp));
                CUDA_CHECK(cudaEventElapsedTime(&times[it], st, sp));
        }
        std::sort(times.begin(), times.end());
        float med_ms = 0.5f * (times[4] + times[5]);
        double gflops = (2.0 * (double)values.size() * (double)K) / (med_ms * 1e6);
        printf("%s: active_segs=%zu, median = %.3f ms, %.1f GFLOP/s (%.2fx vs cuSPARSE)%s\n",
               label, seg.seg_ids.size(), med_ms, gflops, cusp_ms / med_ms, invalid_tag(ok));

        CUDA_CHECK(cudaEventDestroy(st));
        CUDA_CHECK(cudaEventDestroy(sp));
        CUDA_CHECK(cudaFree(d_order));
        CUDA_CHECK(cudaFree(d_bseg_ptr));
        CUDA_CHECK(cudaFree(d_seg_ids));
        CUDA_CHECK(cudaFree(d_blk_ptr));
        CUDA_CHECK(cudaFree(d_row_depth));
        CUDA_CHECK(cudaFree(d_delta));
        CUDA_CHECK(cudaFree(d_val));
        return ok;
}
int main(int argc, char** argv) {
        if (!self_test()) return 1;

        if (argc < 2) {
                printf("Usage: %s matrix.mtx [K] [window_bundles]\n", argv[0]);
                return 1;
        }
        int K              = (argc > 2) ? atoi(argv[2]) : 128;
        int window_bundles = (argc > 3) ? atoi(argv[3]) : 2048;

        // cp.async copies 16 bytes from 16-byte-aligned addresses: 4 floats (FP32) or 8 halves (FP16)
        if (K <= 0 || K % 8 != 0) {
                fprintf(stderr, "Error: K must be a positive multiple of 8 (got %d).\n", K);
                return 1;
        }

        constexpr int BUNDLE_SIZE = 16;
        constexpr int S           = 32;
        constexpr int T_K         = 128;

        // Load A
        int num_rows, num_cols;
        std::vector<int>   row_ptr, col_idx;
        std::vector<float> values;
        if (!read_mtx(argv[1], num_rows, num_cols, row_ptr, col_idx, values)) return 1;
        int merged = normalize_csr(num_rows, row_ptr, col_idx, values);
        size_t nnz = values.size();
        printf("Loaded %d x %d, nnz = %zu, K = %d\n", num_rows, num_cols, nnz, K);
        if (merged > 0) printf("Merged %d duplicate entries\n", merged);

        bool all_ok = true;

        // Dense B and sampled CPU references, one per input precision
        std::vector<float> B    = make_B(num_cols, K);
        std::vector<int>   rows = sample_rows(num_rows, 2000);

        auto t0 = std::chrono::high_resolution_clock::now();
        PrecRef ref_fp32, ref_tf32, ref_fp16;
        ref_fp32.val = spmm_ref_rows_prec(rows, K, row_ptr, col_idx, values, B, RefPrec::FP32, &ref_fp32.abs_sum);
        ref_tf32.val = spmm_ref_rows_prec(rows, K, row_ptr, col_idx, values, B, RefPrec::TF32, &ref_tf32.abs_sum);
        ref_fp16.val = spmm_ref_rows_prec(rows, K, row_ptr, col_idx, values, B, RefPrec::FP16, &ref_fp16.abs_sum);
        auto t1 = std::chrono::high_resolution_clock::now();
        printf("CPU reference: %zu rows in %.1f ms\n", rows.size(),
               std::chrono::duration<double, std::milli>(t1 - t0).count());

        // Build Segmented VCSR
        auto t2 = std::chrono::high_resolution_clock::now();
        SegVCSR seg = csr_to_seg_vcsr(row_ptr.data(), col_idx.data(), values.data(),
                                      num_rows, num_cols, BUNDLE_SIZE, S, window_bundles);
        auto t3 = std::chrono::high_resolution_clock::now();
        printf("SegVCSR build: %.1f ms (bundles=%d, active_segs=%zu, padded_vals=%zu, fill=%.1f%%)\n",
               std::chrono::duration<double, std::milli>(t3 - t2).count(),
               seg.num_bundles, seg.seg_ids.size(), seg.val.size(),
               100.0 * (double)nnz / std::max((size_t)1, seg.val.size()));

        // Upload to GPU
        int*   d_order    = to_device(seg.order);
        int*   d_bseg_ptr = to_device(seg.bseg_ptr);
        int*   d_seg_ids  = to_device(seg.seg_ids);
        int*   d_blk_ptr  = to_device(seg.blk_ptr);
        uint16_t* d_row_depth = to_device(seg.row_depth);
        uint8_t*   d_delta    = to_device(seg.delta);
        float* d_val      = to_device(seg.val);
        float* d_B        = to_device(B);

        float* d_C = nullptr;
        size_t C_elems = (size_t)num_rows * K;
        CUDA_CHECK(cudaMalloc(&d_C, C_elems * sizeof(float)));

        dim3 block(32, BUNDLE_SIZE);
        dim3 grid(seg.num_bundles, (K + T_K - 1) / T_K);
        size_t base_smem = 2ULL * S * T_K * sizeof(float);
        // Correctness run
        CUDA_CHECK(cudaMemset(d_C, 0, C_elems * sizeof(float)));
        spmm_seg_vcsr<BUNDLE_SIZE, S, T_K><<<grid, block, base_smem>>>(
                num_rows, num_cols, K,
                d_order, d_bseg_ptr, d_seg_ids, d_blk_ptr, d_row_depth, d_delta, d_val,
                d_B, d_C);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> C_gpu(C_elems);
        CUDA_CHECK(cudaMemcpy(C_gpu.data(), d_C, C_elems * sizeof(float), cudaMemcpyDeviceToHost));
        bool seg_ok = check_rows_diag("SegVCSR-GPU", C_gpu, rows, ref_fp32, K, TOL_FP32);
        all_ok &= seg_ok;


        // Warmup + 10 timed runs (median, matching Section 5.1)
        for (int w = 0; w < 3; w++) {
                spmm_seg_vcsr<BUNDLE_SIZE, S, T_K><<<grid, block, base_smem>>>(
                        num_rows, num_cols, K,
                        d_order, d_bseg_ptr, d_seg_ids, d_blk_ptr, d_row_depth, d_delta, d_val,
                        d_B, d_C);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t ev_start, ev_stop;
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_stop));

        constexpr int ITERS = 10;
        std::vector<float> times_ms(ITERS);
        for (int it = 0; it < ITERS; it++) {
                CUDA_CHECK(cudaEventRecord(ev_start));
                spmm_seg_vcsr<BUNDLE_SIZE, S, T_K><<<grid, block, base_smem>>>(
                        num_rows, num_cols, K,
                        d_order, d_bseg_ptr, d_seg_ids, d_blk_ptr, d_row_depth, d_delta, d_val,
                        d_B, d_C);
                CUDA_CHECK(cudaEventRecord(ev_stop));
                CUDA_CHECK(cudaEventSynchronize(ev_stop));
                CUDA_CHECK(cudaEventElapsedTime(&times_ms[it], ev_start, ev_stop));
        }

        std::sort(times_ms.begin(), times_ms.end());
        float median_ms = 0.5f * (times_ms[ITERS / 2 - 1] + times_ms[ITERS / 2]);
        double gflops = (2.0 * (double)nnz * (double)K) / (median_ms * 1e6);
        printf("SegVCSR-GPU: median = %.3f ms, %.1f GFLOP/s%s\n", median_ms, gflops, invalid_tag(seg_ok));
        bool cusp_ok = false;
        float cusp_ms = bench_cusparse(num_rows, num_cols, K, row_ptr, col_idx, values,
                                       d_B, d_C, rows, ref_fp32, cusp_ok);
        all_ok &= cusp_ok;
        // --- VCSR-TC (TF32 WMMA) ---
        std::vector<float> tc_val = build_tc_tiles(seg);
        float* d_tc_val = to_device(tc_val);
        dim3 block_tc(32, 8);
        size_t C_tc_elems = (size_t)num_rows * K;

        // Correctness run (zero d_C first so stale values from cuSPARSE cannot mask bugs)
        CUDA_CHECK(cudaMemset(d_C, 0, C_tc_elems * sizeof(float)));
        spmm_vcsr_tc<BUNDLE_SIZE, S, T_K><<<grid, block_tc>>>(
                num_rows, num_cols, K,
                d_order, d_bseg_ptr, d_seg_ids, d_tc_val,
                d_B, d_C);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> C_tc(C_tc_elems);
        CUDA_CHECK(cudaMemcpy(C_tc.data(), d_C, C_tc_elems * sizeof(float), cudaMemcpyDeviceToHost));
        bool tc_ok = check_rows_diag("VCSR-TC", C_tc, rows, ref_tf32, K, TOL_REDUCED);
        all_ok &= tc_ok;

        // Warmup + 10 timed runs
        for (int w = 0; w < 3; w++) {
               spmm_vcsr_tc<BUNDLE_SIZE, S, T_K><<<grid, block_tc>>>(
                        num_rows, num_cols, K,
                        d_order, d_bseg_ptr, d_seg_ids, d_tc_val,
                        d_B, d_C);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t tc_start, tc_stop;
        CUDA_CHECK(cudaEventCreate(&tc_start));
        CUDA_CHECK(cudaEventCreate(&tc_stop));

        constexpr int TC_ITERS = 10;
        std::vector<float> tc_times(TC_ITERS);
        for (int it = 0; it < TC_ITERS; it++) {
                CUDA_CHECK(cudaEventRecord(tc_start));
                spmm_vcsr_tc<BUNDLE_SIZE, S, T_K><<<grid, block_tc>>>(
                        num_rows, num_cols, K,
                        d_order, d_bseg_ptr, d_seg_ids, d_tc_val,
                        d_B, d_C);
                CUDA_CHECK(cudaEventRecord(tc_stop));
                CUDA_CHECK(cudaEventSynchronize(tc_stop));
                CUDA_CHECK(cudaEventElapsedTime(&tc_times[it], tc_start, tc_stop));
        }

        std::sort(tc_times.begin(), tc_times.end());
        float tc_median_ms = 0.5f * (tc_times[TC_ITERS / 2 - 1] + tc_times[TC_ITERS / 2]);
        double tc_gflops = (2.0 * (double)values.size() * (double)K) / (tc_median_ms * 1e6);
        printf("VCSR-TC:     median = %.3f ms, %.1f GFLOP/s%s\n", tc_median_ms, tc_gflops, invalid_tag(tc_ok));
        printf("VCSR-TC speedup vs cuSPARSE: %.2fx\n", cusp_ms / tc_median_ms);

        CUDA_CHECK(cudaEventDestroy(tc_start));
        CUDA_CHECK(cudaEventDestroy(tc_stop));

        // --- VCSR-TC (FP16 16x16x16 WMMA) ---
        std::vector<__half> tc_val_fp16 = build_tc_tiles_fp16(seg);
        std::vector<__half> B_fp16(B.size());
        for (size_t j = 0; j < B.size(); j++) {
                B_fp16[j] = __float2half(B[j]);
        }

        __half* d_tc_val_fp16 = to_device(tc_val_fp16);
        __half* d_B_fp16      = to_device(B_fp16);

        // Correctness run
        CUDA_CHECK(cudaMemset(d_C, 0, C_tc_elems * sizeof(float)));
        spmm_vcsr_tc_fp16<BUNDLE_SIZE, S, T_K><<<grid, block_tc>>>(
                num_rows, num_cols, K,
                d_order, d_bseg_ptr, d_seg_ids, d_tc_val_fp16,
                d_B_fp16, d_C);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(C_tc.data(), d_C, C_tc_elems * sizeof(float), cudaMemcpyDeviceToHost));
        bool fp16_ok = check_rows_diag("VCSR-TC-FP16", C_tc, rows, ref_fp16, K, TOL_REDUCED);
        all_ok &= fp16_ok;

        // Warmup + 10 timed runs
        for (int w = 0; w < 3; w++) {
                spmm_vcsr_tc_fp16<BUNDLE_SIZE, S, T_K><<<grid, block_tc>>>(
                        num_rows, num_cols, K,
                        d_order, d_bseg_ptr, d_seg_ids, d_tc_val_fp16,
                        d_B_fp16, d_C);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t fp16_start, fp16_stop;
        CUDA_CHECK(cudaEventCreate(&fp16_start));
        CUDA_CHECK(cudaEventCreate(&fp16_stop));

        constexpr int FP16_ITERS = 10;
        std::vector<float> fp16_times(FP16_ITERS);
        for (int it = 0; it < FP16_ITERS; it++) {
                CUDA_CHECK(cudaEventRecord(fp16_start));
                spmm_vcsr_tc_fp16<BUNDLE_SIZE, S, T_K><<<grid, block_tc>>>(
                        num_rows, num_cols, K,
                        d_order, d_bseg_ptr, d_seg_ids, d_tc_val_fp16,
                        d_B_fp16, d_C);
                CUDA_CHECK(cudaEventRecord(fp16_stop));
                CUDA_CHECK(cudaEventSynchronize(fp16_stop));
                CUDA_CHECK(cudaEventElapsedTime(&fp16_times[it], fp16_start, fp16_stop));
        }

        std::sort(fp16_times.begin(), fp16_times.end());
        float fp16_median_ms = 0.5f * (fp16_times[FP16_ITERS / 2 - 1] + fp16_times[FP16_ITERS / 2]);
        double fp16_gflops = (2.0 * (double)values.size() * (double)K) / (fp16_median_ms * 1e6);
        printf("VCSR-TC-FP16: median = %.3f ms, %.1f GFLOP/s%s\n", fp16_median_ms, fp16_gflops, invalid_tag(fp16_ok));
        printf("VCSR-TC-FP16 speedup vs cuSPARSE: %.2fx\n", cusp_ms / fp16_median_ms);

        CUDA_CHECK(cudaEventDestroy(fp16_start));
        CUDA_CHECK(cudaEventDestroy(fp16_stop));

        // --- VCSR-TC (FP16 + Hopper TMA) ---
        // Needs an sm_90+ GPU and a binary whose TMA kernel was compiled for sm_90+
        // (an sm_80 build JIT-compiled on Hopper gets the empty stub).
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        cudaFuncAttributes tma_attr;
        CUDA_CHECK(cudaFuncGetAttributes(&tma_attr, spmm_vcsr_tc_fp16_tma<BUNDLE_SIZE, S, T_K>));
        bool run_tma = prop.major >= 9 && tma_attr.ptxVersion >= 90;

        if (!run_tma) {
                printf("VCSR-TC-TMA: skipped (GPU sm_%d%d, kernel built for compute_%d; needs sm_90+)\n",
                       prop.major, prop.minor, tma_attr.ptxVersion);
        } else {
                CUtensorMap tensor_map_B = create_b_tensor_map_fp16(d_B_fp16, num_cols, K, S, T_K);

                CUDA_CHECK(cudaMemset(d_C, 0, C_tc_elems * sizeof(float)));
                spmm_vcsr_tc_fp16_tma<BUNDLE_SIZE, S, T_K><<<grid, block_tc>>>(
                        num_rows, K, d_order, d_bseg_ptr, d_seg_ids, d_tc_val_fp16,
                        tensor_map_B, d_C);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());

                CUDA_CHECK(cudaMemcpy(C_tc.data(), d_C, C_tc_elems * sizeof(float), cudaMemcpyDeviceToHost));
                bool tma_ok = check_rows_diag("VCSR-TC-TMA", C_tc, rows, ref_fp16, K, TOL_REDUCED);
                all_ok &= tma_ok;

                for (int w = 0; w < 3; w++) {
                        spmm_vcsr_tc_fp16_tma<BUNDLE_SIZE, S, T_K><<<grid, block_tc>>>(
                                num_rows, K, d_order, d_bseg_ptr, d_seg_ids, d_tc_val_fp16,
                                tensor_map_B, d_C);
                }
                CUDA_CHECK(cudaDeviceSynchronize());

                cudaEvent_t tma_start, tma_stop;
                CUDA_CHECK(cudaEventCreate(&tma_start));
                CUDA_CHECK(cudaEventCreate(&tma_stop));

                constexpr int TMA_ITERS = 10;
                std::vector<float> tma_times(TMA_ITERS);
                for (int it = 0; it < TMA_ITERS; it++) {
                        CUDA_CHECK(cudaEventRecord(tma_start));
                        spmm_vcsr_tc_fp16_tma<BUNDLE_SIZE, S, T_K><<<grid, block_tc>>>(
                                num_rows, K, d_order, d_bseg_ptr, d_seg_ids, d_tc_val_fp16,
                                tensor_map_B, d_C);
                        CUDA_CHECK(cudaEventRecord(tma_stop));
                        CUDA_CHECK(cudaEventSynchronize(tma_stop));
                        CUDA_CHECK(cudaEventElapsedTime(&tma_times[it], tma_start, tma_stop));
                }

                std::sort(tma_times.begin(), tma_times.end());
                float tma_median_ms = 0.5f * (tma_times[TMA_ITERS / 2 - 1] + tma_times[TMA_ITERS / 2]);
                double tma_gflops = (2.0 * (double)values.size() * (double)K) / (tma_median_ms * 1e6);
                printf("VCSR-TC-TMA:  median = %.3f ms, %.1f GFLOP/s%s\n", tma_median_ms, tma_gflops, invalid_tag(tma_ok));
                printf("VCSR-TC-TMA speedup vs cuSPARSE: %.2fx\n", cusp_ms / tma_median_ms);

                CUDA_CHECK(cudaEventDestroy(tma_start));
                CUDA_CHECK(cudaEventDestroy(tma_stop));
        }
        CUDA_CHECK(cudaFree(d_tc_val_fp16));
        CUDA_CHECK(cudaFree(d_B_fp16));
        all_ok &= bench_seg_vcsr_tuned<BUNDLE_SIZE, 128, 128>(
                num_rows, num_cols, K, window_bundles,
                row_ptr, col_idx, values, d_B, d_C, rows, ref_fp32, cusp_ms);
        all_ok &= bench_seg_vcsr_tuned<BUNDLE_SIZE, 256, 64>(
                num_rows, num_cols, K, window_bundles,
                row_ptr, col_idx, values, d_B, d_C, rows, ref_fp32, cusp_ms);
        printf("Speedup vs cuSPARSE: %.2fx\n", cusp_ms / median_ms);
        // Cleanup
        CUDA_CHECK(cudaEventDestroy(ev_start));
        CUDA_CHECK(cudaEventDestroy(ev_stop));
        CUDA_CHECK(cudaFree(d_order));
        CUDA_CHECK(cudaFree(d_bseg_ptr));
        CUDA_CHECK(cudaFree(d_seg_ids));
        CUDA_CHECK(cudaFree(d_blk_ptr));
        CUDA_CHECK(cudaFree(d_row_depth));
        CUDA_CHECK(cudaFree(d_tc_val));
        CUDA_CHECK(cudaFree(d_delta));
        CUDA_CHECK(cudaFree(d_val));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));

        if (!all_ok) {
                printf("FAILED: at least one kernel did not match the reference; its timings are invalid.\n");
                return 1;
        }
        return 0;
}

