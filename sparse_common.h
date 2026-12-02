#pragma once
#include <vector>
#include <algorithm>
#include <numeric>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <cmath>
#include <chrono>
#include <cuda_runtime.h>
#include <cusparse.h>

// ---------------- Error checks ----------------
#define CUDA_CHECK(call) do {                                             \
        cudaError_t e_ = (call);                                          \
        if (e_ != cudaSuccess) {                                          \
                printf("CUDA error: %s (%s:%d)\n",                        \
                       cudaGetErrorString(e_), __FILE__, __LINE__);       \
                exit(1);                                                  \
        }                                                                 \
} while (0)

#define CUSPARSE_CHECK(call) do {                                         \
        cusparseStatus_t s_ = (call);                                     \
        if (s_ != CUSPARSE_STATUS_SUCCESS) {                              \
                printf("cuSPARSE error: %s (%s:%d)\n",                    \
                       cusparseGetErrorString(s_), __FILE__, __LINE__);   \
                exit(1);                                                  \
        }                                                                 \
} while (0)

// ---------------- Matrix Market -> CSR ----------------
inline bool read_mtx(const char* path,
                     int& num_rows, int& num_cols,
                     std::vector<int>& row_ptr,
                     std::vector<int>& col_idx,
                     std::vector<float>& values)
{
        std::ifstream file(path);
        if (!file) {
                fprintf(stderr, "Cannot open %s\n", path);
                return false;
        }

        std::string line;
        std::getline(file, line);
        std::istringstream header(line);
        std::string banner, object, format, field, symmetry;
        header >> banner >> object >> format >> field >> symmetry;

        if (banner != "%%MatrixMarket" || object != "matrix" || format != "coordinate") {
                fprintf(stderr, "Unsupported file: %s\n", line.c_str());
                return false;
        }
        if (field == "complex" || symmetry == "hermitian") {
                fprintf(stderr, "Complex matrices are not supported\n");
                return false;
        }
        bool pattern   = (field == "pattern");
        bool symmetric = (symmetry == "symmetric");
        bool skew      = (symmetry == "skew-symmetric");

        while (std::getline(file, line)) {
                if (!line.empty() && line[0] != '%') break;
        }
        int nnz_file;
        std::istringstream size_line(line);
        size_line >> num_rows >> num_cols >> nnz_file;

        std::vector<int>   coo_row, coo_col;
        std::vector<float> coo_val;
        int capacity = (symmetric || skew) ? 2 * nnz_file : nnz_file;
        coo_row.reserve(capacity);
        coo_col.reserve(capacity);
        coo_val.reserve(capacity);

        for (int k = 0; k < nnz_file; k++) {
                int i, j;
                double v = 1.0;
                file >> i >> j;
                if (!pattern) file >> v;
                if (!file) {
                        fprintf(stderr, "File ended early at entry %d\n", k);
                        return false;
                }
                i--; j--;

                coo_row.push_back(i);
                coo_col.push_back(j);
                coo_val.push_back((float)v);

                if ((symmetric || skew) && i != j) {
                        coo_row.push_back(j);
                        coo_col.push_back(i);
                        coo_val.push_back(skew ? -(float)v : (float)v);
                }
        }

        int nnz = (int)coo_row.size();
        row_ptr.assign(num_rows + 1, 0);
        for (int k = 0; k < nnz; k++) row_ptr[coo_row[k] + 1]++;
        for (int r = 0; r < num_rows; r++) row_ptr[r + 1] += row_ptr[r];

        col_idx.resize(nnz);
        values.resize(nnz);
        std::vector<int> next(row_ptr.begin(), row_ptr.end() - 1);
        for (int k = 0; k < nnz; k++) {
                int dst = next[coo_row[k]]++;
                col_idx[dst] = coo_col[k];
                values[dst]  = coo_val[k];
        }
        return true;
}

// ---------------- VCSR semi-reordering ----------------
inline void split_by_length(std::vector<int>& order, const std::vector<int>& len,
                            int lo, int mid, int hi) {
        std::nth_element(order.begin() + lo, order.begin() + mid, order.begin() + hi,
                         [&](int a, int b) { return len[a] > len[b]; });
}

inline void semi_reorder(std::vector<int>& order, const std::vector<int>& len,
                         int lo, int hi, int bundle_size) {
        int nb = (hi - lo + bundle_size - 1) / bundle_size;
        if (nb <= 1) return;
        int mid = lo + (nb / 2) * bundle_size;
        split_by_length(order, len, lo, mid, hi);
        semi_reorder(order, len, lo, mid, bundle_size);
        semi_reorder(order, len, mid, hi, bundle_size);
}

// order[r] = original row placed at reordered position r.
// Reordering is limited to windows of window_bundles bundles.
inline std::vector<int> make_order(const int* row_ptr, int num_rows,
                                   int bundle_size, int window_bundles) {
        std::vector<int> len(num_rows);
        for (int r = 0; r < num_rows; r++) len[r] = row_ptr[r + 1] - row_ptr[r];

        std::vector<int> order(num_rows);
        std::iota(order.begin(), order.end(), 0);

        int W = window_bundles * bundle_size;
        for (int w = 0; w < num_rows; w += W) {
                int end = std::min(w + W, num_rows);
                semi_reorder(order, len, w, end, bundle_size);
        }
        return order;
}

// ---------------- Timing and reporting ----------------
// Average time of one kernel launch, in milliseconds.
template <typename Launch>
float time_kernel(Launch launch, int warmup = 5, int iters = 100) {
        for (int i = 0; i < warmup; i++) launch();

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);
        for (int i = 0; i < iters; i++) launch();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return ms / iters;
}

inline void report_flops(const char* name, float ms, double flops, double bytes) {
        printf("%-12s %9.4f ms  %8.2f GFLOP/s  %8.1f GB/s\n",
               name, ms, flops / (ms * 1e6), bytes / (ms * 1e6));
}

// SpMV version: 2 flops per nonzero.
inline void report(const char* name, float ms, size_t nnz, double bytes) {
        report_flops(name, ms, 2.0 * nnz, bytes);
}
