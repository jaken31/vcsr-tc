// compare.cu - runs the published VCSR-TC kernel (PAPER128/candidate.cu from
// github.com/MuuSeoTia/VCSR-SPMM) and the kernels in spmm.cu in one harness:
// same matrix, same B, same tiles, same correctness check, same timing method
// (3 warmups, median of 10).
//
// Each kernel runs on two bundlings so kernel speed and bundling quality can be
// separated:
//   natural - 16 consecutive rows per bundle (window_bundles = 1)
//   greedy  - csr_to_seg_vcsr with the window_bundles you pass
//
// Build: see compare.sh. Usage: ./compare matrix.mtx [K] [window_bundles]

// Reuse everything in spmm.cu (format builders, kernels, references, checks)
#define main spmm_main
#include "spmm.cu"
#undef main

#include "candidate.cu" // PAPER128/candidate.cu: vcsr_paper128::planes_kernel

#include <functional>
#include <string>

// One dense 16 x 32 FP16 plane per active segment, for bundles of rows
// order[16g .. 16g+15]. This is the layout planes_kernel reads.
struct Planes {
        std::vector<int>    starts;
        std::vector<int>    segments;
        std::vector<__half> a;
};

Planes build_planes(const std::vector<int>& row_ptr, const std::vector<int>& col_idx,
                    const std::vector<float>& values, const std::vector<int>& order)
{
        constexpr int R = 16, SK = 32;
        int M  = (int)order.size();
        int nb = (M + R - 1) / R;
        Planes P;
        P.starts.assign(nb + 1, 0);
        std::vector<int> segs;
        for (int g = 0; g < nb; g++) {
                int r_end = std::min(M, (g + 1) * R);
                segs.clear();
                for (int j = g * R; j < r_end; j++) {
                        int row = order[j];
                        for (int p = row_ptr[row]; p < row_ptr[row + 1]; p++) segs.push_back(col_idx[p] / SK);
                }
                std::sort(segs.begin(), segs.end());
                segs.erase(std::unique(segs.begin(), segs.end()), segs.end());

                size_t base = P.a.size();
                P.a.resize(base + segs.size() * R * SK, __float2half(0.0f));
                for (int j = g * R; j < r_end; j++) {
                        int row = order[j], i = j - g * R;
                        for (int p = row_ptr[row]; p < row_ptr[row + 1]; p++) {
                                int c   = col_idx[p];
                                int idx = (int)(std::lower_bound(segs.begin(), segs.end(), c / SK) - segs.begin());
                                P.a[base + (size_t)idx * R * SK + i * SK + c % SK] = __float2half(values[p]);
                        }
                }
                P.segments.insert(P.segments.end(), segs.begin(), segs.end());
                P.starts[g + 1] = (int)P.segments.size();
        }
        return P;
}

// Same method as spmm.cu: 3 warmups, then median of 10 timed launches
float median_ms(const std::function<void()>& launch) {
        for (int w = 0; w < 3; w++) launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaEvent_t st, sp;
        CUDA_CHECK(cudaEventCreate(&st));
        CUDA_CHECK(cudaEventCreate(&sp));
        std::vector<float> t(10);
        for (int it = 0; it < 10; it++) {
                CUDA_CHECK(cudaEventRecord(st));
                launch();
                CUDA_CHECK(cudaEventRecord(sp));
                CUDA_CHECK(cudaEventSynchronize(sp));
                CUDA_CHECK(cudaEventElapsedTime(&t[it], st, sp));
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventDestroy(st));
        CUDA_CHECK(cudaEventDestroy(sp));
        std::sort(t.begin(), t.end());
        return 0.5f * (t[4] + t[5]);
}

// cuSPARSE on the same precision as the VCSR-TC kernels: FP16 A values and FP16
// B, FP32 accumulate, FP32 C, row-major B and C. Mixed-precision CSR SpMM only
// runs on CUSPARSE_SPMM_CSR_ALG3 (cuSPARSE 13.5 docs, cusparseSpMM), which is
// also its deterministic algorithm. cusparseSpMM_preprocess runs once outside
// the timed loop, just as the VCSR-TC format build is reported separately.
// Checked against the same FP16-rounded reference and tolerance as yours-FP16.
float bench_cusparse_fp16(int num_rows, int num_cols, int K,
                          const std::vector<int>& row_ptr,
                          const std::vector<int>& col_idx,
                          const std::vector<float>& values,
                          const __half* d_B, float* d_C,
                          const std::vector<int>& rows,
                          const PrecRef& ref,
                          bool& ok)
{
        std::vector<__half> vals16(values.size());
        for (size_t i = 0; i < values.size(); i++) vals16[i] = __float2half(values[i]);
        int*    d_row_ptr = to_device(row_ptr);
        int*    d_col_idx = to_device(col_idx);
        __half* d_values  = to_device(vals16);

        cusparseHandle_t handle;
        CUSPARSE_CHECK(cusparseCreate(&handle));
        cusparseSpMatDescr_t matA;
        cusparseDnMatDescr_t matB, matC;
        CUSPARSE_CHECK(cusparseCreateCsr(
                &matA, num_rows, num_cols, (int64_t)values.size(),
                d_row_ptr, d_col_idx, d_values,
                CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                CUSPARSE_INDEX_BASE_ZERO, CUDA_R_16F));
        CUSPARSE_CHECK(cusparseCreateDnMat(
                &matB, num_cols, K, K, (void*)d_B, CUDA_R_16F, CUSPARSE_ORDER_ROW));
        CUSPARSE_CHECK(cusparseCreateDnMat(
                &matC, num_rows, K, K, (void*)d_C, CUDA_R_32F, CUSPARSE_ORDER_ROW));

        const auto opN = CUSPARSE_OPERATION_NON_TRANSPOSE;
        const auto alg = CUSPARSE_SPMM_CSR_ALG3;
        float alpha = 1.0f, beta = 0.0f;
        size_t buf_size = 0;
        CUSPARSE_CHECK(cusparseSpMM_bufferSize(handle, opN, opN, &alpha, matA, matB, &beta, matC,
                                               CUDA_R_32F, alg, &buf_size));
        void* d_buf = nullptr;
        if (buf_size > 0) CUDA_CHECK(cudaMalloc(&d_buf, buf_size));
        CUSPARSE_CHECK(cusparseSpMM_preprocess(handle, opN, opN, &alpha, matA, matB, &beta, matC,
                                               CUDA_R_32F, alg, d_buf));
        auto launch = [&] {
                CUSPARSE_CHECK(cusparseSpMM(handle, opN, opN, &alpha, matA, matB, &beta, matC,
                                            CUDA_R_32F, alg, d_buf));
        };

        size_t C_elems = (size_t)num_rows * K;
        CUDA_CHECK(cudaMemset(d_C, 0, C_elems * sizeof(float)));
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> C_host(C_elems);
        CUDA_CHECK(cudaMemcpy(C_host.data(), d_C, C_elems * sizeof(float), cudaMemcpyDeviceToHost));
        ok = check_rows_diag("cuSPARSE-FP16", C_host, rows, ref, K, TOL_REDUCED);

        float ms = median_ms(launch);

        if (d_buf) CUDA_CHECK(cudaFree(d_buf));
        CUSPARSE_CHECK(cusparseDestroySpMat(matA));
        CUSPARSE_CHECK(cusparseDestroyDnMat(matB));
        CUSPARSE_CHECK(cusparseDestroyDnMat(matC));
        CUSPARSE_CHECK(cusparseDestroy(handle));
        CUDA_CHECK(cudaFree(d_row_ptr));
        CUDA_CHECK(cudaFree(d_col_idx));
        CUDA_CHECK(cudaFree(d_values));
        return ms;
}

double ms_since(std::chrono::high_resolution_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
}

struct Result {
        std::string kernel, bundling;
        size_t tiles;
        double build_ms;
        float ms;
        bool ok;
};

int main(int argc, char** argv) {
        if (argc < 2) {
                printf("Usage: %s matrix.mtx [K] [window_bundles]\n", argv[0]);
                return 1;
        }
        int K              = (argc > 2) ? atoi(argv[2]) : 128;
        int window_bundles = (argc > 3) ? atoi(argv[3]) : 8;
        if (K <= 0 || K % 8 != 0) {
                fprintf(stderr, "Error: K must be a positive multiple of 8 (got %d).\n", K);
                return 1;
        }
        constexpr int BUNDLE_SIZE = 16, S = 32, T_K = 128;

        auto t_load = std::chrono::high_resolution_clock::now();
        int num_rows, num_cols;
        std::vector<int> row_ptr, col_idx;
        std::vector<float> values;
        if (!read_mtx(argv[1], num_rows, num_cols, row_ptr, col_idx, values)) return 1;
        normalize_csr(num_rows, row_ptr, col_idx, values);
        size_t nnz = values.size();
        printf("Loaded %d x %d, nnz = %zu, K = %d, window_bundles = %d (%.0f ms)\n",
               num_rows, num_cols, nnz, K, window_bundles, ms_since(t_load));

        std::vector<float> B    = make_B(num_cols, K);
        std::vector<int>   rows = sample_rows(num_rows, 2000);
        PrecRef ref_fp32, ref_fp16;
        ref_fp32.val = spmm_ref_rows_prec(rows, K, row_ptr, col_idx, values, B, RefPrec::FP32, &ref_fp32.abs_sum);
        ref_fp16.val = spmm_ref_rows_prec(rows, K, row_ptr, col_idx, values, B, RefPrec::FP16, &ref_fp16.abs_sum);

        std::vector<__half> B_fp16(B.size());
        for (size_t j = 0; j < B.size(); j++) B_fp16[j] = __float2half(B[j]);

        size_t C_elems = (size_t)num_rows * K;
        float* d_C = nullptr;
        CUDA_CHECK(cudaMalloc(&d_C, C_elems * sizeof(float)));
        std::vector<float> C_host(C_elems);
        double flops = 2.0 * (double)nnz * K;

        // cuSPARSE FP32 baseline (needs FP32 B; freed before the FP16 runs)
        float cusp_ms;
        bool cusp_ok;
        {
                float* d_B = to_device(B);
                cusp_ms = bench_cusparse(num_rows, num_cols, K, row_ptr, col_idx, values,
                                         d_B, d_C, rows, ref_fp32, cusp_ok);
                CUDA_CHECK(cudaFree(d_B));
        }
        std::vector<float>().swap(B);
        __half* d_B_fp16 = to_device(B_fp16);

        // cuSPARSE at the VCSR-TC kernels' precision: the apples-to-apples baseline
        bool cusp16_ok;
        float cusp16_ms = bench_cusparse_fp16(num_rows, num_cols, K, row_ptr, col_idx, values,
                                              d_B_fp16, d_C, rows, ref_fp16, cusp16_ok);

        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        cudaFuncAttributes tma_attr;
        CUDA_CHECK(cudaFuncGetAttributes(&tma_attr, spmm_vcsr_tc_fp16_tma<BUNDLE_SIZE, S, T_K>));
        bool run_tma = prop.major >= 9 && tma_attr.ptxVersion >= 90;
        printf("GPU: %s (sm_%d%d)%s\n", prop.name, prop.major, prop.minor,
               run_tma ? "" : ", TMA kernel skipped");

        std::vector<Result> results;
        dim3 block_tc(32, 8);

        struct Bundling { const char* name; int window; };
        for (Bundling bundling : {Bundling{"natural", 1}, Bundling{"greedy", window_bundles}}) {
                printf("\n--- %s bundling ---\n", bundling.name);
                auto t0 = std::chrono::high_resolution_clock::now();
                SegVCSR seg = csr_to_seg_vcsr(row_ptr.data(), col_idx.data(), values.data(),
                                              num_rows, num_cols, BUNDLE_SIZE, S, bundling.window);
                double seg_ms = ms_since(t0);
                size_t tiles  = seg.seg_ids.size();
                dim3 grid(seg.num_bundles, (K + T_K - 1) / T_K);

                int* d_order    = to_device(seg.order);
                int* d_bseg_ptr = to_device(seg.bseg_ptr);
                int* d_seg_ids  = to_device(seg.seg_ids);

                // ---- Your VCSR-TC-FP16 (cp.async) and TMA kernels ----
                {
                        auto t1 = std::chrono::high_resolution_clock::now();
                        std::vector<__half> tc = build_tc_tiles_fp16(seg);
                        double build_ms = seg_ms + ms_since(t1);
                        __half* d_tc = to_device(tc);
                        std::vector<__half>().swap(tc);

                        auto launch = [&]() {
                                spmm_vcsr_tc_fp16<BUNDLE_SIZE, S, T_K><<<grid, block_tc>>>(
                                        num_rows, num_cols, K, d_order, d_bseg_ptr, d_seg_ids, d_tc, d_B_fp16, d_C);
                        };
                        CUDA_CHECK(cudaMemset(d_C, 0, C_elems * sizeof(float)));
                        launch();
                        CUDA_CHECK(cudaGetLastError());
                        CUDA_CHECK(cudaMemcpy(C_host.data(), d_C, C_elems * sizeof(float), cudaMemcpyDeviceToHost));
                        bool ok = check_rows_diag("yours-FP16", C_host, rows, ref_fp16, K, TOL_REDUCED);
                        results.push_back({"yours VCSR-TC-FP16", bundling.name, tiles, build_ms, median_ms(launch), ok});

                        if (run_tma) {
                                CUtensorMap tmap = create_b_tensor_map_fp16(d_B_fp16, num_cols, K, S, T_K);
                                auto launch_tma = [&]() {
                                        spmm_vcsr_tc_fp16_tma<BUNDLE_SIZE, S, T_K><<<grid, block_tc>>>(
                                                num_rows, K, d_order, d_bseg_ptr, d_seg_ids, d_tc, tmap, d_C);
                                };
                                CUDA_CHECK(cudaMemset(d_C, 0, C_elems * sizeof(float)));
                                launch_tma();
                                CUDA_CHECK(cudaGetLastError());
                                CUDA_CHECK(cudaMemcpy(C_host.data(), d_C, C_elems * sizeof(float), cudaMemcpyDeviceToHost));
                                bool ok_tma = check_rows_diag("yours-TMA", C_host, rows, ref_fp16, K, TOL_REDUCED);
                                results.push_back({"yours VCSR-TC-TMA", bundling.name, tiles, build_ms,
                                                   median_ms(launch_tma), ok_tma});
                        }
                        CUDA_CHECK(cudaFree(d_tc));
                }

                // ---- Published PAPER128 kernel on the same bundles ----
                {
                        auto t1 = std::chrono::high_resolution_clock::now();
                        Planes P = build_planes(row_ptr, col_idx, values, seg.order);
                        double build_ms = seg_ms + ms_since(t1);
                        int*    d_starts = to_device(P.starts);
                        int*    d_segs   = to_device(P.segments);
                        __half* d_a      = to_device(P.a);
                        size_t  p_tiles  = P.segments.size();
                        P = Planes(); // free host copies

                        constexpr int scratch_bytes = 8 * 16 * 16 * sizeof(float);
                        dim3 grid_p((num_rows + 15) / 16, (K + 127) / 128);
                        auto launch = [&]() {
                                vcsr_paper128::planes_kernel<<<grid_p, 256, scratch_bytes>>>(
                                        d_starts, d_segs, d_a, d_B_fp16, num_rows, num_cols, K, K, true, d_C);
                        };
                        CUDA_CHECK(cudaMemset(d_C, 0, C_elems * sizeof(float)));
                        launch();
                        CUDA_CHECK(cudaGetLastError());
                        CUDA_CHECK(cudaMemcpy(C_host.data(), d_C, C_elems * sizeof(float), cudaMemcpyDeviceToHost));

                        // planes_kernel writes bundle row j to C row j, so C is in bundle order;
                        // look sampled row i up at its bundle position inv[i]
                        std::vector<int> inv(num_rows);
                        for (int j = 0; j < num_rows; j++) inv[seg.order[j]] = j;
                        std::vector<int> rows_in_c(rows.size());
                        for (size_t s = 0; s < rows.size(); s++) rows_in_c[s] = inv[rows[s]];
                        bool ok = check_rows_diag("paper128", C_host, rows_in_c, ref_fp16, K, TOL_REDUCED);
                        results.push_back({"repo PAPER128", bundling.name, p_tiles, build_ms, median_ms(launch), ok});

                        CUDA_CHECK(cudaFree(d_starts));
                        CUDA_CHECK(cudaFree(d_segs));
                        CUDA_CHECK(cudaFree(d_a));
                }

                CUDA_CHECK(cudaFree(d_order));
                CUDA_CHECK(cudaFree(d_bseg_ptr));
                CUDA_CHECK(cudaFree(d_seg_ids));
        }

        printf("\n=== Summary: %s, K = %d, median of 10 after 3 warmups ===\n", argv[1], K);
        // "vs FP16" is the apples-to-apples ratio (same input precision as the
        // VCSR-TC kernels); "vs FP32" is kept for continuity with earlier runs.
        printf("%-20s %-8s %12s %12s %10s %10s %8s %8s  %s\n",
               "kernel", "bundling", "tiles", "build_ms", "ms", "GFLOP/s", "vs FP32", "vs FP16", "check");
        printf("%-20s %-8s %12s %12s %10.3f %10.1f %7.2fx %7.2fx  %s\n", "cuSPARSE FP32", "-", "-", "-",
               cusp_ms, flops / (cusp_ms * 1e6), 1.0, cusp16_ms / cusp_ms, cusp_ok ? "ok" : "FAIL");
        printf("%-20s %-8s %12s %12s %10.3f %10.1f %7.2fx %7.2fx  %s\n", "cuSPARSE FP16", "ALG3", "-", "-",
               cusp16_ms, flops / (cusp16_ms * 1e6), cusp_ms / cusp16_ms, 1.0, cusp16_ok ? "ok" : "FAIL");
        bool all_ok = cusp_ok && cusp16_ok;
        for (const Result& r : results) {
                printf("%-20s %-8s %12zu %12.0f %10.3f %10.1f %7.2fx %7.2fx  %s\n",
                       r.kernel.c_str(), r.bundling.c_str(), r.tiles, r.build_ms, r.ms,
                       flops / (r.ms * 1e6), cusp_ms / r.ms, cusp16_ms / r.ms, r.ok ? "ok" : "FAIL");
                all_ok &= r.ok;
        }

        CUDA_CHECK(cudaFree(d_B_fp16));
        CUDA_CHECK(cudaFree(d_C));
        return all_ok ? 0 : 1;
}
