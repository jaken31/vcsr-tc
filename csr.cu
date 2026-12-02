#include <vector>
#include <algorithm>
#include <numeric>
#include <cstdio>
#include <fstream>
#include <sstream> 
#include <string>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cusparse.h>
#include "sparse_common.h"

__global__ void spmv_csr_scalar(
		int num_rows,
		const int* __restrict__ row_ptr,
		const int* __restrict__ col_idx,
		const float* __restrict__ values,
		const float* __restrict__ x,
		float* __restrict__ y)
{
	int row = blockIdx.x * blockDim.x + threadIdx.x;
	if (row >= num_rows) return;

	int start = row_ptr[row];
	int end = row_ptr[row + 1];
	float sum = 0.0f;
	
	for (int k = start; k < end; k++) {
		sum += values[k] * x[col_idx[k]];
	}
	y[row] = sum;
}

template <int THREADS_PER_ROW = 32> 
__global__ void spmv_csr_vector_basic(
		int num_rows,
		const int* __restrict__ row_ptr,
		const int* __restrict__ col_idx,
		const float* __restrict__ values,
		const float* __restrict__ x,
		float* __restrict__ y)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int row = tid / THREADS_PER_ROW;
	int lane = tid & (THREADS_PER_ROW - 1);

	if (row >= num_rows) return;

	int start = row_ptr[row];
	int end = row_ptr[row + 1];
	float sum = 0.0f;

	for (int k = start + lane; k < end; k += THREADS_PER_ROW) {
		sum += values[k] * x[col_idx[k]];
	}
	
	unsigned mask = 0xffffffff;
	#pragma unroll
	for (int offset = THREADS_PER_ROW / 2; offset > 0; offset >>= 1) {
		sum += __shfl_down_sync(mask, sum, offset, THREADS_PER_ROW);
	}

	if (lane == 0) {
		y[row] = sum;
	}
}

struct VCSR {
	std::vector<float> val;
	std::vector<int> col;
	std::vector<int> order;
	std::vector<int> bd_ptr;
	int num_rows;
	int num_bundles;
	int bundle_size;
};

struct VCSR_INTRLV {
	std::vector<float> val;
	std::vector<int> col;
	std::vector<int> order;
	std::vector<int> bd_ptr;
	std::vector<int> grp_ptr;
	int G;
	int num_rows;
	int num_bundles;
	int bundle_size;
};


VCSR csr_to_vcsr(
	const int* __restrict__ row_ptr,
	const int* __restrict__ col_idx,
	const float* __restrict__ values,
	int num_rows,
	int bundle_size,
	int window_bundles)
{
	VCSR out;
	int num_bundles = (num_rows + bundle_size - 1) / bundle_size;

	out.order = make_order(row_ptr, num_rows, bundle_size, window_bundles);	
	const std::vector<int>& order = out.order;

	std::vector<int> bundle_ptr(num_bundles + 1, 0);

	for (int g = 0; g < num_bundles; g++) {
		int first = g * bundle_size; 
		int last = std::min(first + bundle_size, num_rows);

		int depth = 0;
		for (int r = first; r < last; r++) {
			int q = order[r];
			depth = std::max(depth, row_ptr[q + 1] - row_ptr[q]);
		}

		bundle_ptr[g + 1] = bundle_ptr[g] + depth;
	}
	
	out.bd_ptr = bundle_ptr;
	out.val.assign(bundle_ptr[num_bundles] * bundle_size, 0.0f);
	out.col.assign(bundle_ptr[num_bundles] * bundle_size, 0);
	for (int g = 0; g < num_bundles; g++) {
		int base = bundle_ptr[g] * bundle_size;
		
		int first = g * bundle_size; 
		int last = std::min(first + bundle_size, num_rows);

		for (int r = first; r < last; r++) {
			int q = order[r];
			int offset = r - first;
			int len = row_ptr[q + 1] - row_ptr[q];
			for (int n = 0; n < len; n++) {
				int src = row_ptr[q] + n; 
				int dst = base + n * bundle_size + offset;
				out.val[dst] = values[src];
				out.col[dst] = col_idx[src];
			} 
		}
	}

	out.num_rows = num_rows;
	out.num_bundles = num_bundles;
	out.bundle_size = bundle_size;
	return out;
}


VCSR_INTRLV csr_to_vcsr_intrlv(
	const int* __restrict__ row_ptr,
	const int* __restrict__ col_idx,
	const float* __restrict__ values,
	int num_rows,
	int bundle_size,
	int window_bundles, int G)
{
	VCSR_INTRLV out;
	int num_bundles = (num_rows + bundle_size - 1) / bundle_size;
	
	out.order = make_order(row_ptr, num_rows, bundle_size, window_bundles);
        const std::vector<int>& order = out.order;

        std::vector<int> len(num_rows);
        for (int r = 0; r < num_rows; r++) len[r] = row_ptr[r + 1] - row_ptr[r];

	std::vector<int> bundle_ptr(num_bundles + 1, 0);
	
	int rows_per_group = G * bundle_size;
	int num_groups = (num_bundles + G - 1) / G;
	std::vector<int> group_ptr(num_groups + 1, 0);
	for (int k = 0; k < num_groups; k++) {
		int first = k * rows_per_group; 
		int last = std::min(first + rows_per_group, num_rows);

		int depth = 0;
		for (int r = first; r < last; r++) {
			depth = std::max(depth, len[order[r]]);
		}

		group_ptr[k + 1] = group_ptr[k] + depth;
	}
	
	out.grp_ptr = group_ptr;
	out.val.assign(group_ptr[num_groups] * rows_per_group, 0.0f);
	out.col.assign(group_ptr[num_groups] * rows_per_group, 0);

	for (int k = 0; k < num_groups; k++) {
		int base = group_ptr[k] * rows_per_group;
		
		int first = k * rows_per_group; 
		int last = std::min(first + rows_per_group, num_rows);

		for (int r = first; r < last; r++) {
			int q = order[r];
			int local = r - first;
			int gi = local / bundle_size;
			int o = local % bundle_size;
			for (int n = 0; n < len[q]; n++) {
				int src = row_ptr[q] + n; 
				int dst = base + (n * G + gi) * bundle_size + o;

				out.val[dst] = values[src];
				out.col[dst] = col_idx[src];
			} 
		}
	}

	out.num_rows = num_rows;
	out.num_bundles = num_bundles;
	out.bundle_size = bundle_size;
	out.G = G;
	return out;
}
__global__ void spmv_vcsr(
	int num_rows,
	int bundle_size,
	const int* 	__restrict__ b_ptr,
	const int* 	__restrict__ col,
	const float* 	__restrict__ val,
	const int* 	__restrict__ order,
	const float* 	__restrict__ x,
	float* 		__restrict__ y)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	if (tid >= num_rows) return;
	
	int g 		= tid / bundle_size;
	int offset 	= tid - g * bundle_size;
	int base 	= b_ptr[g] * bundle_size;
	int depth	= b_ptr[g + 1] - b_ptr[g];

	float sum = 0.0f;
	for (int n = 0; n < depth; n++) {
		int j = base + n * bundle_size + offset;
		sum += val[j] * x[col[j]];
	}
	y[order[tid]] = sum; 
}

__global__ void spmv_vcsr_intrlv(
	int num_rows,
	int bundle_size,
	int G,
	const int* 	__restrict__ g_ptr,
	const int* 	__restrict__ col,
	const float* 	__restrict__ val,
	const int* 	__restrict__ order,
	const float* 	__restrict__ x,
	float* 		__restrict__ y)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	if (tid >= num_rows) return;
	
	int rows_per_group 	= G * bundle_size;
	int k 			= tid / rows_per_group;
	int local 		= tid - k * rows_per_group;
	int gi 			= local / bundle_size;
	int o 			= local % bundle_size;
	int base 		= g_ptr[k] * rows_per_group;
	int depth 		= g_ptr[k + 1] - g_ptr[k];
	float sum = 0.0f;
	for (int n = 0; n < depth; n++) {
		int j = base + (n * G + gi) * bundle_size + o;
		sum += val[j] * x[col[j]];
	}
	y[order[tid]] = sum; 
}


// Average time of one kernel launch, in milliseconds.

int main(int argc, char** argv) {

        if (argc < 2) {
                printf("Usage: %s matrix.mtx [window_bundles] [G]\n", argv[0]);
                return 1;
        }
        int bundle_size    = 32;
        int window_bundles = (argc > 2) ? atoi(argv[2]) : 2048;
        int G              = (argc > 3) ? atoi(argv[3]) : 4;   // 4 = 128 threads / 32

        // ---------------- Load matrix ----------------
        int num_rows, num_cols;
        std::vector<int>   row_ptr, col_idx;
        std::vector<float> values;
        if (!read_mtx(argv[1], num_rows, num_cols, row_ptr, col_idx, values)) return 1;
        size_t nnz = values.size();
        printf("Loaded %d x %d, nnz = %zu, window = %d bundles, G = %d\n",
               num_rows, num_cols, nnz, window_bundles, G);

        // ---------------- Convert (timed on CPU) ----------------
        auto t0 = std::chrono::high_resolution_clock::now();
        VCSR out = csr_to_vcsr(row_ptr.data(), col_idx.data(), values.data(),
                               num_rows, bundle_size, window_bundles);
        auto t1 = std::chrono::high_resolution_clock::now();
        VCSR_INTRLV iv = csr_to_vcsr_intrlv(row_ptr.data(), col_idx.data(), values.data(),
                                            num_rows, bundle_size, window_bundles, G);
        auto t2 = std::chrono::high_resolution_clock::now();
        double convert_ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double convert_i_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

        // ---------------- Layout check: G = 1 must equal baseline ----------------
        {
                VCSR_INTRLV iv1 = csr_to_vcsr_intrlv(row_ptr.data(), col_idx.data(), values.data(),
                                                     num_rows, bundle_size, window_bundles, 1);
                bool same = iv1.val == out.val && iv1.col == out.col && iv1.grp_ptr == out.bd_ptr;
                printf("INTRLV G=1 layout matches baseline: %s\n", same ? "yes" : "NO");
        }

        // ---------------- Host vectors ----------------
        std::vector<float> x(num_cols);
        for (int i = 0; i < num_cols; i++) x[i] = (float)(i % 10 + 1);

        std::vector<float> y(num_rows, 0.0f);      // VCSR
        std::vector<float> y_i(num_rows, 0.0f);    // VCSR-INTRLV
        std::vector<float> y_ref(num_rows, 0.0f);  // CSR scalar (reference)
        std::vector<float> y_vec(num_rows, 0.0f);  // CSR vector

        // ---------------- GPU: VCSR arrays ----------------
        int   *d_bptr, *d_col, *d_order;
        float *d_val;
        cudaMalloc(&d_bptr,  out.bd_ptr.size() * sizeof(int));
        cudaMalloc(&d_col,   out.col.size()    * sizeof(int));
        cudaMalloc(&d_order, out.order.size()  * sizeof(int));
        cudaMalloc(&d_val,   out.val.size()    * sizeof(float));
        cudaMemcpy(d_bptr,  out.bd_ptr.data(), out.bd_ptr.size() * sizeof(int),   cudaMemcpyHostToDevice);
        cudaMemcpy(d_col,   out.col.data(),    out.col.size()    * sizeof(int),   cudaMemcpyHostToDevice);
        cudaMemcpy(d_order, out.order.data(),  out.order.size()  * sizeof(int),   cudaMemcpyHostToDevice);
        cudaMemcpy(d_val,   out.val.data(),    out.val.size()    * sizeof(float), cudaMemcpyHostToDevice);

        // ---------------- GPU: VCSR-INTRLV arrays ----------------
        int   *d_gptr, *d_icol, *d_iorder;
        float *d_ival;
        cudaMalloc(&d_gptr,   iv.grp_ptr.size() * sizeof(int));
        cudaMalloc(&d_icol,   iv.col.size()     * sizeof(int));
        cudaMalloc(&d_iorder, iv.order.size()   * sizeof(int));
        cudaMalloc(&d_ival,   iv.val.size()     * sizeof(float));
        cudaMemcpy(d_gptr,   iv.grp_ptr.data(), iv.grp_ptr.size() * sizeof(int),   cudaMemcpyHostToDevice);
        cudaMemcpy(d_icol,   iv.col.data(),     iv.col.size()     * sizeof(int),   cudaMemcpyHostToDevice);
        cudaMemcpy(d_iorder, iv.order.data(),   iv.order.size()   * sizeof(int),   cudaMemcpyHostToDevice);
        cudaMemcpy(d_ival,   iv.val.data(),     iv.val.size()     * sizeof(float), cudaMemcpyHostToDevice);

        // ---------------- GPU: CSR arrays ----------------
        int   *d_rowptr, *d_colidx;
        float *d_values;
        cudaMalloc(&d_rowptr, row_ptr.size() * sizeof(int));
        cudaMalloc(&d_colidx, col_idx.size() * sizeof(int));
        cudaMalloc(&d_values, values.size()  * sizeof(float));
        cudaMemcpy(d_rowptr, row_ptr.data(), row_ptr.size() * sizeof(int),   cudaMemcpyHostToDevice);
        cudaMemcpy(d_colidx, col_idx.data(), col_idx.size() * sizeof(int),   cudaMemcpyHostToDevice);
        cudaMemcpy(d_values, values.data(),  values.size()  * sizeof(float), cudaMemcpyHostToDevice);

        // ---------------- GPU: x and outputs ----------------
        float *d_x, *d_y, *d_yi, *d_yref, *d_yvec;
        cudaMalloc(&d_x,    x.size() * sizeof(float));
        cudaMalloc(&d_y,    num_rows * sizeof(float));
        cudaMalloc(&d_yi,   num_rows * sizeof(float));
        cudaMalloc(&d_yref, num_rows * sizeof(float));
        cudaMalloc(&d_yvec, num_rows * sizeof(float));
        cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);

	// ---------------- cuSPARSE setup ----------------
        std::vector<float> y_cs(num_rows, 0.0f);
        float* d_ycs;
        cudaMalloc(&d_ycs, num_rows * sizeof(float));

        cusparseHandle_t     handle;
        cusparseSpMatDescr_t matA;
        cusparseDnVecDescr_t vecX, vecY;
        CUSPARSE_CHECK(cusparseCreate(&handle));
        CUSPARSE_CHECK(cusparseCreateCsr(&matA, num_rows, num_cols, (int64_t)nnz,
                d_rowptr, d_colidx, d_values,
                CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
        CUSPARSE_CHECK(cusparseCreateDnVec(&vecX, num_cols, d_x,   CUDA_R_32F));
        CUSPARSE_CHECK(cusparseCreateDnVec(&vecY, num_rows, d_ycs, CUDA_R_32F));

        float alpha = 1.0f, beta = 0.0f;     // y = 1*A*x + 0*y
        size_t buf_size = 0;
        CUSPARSE_CHECK(cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matA, vecX, &beta, vecY, CUDA_R_32F,
                CUSPARSE_SPMV_ALG_DEFAULT, &buf_size));
        void* d_buf = nullptr;
        cudaMalloc(&d_buf, buf_size);

        auto run_cusparse = [&] {
                cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha, matA, vecX, &beta, vecY, CUDA_R_32F,
                        CUSPARSE_SPMV_ALG_DEFAULT, d_buf);
        };

        // ---------------- Launch configuration ----------------
        int threads    = 128;
        int blocks     = (num_rows + threads - 1) / threads;
        int blocks_vec = (int)(((long long)num_rows * 32 + threads - 1) / threads);

        // ---------------- Correctness: one launch of each ----------------
        spmv_vcsr<<<blocks, threads>>>(num_rows, bundle_size,
                d_bptr, d_col, d_val, d_order, d_x, d_y);
        spmv_vcsr_intrlv<<<blocks, threads>>>(num_rows, bundle_size, G,
                d_gptr, d_icol, d_ival, d_iorder, d_x, d_yi);
        spmv_csr_scalar<<<blocks, threads>>>(num_rows,
                d_rowptr, d_colidx, d_values, d_x, d_yref);
        spmv_csr_vector_basic<32><<<blocks_vec, threads>>>(num_rows,
                d_rowptr, d_colidx, d_values, d_x, d_yvec);
        run_cusparse();
        cudaError_t err = cudaGetLastError();
        if (err == cudaSuccess) err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
                printf("CUDA error: %s\n", cudaGetErrorString(err));
                return 1;
        }

        cudaMemcpy(y.data(),     d_y,    num_rows * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(y_i.data(),   d_yi,   num_rows * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(y_ref.data(), d_yref, num_rows * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(y_vec.data(), d_yvec, num_rows * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(y_cs.data(), d_ycs, num_rows * sizeof(float), cudaMemcpyDeviceToHost);
        bool match = true;
        for (int i = 0; i < num_rows; i++) {
                float tol = 1e-3f * fmaxf(1.0f, fabsf(y_ref[i]));
                if (fabsf(y[i]     - y_ref[i]) > tol ||
                    fabsf(y_i[i]   - y_ref[i]) > tol ||
                    fabsf(y_vec[i] - y_ref[i]) > tol ||
                    fabsf(y_cs[i]  - y_ref[i]) > tol) {
                        printf("First mismatch at row %d: CSR %g, VCSR %g, INTRLV %g, vector %g, cuSPARSE %g\n",
                               i, y_ref[i], y[i], y_i[i], y_vec[i], y_cs[i]);
                        match = false;
                        break;
                
		}	
	}
        printf("%s\n", match ? "MATCH" : "MISMATCH");

        // ---------------- Benchmark ----------------
        double bytes = nnz * 8.0 + (num_rows + 1) * 4.0 + num_cols * 4.0 + num_rows * 4.0;

        float ms_scalar = time_kernel([&] {
                spmv_csr_scalar<<<blocks, threads>>>(num_rows,
                        d_rowptr, d_colidx, d_values, d_x, d_yref);
        });
        float ms_vector = time_kernel([&] {
                spmv_csr_vector_basic<32><<<blocks_vec, threads>>>(num_rows,
                        d_rowptr, d_colidx, d_values, d_x, d_yvec);
        });
        float ms_vcsr = time_kernel([&] {
                spmv_vcsr<<<blocks, threads>>>(num_rows, bundle_size,
                        d_bptr, d_col, d_val, d_order, d_x, d_y);
        });
        float ms_intrlv = time_kernel([&] {
                spmv_vcsr_intrlv<<<blocks, threads>>>(num_rows, bundle_size, G,
                        d_gptr, d_icol, d_ival, d_iorder, d_x, d_yi);
        });
	float ms_cusparse = time_kernel(run_cusparse);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
                printf("CUDA error during timing: %s\n", cudaGetErrorString(err));
                return 1;
        }

        printf("\nVCSR   padding = %5.1f%%, conversion = %.2f ms\n",
               100.0 * (double)(out.val.size() - nnz) / nnz, convert_ms);
        printf("INTRLV padding = %5.1f%%, conversion = %.2f ms\n",
               100.0 * (double)(iv.val.size() - nnz) / nnz, convert_i_ms);
        report("CSR scalar", ms_scalar, nnz, bytes);
        report("CSR vector", ms_vector, nnz, bytes);
        report("VCSR",       ms_vcsr,   nnz, bytes);
        report("INTRLV",     ms_intrlv, nnz, bytes);
	report("cuSPARSE",   ms_cusparse, nnz, bytes);
        // ---------------- Cleanup ----------------
        cudaFree(d_bptr);   cudaFree(d_col);    cudaFree(d_order);  cudaFree(d_val);
        cudaFree(d_gptr);   cudaFree(d_icol);   cudaFree(d_iorder); cudaFree(d_ival);
        cudaFree(d_rowptr); cudaFree(d_colidx); cudaFree(d_values);
        cudaFree(d_x);      cudaFree(d_y);      cudaFree(d_yi);     cudaFree(d_yref);  cudaFree(d_yvec);
	cusparseDestroySpMat(matA);
        cusparseDestroyDnVec(vecX);
        cusparseDestroyDnVec(vecY);
        cusparseDestroy(handle);
        cudaFree(d_buf);
        cudaFree(d_ycs);
        return 0;
}
