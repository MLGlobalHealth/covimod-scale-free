#include <iostream>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math_constants.h>


__device__ double digamma(double x) {
    double result = 0;
    if (x <= -1) {
        x = 1 - x;
        double remainder = x - floor(x);
        if (remainder > 0.5) {
            remainder -= 1;
        }
        if (remainder == 0) {
            return CUDART_NAN;
        }
        result = CUDART_PI / tan(CUDART_PI * remainder);
    }
    if (x == 0) {
        return CUDART_NAN;
    }
    if (x > 10) {
        const double P[8] = {
            0.083333333333333333333333333333333333333333333333333,
            -0.0083333333333333333333333333333333333333333333333333,
            0.003968253968253968253968253968253968253968253968254,
            -0.0041666666666666666666666666666666666666666666666667,
            0.0075757575757575757575757575757575757575757575757576,
            -0.021092796092796092796092796092796092796092796092796,
            0.083333333333333333333333333333333333333333333333333,
            -0.44325980392156862745098039215686274509803921568627
        };
        x -= 1;
        result += log(x);
        result += 1 / (2 * x);
        double z = 1 / (x * x);
        double tmp = P[7];
        for (int i = 6; i >= 0; i--) {
            tmp = tmp * z + P[i];
        }
        result -= z * tmp;
    } else {
        while (x > 2) {
            x -= 1;
            result += 1 / x;
        }
        while (x < 1) {
            result -= 1 / x;
            x += 1;
        }
        const double Y = 0.99558162689208984;

        const double root1 = 1569415565.0 / 1073741824.0;
        const double root2 = 381566830.0 / 1073741824.0 / 1073741824.0;
        const double root3 = 0.9016312093258695918615325266959189453125e-19;

        const double P[6] = {
            0.25479851061131551,
            -0.32555031186804491,
            -0.65031853770896507,
            -0.28919126444774784,
            -0.045251321448739056,
            -0.0020713321167745952
        };
        const double Q[7] = {
            1.0,
            2.0767117023730469,
            1.4606242909763515,
            0.43593529692665969,
            0.054151797245674225,
            0.0021284987017821144,
            -0.55789841321675513e-6
        };
        double g = x - root1 - root2 - root3;
        double tmp = P[5];
        for (int i = 4; i >= 0; i--) {
            tmp = tmp * (x - 1) + P[i];
        }
        double tmp2 = Q[6];
        for (int i = 5; i >= 0; i--) {
            tmp2 = tmp2 * (x - 1) + Q[i];
        }
        double r = tmp / tmp2;
        result += g * Y + g * r;
    }
    return result;
}




__global__ void combined_kernel(const int* y, const double* mu, const double* sigma, const double* gamma, double* logp, double* p1, double* p2, double* p3, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double one = 1.0;
        double yi = static_cast<double>(y[i]);
        double sqrt_sigma_mu = sqrt(sigma[i] / mu[i]);
        double nu = gamma[i] + sqrt_sigma_mu;
        double r = nu * mu[i] / sigma[i];
        double a = one + one / sigma[i];
        double b = one / nu;

        // Cache variables
        double digamma_nrab = digamma(r + a + b + yi);
        double digamma_ab = digamma(a + b);
        double digamma_ra = digamma(r + a);
        double nu_gamma = nu + gamma[i];       // nu + gamma[i]
        double sigma2 = sigma[i] * sigma[i];   // sigma[i]^2
        double nu2 = nu * nu;                  // nu^2

        logp[i] = lgamma(r + yi) + lgamma(b + yi) + lgamma(r + a) + lgamma(b + a)
                    - lgamma(yi + one) - lgamma(r) - lgamma(b) - lgamma(a) - lgamma(r + a + b + yi);

        double y2r = digamma(yi + r) - digamma_nrab - digamma(r) + digamma_ra;
        double y2a = digamma_ab - digamma_nrab - digamma(a) + digamma_ra;
        double y2b = digamma_ab - digamma_nrab + digamma(yi + b) - digamma(b);

        double r2mu = nu_gamma / (2 * sigma[i]);
        double r2sigma = -mu[i] * nu_gamma / (2 * sigma2);
        double r2gamma = mu[i] / sigma[i];
        double a2sigma = -1 / sigma2;
        double b2mu = sqrt_sigma_mu / (2 * mu[i] * nu2);
        double b2sigma = -sqrt_sigma_mu / (2 * sigma[i] * nu2);
        double b2gamma = -1 / nu2;

        p1[i] = y2r * r2mu + y2b * b2mu;
        p2[i] = y2r * r2sigma + y2a * a2sigma + y2b * b2sigma;
        p3[i] = y2r * r2gamma + y2b * b2gamma;
    }
}




static int* d_n = nullptr;
static double* d_mu = nullptr;
static double* d_sigma = nullptr;
static double* d_gamma = nullptr;
static double* d_logp = nullptr;
static double* d_p1 = nullptr;
static double* d_p2 = nullptr;
static double* d_p3 = nullptr;

extern "C" void calculateLpmf(const int* n_data, const double* mu_data, const double* sigma_data, const double* gamma_data, double* logp, double* p1, double* p2, double* p3, const int vec_size) {
    static int call_count = 0;
    
    size_t size_int = vec_size * sizeof(int);
    size_t size_dbl = vec_size * sizeof(double);

    if (call_count == 0) {
        cudaMalloc((void**)&d_n, size_int);
        cudaMalloc((void**)&d_mu, size_dbl);
        cudaMalloc((void**)&d_sigma, size_dbl);
        cudaMalloc((void**)&d_gamma, size_dbl);
        cudaMalloc((void**)&d_logp, size_dbl);
        cudaMalloc((void**)&d_p1, size_dbl);
        cudaMalloc((void**)&d_p2, size_dbl);
        cudaMalloc((void**)&d_p3, size_dbl);
    }

    cudaMemcpy(d_n, n_data, size_int, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mu, mu_data, size_dbl, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sigma, sigma_data, size_dbl, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gamma, gamma_data, size_dbl, cudaMemcpyHostToDevice);

    int threadsPerBlock = 512;
    int blocksPerGrid = (vec_size + threadsPerBlock - 1) / threadsPerBlock;
    // lpmf_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_n, d_mu, d_sigma, d_gamma, d_logp, vec_size);
    // deriv_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_n, d_mu, d_sigma, d_gamma, d_p1, d_p2, d_p3, vec_size);
    combined_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_n, d_mu, d_sigma, d_gamma, d_logp, d_p1, d_p2, d_p3, vec_size);

    cudaDeviceSynchronize();

    cudaMemcpy(logp, d_logp, size_dbl, cudaMemcpyDeviceToHost);
    cudaMemcpy(p1, d_p1, size_dbl, cudaMemcpyDeviceToHost);
    cudaMemcpy(p2, d_p2, size_dbl, cudaMemcpyDeviceToHost);
    cudaMemcpy(p3, d_p3, size_dbl, cudaMemcpyDeviceToHost);

    call_count++;
}

