#include <math.h>
#include <omp.h>
#include <stddef.h>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

EXPORT int signal_cpu_max_threads(void) {
    return omp_get_max_threads();
}

/* Each output sums independent sine waves at one sample position. */
EXPORT void signal_cpu(const float *input, float *output, size_t count, int terms) {
    int i;
    #pragma omp parallel for
    for (i = 0; i < (int)count; ++i) {
        float sum = 0.0f;
        for (int k = 0; k < terms; ++k)
            sum += sinf(input[i] + (float)k * 0.013f);
        output[i] = sum;
    }
}
