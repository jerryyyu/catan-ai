#include <cstddef>
#include <cstdint>

extern "C" void aggregate(
    const int32_t* __restrict offsets,
    const int32_t* __restrict indices,
    const float* __restrict weights,
    const float* __restrict input,
    float* __restrict output,
    int batches, int source_nodes, int target_nodes, int width) {
    for (int batch = 0; batch < batches; ++batch) {
        const float* const from = input + std::size_t(batch) * source_nodes * width;
        float* const to = output + std::size_t(batch) * target_nodes * width;
        for (int dst = 0; dst < target_nodes; ++dst) {
            float* const destination = to + std::size_t(dst) * width;
            const int begin = offsets[dst];
            const int end = offsets[dst + 1];
            if (begin == end) {
                for (int f = 0; f < width; ++f) destination[f] = 0.0f;
                continue;
            }
            const float* const first = from + std::size_t(indices[begin]) * width;
            const float first_weight = weights[begin];
            for (int f = 0; f < width; ++f) destination[f] = first_weight * first[f];
            for (int edge = begin + 1; edge < end; ++edge) {
                const float* const source = from + std::size_t(indices[edge]) * width;
                const float weight = weights[edge];
                for (int f = 0; f < width; ++f) {
                    destination[f] += weight * source[f];
                }
            }
        }
    }
}
