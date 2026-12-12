#include <cstddef>

template<int Terms>
void finish(float* update, const float* previous, const float* second, const float* third,
            const float* fourth, const float* valid, int batch, int rows, int width,
            std::ptrdiff_t mask_batch, std::ptrdiff_t mask_row) {
    for (int b = 0; b < batch; ++b) {
        for (int r = 0; r < rows; ++r) {
            const auto start = (std::ptrdiff_t(b) * rows + r) * width;
            const float mask = valid[b * mask_batch + r * mask_row];
            for (int i = 0; i < width; ++i) {
                const auto k = start + i;
                float sum = update[k] + second[k];
                if constexpr (Terms == 4) {
                    sum = sum + third[k];
                    sum = sum + fourth[k];
                }
                const float activated = sum < 0.0f ? 0.0f : sum;
                update[k] = (previous[k] + activated) * mask;
            }
        }
    }
}

extern "C" void forward_two(float* update, const float* previous, const float* second,
                            const float* valid, int batch, int rows, int width,
                            std::ptrdiff_t mask_batch, std::ptrdiff_t mask_row) {
    finish<2>(update, previous, second, nullptr, nullptr, valid, batch, rows, width, mask_batch, mask_row);
}

extern "C" void forward_four(float* update, const float* previous, const float* second,
                             const float* third, const float* fourth, const float* valid,
                             int batch, int rows, int width, std::ptrdiff_t mask_batch, std::ptrdiff_t mask_row) {
    finish<4>(update, previous, second, third, fourth, valid, batch, rows, width, mask_batch, mask_row);
}
