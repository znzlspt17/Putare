// Group-64 ternary codes stay packed in global memory.  Each 64-thread block
// computes one output row for eight token positions with FP32 accumulation.
extern "C" __global__ void ternary_group64_fp32(
    const float* __restrict__ input,
    const unsigned char* __restrict__ packed,
    const float* __restrict__ scale,
    float* __restrict__ output,
    int tokens, int rows, int width, int group_size)
{
    const int row = blockIdx.x;
    const int first_token = blockIdx.y * 8;
    const int lane = threadIdx.x;
    const int groups = width / group_size;
    float sums[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int group = 0; group < width / 64; ++group) {
        const unsigned long long code_offset = (unsigned long long)row * (width / 4)
            + group * 16 + lane / 4;
        const unsigned int code = (packed[code_offset] >> (2 * (lane % 4))) & 3u;
        const float sign = code == 1u ? 1.f : (code == 2u ? -1.f : 0.f);
        const float weight = sign * scale[(unsigned long long)row * groups + group * 64 / group_size];
        const int column = group * 64 + lane;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (first_token + t < tokens) {
                sums[t] += input[(unsigned long long)(first_token + t) * width + column] * weight;
            }
        }
    }
    __shared__ float partial[8][64];
    #pragma unroll
    for (int t = 0; t < 8; ++t) partial[t][lane] = sums[t];
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (lane < stride) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) partial[t][lane] += partial[t][lane + stride];
        }
        __syncthreads();
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (first_token + t < tokens) {
                output[(unsigned long long)(first_token + t) * rows + row] = partial[t][0];
            }
        }
    }
}

typedef short ternary_short8 __attribute__((ext_vector_type(8)));
typedef float ternary_float8 __attribute__((ext_vector_type(8)));

// The ternary values are exactly representable in BF16.  For each 64-column
// group, accumulate four WMMA fragments then apply that row's original FP32
// scale.  Only activations are rounded to BF16 for this explicit mode.
extern "C" __global__ void ternary_group64_wmma_bf16(
    const unsigned short* __restrict__ input,
    const unsigned short* __restrict__ residual,
    const unsigned char* __restrict__ packed,
    const float* __restrict__ scale,
    float* __restrict__ output,
    int tokens, int rows, int width, int group_size)
{
    const int lane = threadIdx.x;
    const int column = lane & 15;
    const int half = lane >> 4;
    const int input_token = blockIdx.y * 16 + column;
    const int row = blockIdx.x * 16 + column;
    ternary_float8 accum = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int start = 0; start < width; start += 64) {
        ternary_float8 subgroup = {0, 0, 0, 0, 0, 0, 0, 0};
        ternary_float8 subgroup_residual = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int base = start; base < start + 64; base += 16) {
            ternary_short8 a, b, low;
            for (int e = 0; e < 8; ++e) {
                const int k = base + (e / 4) * 8 + half * 4 + (e % 4);
                a[e] = input_token < tokens ? (short)input[(unsigned long long)input_token * width + k] : 0;
                if (residual) low[e] = input_token < tokens ? (short)residual[(unsigned long long)input_token * width + k] : 0;
                unsigned int code = 0;
                if (row < rows) {
                    const unsigned long long index = (unsigned long long)row * (width / 4) + k / 4;
                    code = (packed[index] >> (2 * (k % 4))) & 3u;
                }
                b[e] = code == 1u ? (short)0x3f80 : (code == 2u ? (short)0xbf80 : 0);
            }
            subgroup = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, subgroup);
            if (residual) subgroup_residual = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(low, b, subgroup_residual);
        }
        const float group_scale = row < rows ? scale[(unsigned long long)row * (width / group_size) + start / group_size] : 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) accum[i] += (subgroup[i] + subgroup_residual[i]) * group_scale;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int token = blockIdx.y * 16 + half * 8 + i;
        if (token < tokens && row < rows) output[(unsigned long long)token * rows + row] = accum[i];
    }
}
