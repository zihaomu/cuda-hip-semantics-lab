// Include the platform's device runtime header first. Assumes IEEE binary32.
#pragma once
__device__ inline float fast_divide_large_y(float x, float y) {
    const unsigned y_abs = __float_as_uint(y) & 0x7fffffffu;
    if (y_abs > 0x7e800000u && y_abs < 0x7f800000u) {  // 2^126 < |y| < infinity
        const unsigned x_bits = __float_as_uint(x);
        if ((x_bits & 0x7fffffffu) >= 0x7f800000u)
            return __uint_as_float(0x7fc00000u);  // NaN class, payload unspecified here
        return __uint_as_float((x_bits ^ __float_as_uint(y)) & 0x80000000u);
    }
    return __fdividef(x, y);
}
