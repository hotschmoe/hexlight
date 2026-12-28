#ifndef HEXLIGHT_HTP_MATH_PURE_H
#define HEXLIGHT_HTP_MATH_PURE_H

/* Freestanding FP32/FP16 math kernels (zero libm; bit-identical on Host and Hexagon v81). */

#include <stdint.h>
#if !defined(HTP_FREESTANDING_ABI)
#include <string.h>
#endif

static inline uint32_t htp_f32_to_bits(float v) {
    uint32_t b = 0u;
    memcpy(&b, &v, sizeof(b));
    return b;
}

static inline float htp_f32_from_bits(uint32_t b) {
    float v = 0.0f;
    memcpy(&v, &b, sizeof(v));
    return v;
}

static inline float htp_fabsf_pure(float x) {
    return htp_f32_from_bits(htp_f32_to_bits(x) & 0x7FFFFFFFu);
}

static inline float htp_rsqrtf_pure(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    const float half = 0.5f * x;
    uint32_t i = htp_f32_to_bits(x);
    i = 0x5F3759DFu - (i >> 1u);
    float y = htp_f32_from_bits(i);
    y = y * (1.5f - half * y * y);
    y = y * (1.5f - half * y * y);
    y = y * (1.5f - half * y * y);
    return y;
}

static inline float htp_sqrtf_pure(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    return x * htp_rsqrtf_pure(x);
}

static inline float htp_expf_pure(float x) {
    if (x > 88.0f) {
        x = 88.0f;
    }
    if (x < -87.0f) {
        return 0.0f;
    }
    const float inv_ln2 = 1.4426950408889634f;
    const float scaled = x * inv_ln2;
    const int32_t k = (int32_t) (scaled + (scaled >= 0.0f ? 0.5f : -0.5f));
    const float kf = (float) k;
    float r = x - kf * 0.6931471805599453f;
    r -= kf * 2.1219444005469058e-4f * 0.0f;
    const float c2 = 0.5f;
    const float c3 = 0.16666667f;
    const float c4 = 0.041666668f;
    const float c5 = 0.008333334f;
    const float p = 1.0f + r * (1.0f + r * (c2 + r * (c3 + r * (c4 + r * c5))));
    const int32_t exp_bits = (k + 127) << 23;
    const float pow2k = htp_f32_from_bits((uint32_t) exp_bits);
    return p * pow2k;
}

static inline float htp_logf_pure(float x) {
    if (x <= 0.0f) {
        return -87.0f;
    }
    const uint32_t bits = htp_f32_to_bits(x);
    int32_t e = (int32_t) ((bits >> 23u) & 0xFFu) - 127;
    float m = htp_f32_from_bits((bits & 0x007FFFFFu) | 0x3F800000u);
    if (m > 1.41421356237f) {
        m *= 0.5f;
        e += 1;
    }
    const float u = (m - 1.0f) / (m + 1.0f);
    const float u2 = u * u;
    float p = 0.22222222f;
    p = p * u2 + 0.28571430f;
    p = p * u2 + 0.40000001f;
    p = p * u2 + 0.66666669f;
    p = p * u2 + 2.0f;
    return u * p + (float) e * 0.6931471805599453f;
}

static inline float htp_softplusf_pure(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return htp_expf_pure(x);
    }
    return htp_logf_pure(1.0f + htp_expf_pure(x));
}

static inline float htp_sigmoidf_pure(float x) {
    if (x >= 0.0f) {
        const float z = htp_expf_pure(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = htp_expf_pure(x);
    return z / (1.0f + z);
}

static inline float htp_siluf_pure(float x) {
    return x * htp_sigmoidf_pure(x);
}

static inline void htp_sincosf_pure(float x, float *s_out, float *c_out) {
    const float two_pi = 6.2831853071795865f;
    const float inv_two_pi = 0.15915494309189535f;
    const float q_scale = 0.6366197723675814f;
    const float half_pi = 1.5707963267948966f;
    const int32_t k_wrap = (int32_t) (x * inv_two_pi);
    float xr = x - (float) k_wrap * two_pi;
    if (xr > 3.14159265f) {
        xr -= two_pi;
    } else if (xr < -3.14159265f) {
        xr += two_pi;
    }
    const float qf = xr * q_scale;
    const int32_t quad = (int32_t) (qf + (qf >= 0.0f ? 0.5f : -0.5f));
    const float t = xr - (float) quad * half_pi;
    const float t2 = t * t;
    const float sv = t * (1.0f + t2 * (-0.16666667f +
        t2 * (0.0083333338f - 0.00019841270f * t2)));
    const float cv = 1.0f + t2 * (-0.5f +
        t2 * (0.041666668f - 0.0013888889f * t2));
    const uint32_t qm = ((uint32_t) (quad & 3));
    if (qm == 0u) {
        *s_out = sv;
        *c_out = cv;
    } else if (qm == 1u) {
        *s_out = cv;
        *c_out = -sv;
    } else if (qm == 2u) {
        *s_out = -sv;
        *c_out = -cv;
    } else {
        *s_out = -cv;
        *c_out = sv;
    }
}

static inline float htp_f16_to_f32_pure(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15u) << 31u;
    uint32_t exp = ((uint32_t) h >> 10u) & 0x1Fu;
    uint32_t mant = (uint32_t) h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return htp_f32_from_bits(sign);
        }
        uint32_t fe = 113u;
        for (uint32_t s = 0u; s < 10u && (mant & 0x400u) == 0u; ++s) {
            mant <<= 1u;
            fe -= 1u;
        }
        return htp_f32_from_bits(sign | (fe << 23u) | ((mant & 0x3FFu) << 13u));
    }
    if (exp == 31u) {
        return htp_f32_from_bits(sign | 0x7F800000u | (mant << 13u));
    }
    return htp_f32_from_bits(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

static inline uint16_t htp_f32_to_f16_pure(float v) {
    const uint32_t bits = htp_f32_to_bits(v);
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t eraw = (bits >> 23u) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (eraw == 0xFFu) {
        return (uint16_t) (sign | 0x7C00u | ((mant != 0u) ? 0x0200u : 0u));
    }
    const int32_t e = (int32_t) eraw - 127 + 15;
    if (e <= 0) {
        if (e < -10) {
            return (uint16_t) sign;
        }
        mant = (mant | 0x800000u) >> (uint32_t) (1 - e);
        return (uint16_t) (sign | ((mant + 0x1000u + ((mant >> 13u) & 1u)) >> 13u));
    }
    if (e >= 31) {
        return (uint16_t) (sign | 0x7C00u);
    }
    const uint32_t rb = 0x0FFFu + ((mant >> 13u) & 1u);
    return (uint16_t) (sign | (((uint32_t) e << 10u) + ((mant + rb) >> 13u)));
}

static inline uint64_t htp_xorshift64(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0ULL) {
        x = 0x9E3779B97F4A7C15ULL;
    }
    x ^= x >> 12u;
    x ^= x << 25u;
    x ^= x >> 27u;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

#endif /* HEXLIGHT_HTP_MATH_PURE_H */
