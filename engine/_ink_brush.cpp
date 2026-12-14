#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

namespace {

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

inline float rand01(uint32_t seed) {
    return (hash_u32(seed) & 0x00FFFFFFU) / 16777216.0f;
}

struct BrushProfile {
    int n_bristles;
    float spring_k;       // tip convergence / rebound elasticity
    float splay_gain;     // lateral spread under pressure
    float tilt_gain;      // side-brush elongation from (xt, yt)
    float split_gain;     // tendency to split into dry filaments
    float lag_gain;       // directional bending lag
    float capacity;       // ink/water retention
    float grain_sens;     // sensitivity to paper tooth
};

BrushProfile get_profile(int brush_kind) {
    // 0: langhao, 1: yanghao, 2: jianhao, 3: kubi
    switch (brush_kind) {
        case 0: // langhao (狼毫): elastic, sharp tip convergence, crisp release
            return {72, 0.52f, 0.85f, 0.90f, 0.75f, 0.38f, 0.95f, 0.55f};
        case 1: // yanghao (羊毫): soft, high water capacity, wide splay, gentle transition
            return {96, 0.22f, 1.38f, 1.25f, 0.65f, 0.62f, 1.35f, 0.40f};
        case 2: // jianhao (兼毫): balanced elasticity & capacity
            return {84, 0.36f, 1.10f, 1.05f, 0.85f, 0.48f, 1.10f, 0.50f};
        case 3: // kubi (枯笔): strong filament splitting & paper-tooth friction
            return {88, 0.30f, 1.30f, 1.15f, 1.65f, 0.45f, 0.65f, 1.15f};
        default:
            return {80, 0.36f, 1.10f, 1.05f, 0.85f, 0.48f, 1.05f, 0.55f};
    }
}

struct Bristle {
    float u0, v0;         // normalized rest position in ferrule disk
    float angle;          // polar angle
    float radius;         // radial distance [0, 1]
    float cluster_angle;  // tuft group angle for splitting
    float stiff;          // individual stiffness [0.7, 1.3]
    float ink_cap;        // individual ink retention
    float lag_x, lag_y;   // dynamic bending offset (px)
    float prev_x, prev_y; // previous canvas position
    bool has_prev;
};

inline void deposit_pixel(
    int px, int py, int w, int h,
    float w_cov, float ink_v, float water_v,
    float r, float g, float b,
    const float* grain, float grain_sens,
    float* out_pigment, float* out_water, float* out_rgb
) {
    if (px < 0 || px >= w || py < 0 || py >= h || w_cov <= 1e-4f) return;
    size_t idx = static_cast<size_t>(py) * w + px;

    // Paper tooth modulation: wet strokes fill paper valleys smoothly; dry strokes catch ridges
    float tooth = grain ? grain[idx] : 0.0f; // [-1, 1]
    float wetness = clampf(water_v * 0.7f + ink_v * 0.3f, 0.0f, 1.0f);
    float dry_factor = clampf(1.0f - wetness * 1.55f, 0.0f, 1.0f);
    float ridge_gate = clampf((tooth * 0.5f + 0.65f - dry_factor * 0.65f * grain_sens) * 2.0f, 0.0f, 1.0f);
    float tooth_mod = (1.0f - dry_factor * 0.72f) + (dry_factor * 0.72f) * ridge_gate;
    float eff_ink = clampf(ink_v * w_cov * tooth_mod, 0.0f, 1.0f);
    float eff_wat = clampf(water_v * w_cov * (0.65f + 0.35f * ridge_gate), 0.0f, 1.0f);

    if (eff_ink > out_pigment[idx]) {
        float prev = out_pigment[idx];
        out_pigment[idx] = eff_ink;
        float blend = eff_ink / std::max(1e-5f, eff_ink + prev * 0.35f);
        size_t cidx = idx * 3;
        if (prev <= 1e-5f) {
            out_rgb[cidx + 0] = r;
            out_rgb[cidx + 1] = g;
            out_rgb[cidx + 2] = b;
        } else {
            out_rgb[cidx + 0] = out_rgb[cidx + 0] * (1.0f - blend) + r * blend;
            out_rgb[cidx + 1] = out_rgb[cidx + 1] * (1.0f - blend) + g * blend;
            out_rgb[cidx + 2] = out_rgb[cidx + 2] * (1.0f - blend) + b * blend;
        }
    }
    if (eff_wat > out_water[idx]) {
        out_water[idx] = eff_wat;
    }
}

void draw_aa_segment(
    float x0, float y0, float x1, float y1,
    float radius_px, float ink_v, float water_v,
    float r, float g, float b,
    int w, int h, const float* grain, float grain_sens,
    float* out_pigment, float* out_water, float* out_rgb
) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    float dist = std::hypot(dx, dy);
    float step = std::max(0.5f, radius_px * 0.45f);
    int steps = std::max(1, static_cast<int>(std::ceil(dist / step)));
    int ir = static_cast<int>(std::ceil(radius_px + 1.0f));

    for (int s = 0; s <= steps; ++s) {
        float t = static_cast<float>(s) / static_cast<float>(steps);
        float cx = x0 + dx * t;
        float cy = y0 + dy * t;
        int minx = std::max(0, static_cast<int>(std::floor(cx)) - ir);
        int maxx = std::min(w - 1, static_cast<int>(std::ceil(cx)) + ir);
        int miny = std::max(0, static_cast<int>(std::floor(cy)) - ir);
        int maxy = std::min(h - 1, static_cast<int>(std::ceil(cy)) + ir);
        for (int py = miny; py <= maxy; ++py) {
            for (int px = minx; px <= maxx; ++px) {
                float d = std::hypot(static_cast<float>(px) - cx, static_cast<float>(py) - cy);
                if (d < radius_px + 0.8f) {
                    float cov = clampf((radius_px + 0.8f - d) / std::max(0.8f, radius_px * 0.65f + 0.4f), 0.0f, 1.0f);
                    deposit_pixel(px, py, w, h, cov, ink_v, water_v, r, g, b, grain, grain_sens, out_pigment, out_water, out_rgb);
                }
            }
        }
    }
}

} // namespace

extern "C" {

// Render a rich stroke using multi-bristle physics into (out_pigment, out_water, out_rgb).
// points_data: N * 12 floats:
//   [x_px, y_px, pressure, speed, xt, yt, ink, water, rotation_deg, width_px, r01, g01, b01] -> actually 13 floats!
void ink_render_stroke(
    int width,
    int height,
    int brush_kind,      // 0: langhao, 1: yanghao, 2: jianhao, 3: kubi
    uint32_t seed,
    const float* grain,  // H*W float32 in [-1, 1], or nullptr
    const float* pts13,  // N * 13: x, y, p, speed, xt, yt, ink, water, rot_deg, width_px, r, g, b
    int n_pts,
    float* out_pigment,  // H*W float32
    float* out_water,    // H*W float32
    float* out_rgb       // H*W*3 float32
) {
    if (n_pts <= 0 || !pts13 || !out_pigment || !out_water || !out_rgb) return;
    BrushProfile prof = get_profile(brush_kind);
    int N = prof.n_bristles;
    int n_clusters = (brush_kind == 3) ? 6 : 4;

    std::vector<Bristle> bristles(N);
    for (int i = 0; i < N; ++i) {
        // Golden-angle Vogel spiral for uniform disk distribution
        float frac = (static_cast<float>(i) + 0.5f) / static_cast<float>(N);
        float rad = std::sqrt(frac);
        float ang = static_cast<float>(i) * 2.39996323f + rand01(seed + i * 13U) * 0.25f;
        int cid = i % n_clusters;
        float c_ang = (static_cast<float>(cid) / static_cast<float>(n_clusters)) * 6.2831853f;
        bristles[i] = {
            rad * std::cos(ang),
            rad * std::sin(ang),
            ang,
            rad,
            c_ang,
            0.75f + 0.50f * rand01(seed + i * 29U + 1),
            0.55f + 0.45f * rand01(seed + i * 47U + 2),
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            false
        };
    }

    float prev_cx = pts13[0];
    float prev_cy = pts13[1];

    for (int k = 0; k < n_pts; ++k) {
        const float* row = pts13 + k * 13;
        float cx = row[0];
        float cy = row[1];
        float p  = clampf(row[2], 0.01f, 1.0f);
        float spd = clampf(row[3], 0.05f, 4.0f);
        float xt = clampf(row[4], -1.0f, 1.0f);
        float yt = clampf(row[5], -1.0f, 1.0f);
        float ink = clampf(row[6], 0.0f, 1.0f);
        float wat = clampf(row[7], 0.0f, 1.0f);
        float rot_rad = row[8] * 0.0174532925f;
        float width_px = std::max(0.8f, row[9]);
        float cr = clampf(row[10], 0.0f, 1.0f);
        float cg = clampf(row[11], 0.0f, 1.0f);
        float cb = clampf(row[12], 0.0f, 1.0f);

        float vx = cx - prev_cx;
        float vy = cy - prev_cy;
        float vlen = std::hypot(vx, vy);
        float ux = (vlen > 1e-4f) ? (vx / vlen) : std::cos(rot_rad);
        float uy = (vlen > 1e-4f) ? (vy / vlen) : std::sin(rot_rad);

        // Contact radius: lifting (low p) converges tip; heavy pressure splays belly
        float base_r = width_px * 0.5f;
        // Tip convergence factor: 0.22 at tiny p (sharp tip), 1.0 at full p
        float belly = 0.22f + 0.78f * std::pow(p, 0.75f);
        float cos_r = std::cos(rot_rad);
        float sin_r = std::sin(rot_rad);

        // Side-brush (侧锋) elongation from 2D tilt along the actual tilt vector
        float tilt_mag = std::min(1.0f, std::hypot(xt, yt));
        float tilt_ux = (tilt_mag > 1e-4f) ? (xt / tilt_mag) : cos_r;
        float tilt_uy = (tilt_mag > 1e-4f) ? (yt / tilt_mag) : sin_r;
        float side_stretch = tilt_mag * prof.tilt_gain * 0.85f;

        // Dryness drives bristle splitting (分毫) and selective filament ink drop-out
        float dryness = clampf((1.0f - wat * 0.85f) * (1.0f - ink * 0.45f) + (spd - 0.5f) * 0.25f, 0.0f, 1.0f);
        float split_amount = dryness * prof.split_gain * (0.35f + 0.65f * p);
        // Re-convergence when lifting pressure or high water
        float converge = prof.spring_k * (1.0f - 0.55f * p) * (0.6f + 0.4f * wat);

        // Active bristle fraction: in dry/kubi mode, outer/lower-capacity bristles drop out cleanly
        // while keeping outer silhouette wide for flying-white!
        float active_thresh = clampf(1.0f - dryness * (brush_kind == 3 ? 0.58f : 0.35f), 0.22f, 1.0f);

        float fil_rad = std::max(0.55f, base_r * 0.14f * (0.7f + 0.5f * wat));

        for (int i = 0; i < N; ++i) {
            Bristle& b = bristles[i];

            // Bending lag opposite to motion + rebound spring-back
            float target_lag_x = -ux * prof.lag_gain * base_r * (0.3f + 0.7f * p) / b.stiff;
            float target_lag_y = -uy * prof.lag_gain * base_r * (0.3f + 0.7f * p) / b.stiff;
            float alpha_lag = clampf(0.25f + converge * 0.4f, 0.15f, 0.85f);
            b.lag_x = b.lag_x * (1.0f - alpha_lag) + target_lag_x * alpha_lag;
            b.lag_y = b.lag_y * (1.0f - alpha_lag) + target_lag_y * alpha_lag;

            // Splitting displacement into tuft clusters
            float splay_r = b.radius * (belly + p * (prof.splay_gain - 1.0f) * 0.35f);
            float split_dx = std::cos(b.cluster_angle) * split_amount * base_r * 0.32f * b.radius;
            float split_dy = std::sin(b.cluster_angle) * split_amount * base_r * 0.32f * b.radius;

            // Local disk -> rotated by brush rotation -> stretched along tilt direction (侧锋)
            float lx = (b.u0 * splay_r * base_r) + split_dx;
            float ly = (b.v0 * splay_r * base_r) + split_dy;
            float rx = lx * cos_r - ly * sin_r;
            float ry = lx * sin_r + ly * cos_r;
            float proj = rx * tilt_ux + ry * tilt_uy;
            rx += tilt_ux * proj * side_stretch;
            ry += tilt_uy * proj * side_stretch;
            float wx = rx + xt * base_r * 0.45f + b.lag_x;
            float wy = ry + yt * base_r * 0.45f + b.lag_y;

            float bx = cx + wx;
            float by = cy + wy;

            // Determine if this bristle deposits ink here (creates continuous longitudinal feibai)
            // Keep outer boundary bristles active often enough to preserve wide stroke silhouette
            bool is_rim = b.radius > 0.82f;
            float keep_score = b.ink_cap * (is_rim ? 1.12f : 1.0f);
            bool active = (keep_score >= (1.0f - active_thresh));

            if (active && b.has_prev) {
                float b_ink = clampf(ink * (0.65f + 0.35f * b.ink_cap) * prof.capacity, 0.0f, 1.0f);
                float b_wat = clampf(wat * prof.capacity, 0.0f, 1.0f);
                draw_aa_segment(
                    b.prev_x, b.prev_y, bx, by,
                    fil_rad, b_ink, b_wat, cr, cg, cb,
                    width, height, grain, prof.grain_sens,
                    out_pigment, out_water, out_rgb
                );
            }
            b.prev_x = bx;
            b.prev_y = by;
            b.has_prev = true;
        }
        prev_cx = cx;
        prev_cy = cy;
    }
}

} // extern "C"
