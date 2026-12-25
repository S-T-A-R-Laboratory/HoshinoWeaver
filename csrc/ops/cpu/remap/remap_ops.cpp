#include "remap_ops.h"

#include "common/camera_model_math.h"
#include "common/compat.h"
#include "common/cpu_compat.h"
#include "common/rgb_window.h"

#include <pybind11/numpy.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

std::array<double, 5> parse_dist_coeffs(const py::object& dist_obj, const char* name,
                                        bool* has_dist) {
    std::array<double, 5> coeffs = {0.0, 0.0, 0.0, 0.0, 0.0};
    *has_dist = false;
    if (dist_obj.is_none()) {
        return coeffs;
    }

    auto dist = dist_obj.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
    if (dist.ndim() != 1 || dist.shape(0) != 5) {
        throw std::invalid_argument(std::string("camera_model_remap_cpu: ") + name +
                                    " must be None or a 5-element projection coefficient array");
    }

    const double* ptr = dist.data();
    for (ssize_t idx = 0; idx < 5; ++idx) {
        if (!std::isfinite(ptr[idx])) {
            throw std::invalid_argument(std::string("camera_model_remap_cpu: ") + name +
                                        " must contain only finite values");
        }
        coeffs[static_cast<size_t>(idx)] = ptr[idx];
        *has_dist = *has_dist || ptr[idx] != 0.0;
    }
    return coeffs;
}

void validate_scalar_finite(const double value, const char* name, const bool non_zero = false) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string("camera_model_remap_cpu: ") + name +
                                    " must contain only finite values");
    }
    if (non_zero && value == 0.0) {
        throw std::invalid_argument(std::string("camera_model_remap_cpu: ") + name +
                                    " must be non-zero");
    }
}

void validate_rotation_finite(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& rotation) {
    const double* ptr = rotation.data();
    for (ssize_t idx = 0; idx < 9; ++idx) {
        if (!std::isfinite(ptr[idx])) {
            throw std::invalid_argument("camera_model_remap_cpu: rotation_dst_to_src "
                                        "must contain only finite values");
        }
    }
}

void validate_int_bounds(const ssize_t value, const char* name) {
    if (value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string("camera_model_remap_cpu: ") + name +
                                    " is too large");
    }
}

template <typename T> inline T cast_output(float value) {
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else if constexpr (std::is_same_v<T, unsigned char>) {
        value = std::min(std::max(value, 0.0F), 255.0F);
        return static_cast<unsigned char>(std::nearbyint(value));
    } else {
        value = std::min(std::max(value, 0.0F), 65535.0F);
        return static_cast<unsigned short>(std::nearbyint(value));
    }
}

template <typename T>
inline T interpolate_opencv5(const float p00, const float p01, const float p10, const float p11,
                             const float dx, const float dy, const bool exact_linear) {
    if (exact_linear) {
        return cast_output<T>(hnw::camera::bilinear_interpolate_exact(p00, p01, p10, p11, dx, dy));
    }

    const int frac_x = static_cast<int>(
        std::nearbyint(dx * static_cast<float>(hnw::camera::REMAP_LINEAR_TABLE_SIZE)));
    const int frac_y = static_cast<int>(
        std::nearbyint(dy * static_cast<float>(hnw::camera::REMAP_LINEAR_TABLE_SIZE)));
    if constexpr (std::is_same_v<T, unsigned char>) {
        const int wx0 = hnw::camera::REMAP_LINEAR_TABLE_SIZE - frac_x;
        const int wy0 = hnw::camera::REMAP_LINEAR_TABLE_SIZE - frac_y;
        const int accum =
            (static_cast<int>(p00) * wx0 * wy0 + static_cast<int>(p01) * frac_x * wy0 +
             static_cast<int>(p10) * wx0 * frac_y + static_cast<int>(p11) * frac_x * frac_y) *
            hnw::camera::REMAP_LINEAR_TABLE_WEIGHT_SCALE;
        constexpr int rounding_delta = 1 << (hnw::camera::REMAP_LINEAR_COEF_BITS - 1);
        return static_cast<unsigned char>((accum + rounding_delta) >>
                                          hnw::camera::REMAP_LINEAR_COEF_BITS);
    }
    return cast_output<T>(
        hnw::camera::bilinear_interpolate_table(p00, p01, p10, p11, frac_x, frac_y));
}

inline ssize_t source_offset(const int y, const int x, const ssize_t src_width, const int channels,
                             const int c) {
    return (static_cast<ssize_t>(y) * static_cast<ssize_t>(src_width) + static_cast<ssize_t>(x)) *
               static_cast<ssize_t>(channels) +
           static_cast<ssize_t>(c);
}

struct SamplePoint {
    int x, y;
    float dx, dy;
};

inline bool map_ray(double rx, double ry, double rz, const double* r, int projection, bool has_dist,
                    const double* coeffs, double fx, double fy, double cx, double cy, int width,
                    int height, SamplePoint& point) {
    const double x = r[0] * rx + r[1] * ry + r[2] * rz;
    const double y = r[3] * rx + r[4] * ry + r[5] * rz;
    const double z = r[6] * rx + r[7] * ry + r[8] * rz;
    double u, v;
    if (!hnw::camera::project(x, y, z, projection, has_dist, coeffs, &u, &v))
        return false;
    const double src_x = fx * u + cx, src_y = fy * v + cy;
    if (!std::isfinite(src_x) || !std::isfinite(src_y))
        return false;
    const float sx = static_cast<float>(src_x), sy = static_cast<float>(src_y);
    if (!(sx > -1.f && sx < width && sy > -1.f && sy < height))
        return false;
    point.x = static_cast<int>(std::floor(sx));
    point.y = static_cast<int>(std::floor(sy));
    point.dx = sx - point.x;
    point.dy = sy - point.y;
    return true;
}

// C1/C3/C4 use exact interpolation. Keep the legacy lookup table for other layouts.
template <typename T>
inline void sample_channels(const T* image, T* out, const SamplePoint& point, ssize_t src_width,
                            ssize_t src_height, int channels, bool exact_linear) {
    const int x0 = point.x, y0 = point.y, x1 = x0 + 1, y1 = y0 + 1;
    const float dx = point.dx, dy = point.dy;
    const ssize_t src_row_stride = src_width * channels;
    if (x0 >= 0 && x1 < src_width && y0 >= 0 && y1 < src_height) {
        const ssize_t base00 = static_cast<ssize_t>(y0) * src_row_stride +
                               static_cast<ssize_t>(x0) * static_cast<ssize_t>(channels);
        const ssize_t base01 = base00 + static_cast<ssize_t>(channels);
        const ssize_t base10 = base00 + src_row_stride;
        const ssize_t base11 = base10 + static_cast<ssize_t>(channels);
        for (int c = 0; c < channels; ++c) {
            out[c] = interpolate_opencv5<T>(
                static_cast<float>(image[base00 + c]), static_cast<float>(image[base01 + c]),
                static_cast<float>(image[base10 + c]), static_cast<float>(image[base11 + c]), dx,
                dy, exact_linear);
        }
        return;
    }

    for (int c = 0; c < channels; ++c) {
        float p00 = 0.0F;
        float p01 = 0.0F;
        float p10 = 0.0F;
        float p11 = 0.0F;
        if (x0 >= 0 && x0 < src_width && y0 >= 0 && y0 < src_height) {
            p00 = static_cast<float>(image[source_offset(y0, x0, src_width, channels, c)]);
        }
        if (x1 >= 0 && x1 < src_width && y0 >= 0 && y0 < src_height) {
            p01 = static_cast<float>(image[source_offset(y0, x1, src_width, channels, c)]);
        }
        if (x0 >= 0 && x0 < src_width && y1 >= 0 && y1 < src_height) {
            p10 = static_cast<float>(image[source_offset(y1, x0, src_width, channels, c)]);
        }
        if (x1 >= 0 && x1 < src_width && y1 >= 0 && y1 < src_height) {
            p11 = static_cast<float>(image[source_offset(y1, x1, src_width, channels, c)]);
        }
        out[c] = interpolate_opencv5<T>(p00, p01, p10, p11, dx, dy, exact_linear);
    }
}

template <typename T>
inline bool full_coverage(const SamplePoint& point, const uint8_t* mask, ssize_t width,
                          ssize_t height) {
    const auto x = point.x, y = point.y;
    if (!mask && x >= 0 && y >= 0 && x + 1 < width && y + 1 < height)
        return true;
    constexpr T opaque = std::numeric_limits<T>::max();
    const auto alpha = [&](int col, int row) {
        return col >= 0 && row >= 0 && col < width && row < height &&
                       (!mask || mask[row * width + col])
                   ? static_cast<float>(opaque)
                   : 0.0F;
    };
    // Match the rounded alpha in a remapped RGBA frame, including subpixel borders.
    return interpolate_opencv5<T>(alpha(x, y), alpha(x + 1, y), alpha(x, y + 1),
                                  alpha(x + 1, y + 1), point.dx, point.dy, true) == opaque;
}

template <typename T>
void camera_model_remap_cpu_kernel(
    const T* HNW_RESTRICT image, T* HNW_RESTRICT out, const int src_height, const int src_width,
    const int channels, const int out_height, const int out_width, const double fx_src,
    const double fy_src, const double cx_src, const double cy_src, const double fx_dst,
    const double fy_dst, const double cx_dst, const double cy_dst,
    const double* HNW_RESTRICT rotation_dst_to_src, const int src_projection,
    const bool src_has_dist, const double* HNW_RESTRICT src_dist_coeffs, const int dst_projection,
    const bool dst_has_dist, const double* HNW_RESTRICT dst_dist_coeffs) {
    const double inv_fx_dst = 1.0 / fx_dst;
    const double inv_fy_dst = 1.0 / fy_dst;
    const bool exact_linear = hnw::camera::remap_uses_exact_linear(channels);
    const ssize_t out_row_stride = static_cast<ssize_t>(out_width) * static_cast<ssize_t>(channels);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < out_height; ++row) {
        const double yd = (static_cast<double>(row) - cy_dst) * inv_fy_dst;
        const ssize_t out_row_base = static_cast<ssize_t>(row) * out_row_stride;
        for (int col = 0; col < out_width; ++col) {
            const double xd = (static_cast<double>(col) - cx_dst) * inv_fx_dst;
            double ray_x = 0.0;
            double ray_y = 0.0;
            double ray_z = 0.0;
            hnw::camera::unproject(xd, yd, dst_projection, dst_has_dist, dst_dist_coeffs, &ray_x,
                                   &ray_y, &ray_z);

            const auto out_base = out_row_base + static_cast<ssize_t>(col) * channels;
            SamplePoint point;
            if (map_ray(ray_x, ray_y, ray_z, rotation_dst_to_src, src_projection, src_has_dist,
                        src_dist_coeffs, fx_src, fy_src, cx_src, cy_src, src_width, src_height,
                        point)) {
                sample_channels(image, out + out_base, point, src_width, src_height, channels,
                                exact_linear);
            } else {
                std::fill_n(out + out_base, channels, T{0});
            }
        }
    }
}

template <typename T>
py::array_t<T> camera_model_remap_cpu_impl(
    const py::array_t<T, py::array::c_style | py::array::forcecast>& image,
    const ssize_t out_height, const ssize_t out_width, const double fx_src, const double fy_src,
    const double cx_src, const double cy_src, const double fx_dst, const double fy_dst,
    const double cx_dst, const double cy_dst,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& rotation_dst_to_src,
    const py::object& src_dist_coeffs_obj, const py::object& dst_dist_coeffs_obj,
    const int src_projection, const int dst_projection) {
    if (out_height <= 0 || out_width <= 0) {
        throw std::invalid_argument(
            "camera_model_remap_cpu: output height and width must be positive");
    }
    if (image.ndim() != 2 && image.ndim() != 3) {
        throw std::invalid_argument(
            "camera_model_remap_cpu: image must have shape (H, W) or (H, W, C)");
    }
    if (image.shape(0) <= 0 || image.shape(1) <= 0) {
        throw std::invalid_argument(
            "camera_model_remap_cpu: image height and width must be positive");
    }
    if (image.ndim() == 3 && image.shape(2) <= 0) {
        throw std::invalid_argument("camera_model_remap_cpu: image channels must be positive");
    }
    validate_int_bounds(out_height, "out_height");
    validate_int_bounds(out_width, "out_width");
    validate_int_bounds(image.shape(0), "image height");
    validate_int_bounds(image.shape(1), "image width");
    if (image.ndim() == 3) {
        validate_int_bounds(image.shape(2), "image channels");
    }
    if (out_height > std::numeric_limits<int>::max() / out_width) {
        throw std::invalid_argument("camera_model_remap_cpu: output image is too large");
    }
    if (rotation_dst_to_src.ndim() != 2 || rotation_dst_to_src.shape(0) != 3 ||
        rotation_dst_to_src.shape(1) != 3) {
        throw std::invalid_argument(
            "camera_model_remap_cpu: rotation_dst_to_src must have shape (3, 3)");
    }
    validate_scalar_finite(fx_src, "fx_src", true);
    validate_scalar_finite(fy_src, "fy_src", true);
    validate_scalar_finite(cx_src, "cx_src");
    validate_scalar_finite(cy_src, "cy_src");
    validate_scalar_finite(fx_dst, "fx_dst", true);
    validate_scalar_finite(fy_dst, "fy_dst", true);
    validate_scalar_finite(cx_dst, "cx_dst");
    validate_scalar_finite(cy_dst, "cy_dst");
    validate_rotation_finite(rotation_dst_to_src);
    if (!hnw::camera::valid_projection(src_projection) ||
        !hnw::camera::valid_projection(dst_projection)) {
        throw std::invalid_argument("camera_model_remap_cpu: projection must be 0 "
                                    "(perspective) or 1 (fisheye)");
    }

    auto image_info = image.request();
    auto rotation_info = rotation_dst_to_src.request();
    bool src_has_dist = false;
    bool dst_has_dist = false;
    const auto src_dist_coeffs =
        parse_dist_coeffs(src_dist_coeffs_obj, "src_dist_coeffs", &src_has_dist);
    const auto dst_dist_coeffs =
        parse_dist_coeffs(dst_dist_coeffs_obj, "dst_dist_coeffs", &dst_has_dist);
    const int src_height = static_cast<int>(image.shape(0));
    const int src_width = static_cast<int>(image.shape(1));
    const int channels = image.ndim() == 3 ? static_cast<int>(image.shape(2)) : 1;

    std::vector<py::ssize_t> out_shape = {out_height, out_width};
    if (image.ndim() == 3) {
        out_shape.push_back(static_cast<py::ssize_t>(channels));
    }
    py::array_t<T> out(out_shape);
    auto out_info = out.request();

    {
        py::gil_scoped_release release;
        camera_model_remap_cpu_kernel(
            static_cast<const T*>(image_info.ptr), static_cast<T*>(out_info.ptr), src_height,
            src_width, channels, static_cast<int>(out_height), static_cast<int>(out_width), fx_src,
            fy_src, cx_src, cy_src, fx_dst, fy_dst, cx_dst, cy_dst,
            static_cast<const double*>(rotation_info.ptr), src_projection, src_has_dist,
            src_dist_coeffs.data(), dst_projection, dst_has_dist, dst_dist_coeffs.data());
    }
    return out;
}

py::array camera_model_remap_cpu_dispatch(
    const py::array& image, const ssize_t out_height, const ssize_t out_width, const double fx_src,
    const double fy_src, const double cx_src, const double cy_src, const double fx_dst,
    const double fy_dst, const double cx_dst, const double cy_dst,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& rotation_dst_to_src,
    const py::object& src_dist_coeffs, const py::object& dst_dist_coeffs, const int src_projection,
    const int dst_projection) {
    if (py::isinstance<py::array_t<unsigned char>>(image)) {
        return camera_model_remap_cpu_impl<unsigned char>(
            image.cast<py::array_t<unsigned char>>(), out_height, out_width, fx_src, fy_src, cx_src,
            cy_src, fx_dst, fy_dst, cx_dst, cy_dst, rotation_dst_to_src, src_dist_coeffs,
            dst_dist_coeffs, src_projection, dst_projection);
    }
    if (py::isinstance<py::array_t<unsigned short>>(image)) {
        return camera_model_remap_cpu_impl<unsigned short>(
            image.cast<py::array_t<unsigned short>>(), out_height, out_width, fx_src, fy_src,
            cx_src, cy_src, fx_dst, fy_dst, cx_dst, cy_dst, rotation_dst_to_src, src_dist_coeffs,
            dst_dist_coeffs, src_projection, dst_projection);
    }
    if (py::isinstance<py::array_t<float>>(image)) {
        return camera_model_remap_cpu_impl<float>(
            image.cast<py::array_t<float>>(), out_height, out_width, fx_src, fy_src, cx_src, cy_src,
            fx_dst, fy_dst, cx_dst, cy_dst, rotation_dst_to_src, src_dist_coeffs, dst_dist_coeffs,
            src_projection, dst_projection);
    }
    throw std::invalid_argument("camera_model_remap_cpu: unsupported image "
                                "dtype; expected uint8/uint16/float32");
}

template <typename T>
py::tuple remap_rgb_window(const hnw::RgbFrames<T>& frames, ssize_t center,
                           const py::array_t<double, py::array::c_style>& rotations,
                           const hnw::SpatialMasks& mask, double fx, double fy, double cx,
                           double cy, const py::object& dist, int projection) {
    const ssize_t n = static_cast<ssize_t>(frames.size());
    if (n < 1 || n > 9 || center < 0 || center >= n)
        throw std::invalid_argument("RGB remap window: invalid frame count or center");
    const auto& first = frames.front();
    if (first.ndim() != 3 || first.size() <= 0)
        throw std::invalid_argument("RGB remap window: expected nonempty RGB frames");
    const auto height = first.shape(0), width = first.shape(1);
    validate_int_bounds(height, "height");
    validate_int_bounds(width, "width");
    if (height > std::numeric_limits<int>::max() / width)
        throw std::invalid_argument("RGB remap window: image too large");
    const auto data = hnw::rgb_pointers(frames, height, width);
    if (mask && (mask->ndim() != 2 || mask->shape(0) != height || mask->shape(1) != width))
        throw std::invalid_argument("RGB remap window: expected (H,W) mask");
    if (rotations.ndim() != 3 || rotations.shape(0) != n || rotations.shape(1) != 3 ||
        rotations.shape(2) != 3 || reinterpret_cast<uintptr_t>(rotations.data()) % alignof(double))
        throw std::invalid_argument("RGB remap window: expected (N,3,3) rotations");
    const double* rot = rotations.data();
    for (ssize_t i = 0; i < n * 9; ++i)
        validate_scalar_finite(rot[i], "rotations");
    validate_scalar_finite(fx, "fx", true);
    validate_scalar_finite(fy, "fy", true);
    validate_scalar_finite(cx, "cx");
    validate_scalar_finite(cy, "cy");
    if (!hnw::camera::valid_projection(projection))
        throw std::invalid_argument("RGB remap window: unsupported projection");
    bool has_dist = false;
    const auto coeffs = parse_dist_coeffs(dist, "dist_coeffs", &has_dist);
    const auto* roi = mask ? mask->data() : nullptr;
    const auto pixels = height * width;
    const double ix = 1.0 / fx, iy = 1.0 / fy;
    py::array_t<T> stack({n, height, width, ssize_t{3}});
    py::array_t<uint8_t> masks({n, height, width});
    T* dst = stack.mutable_data();
    auto* valid = masks.mutable_data();
    {
        py::gil_scoped_release release;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static, 4)
#endif
        for (ssize_t row = 0; row < height; ++row) {
            const double yd = (row - cy) * iy;
            for (ssize_t col = 0; col < width; ++col) {
                const auto p = row * width + col;
                const bool included = !roi || roi[p];
                double rx = 0., ry = 0., rz = 0.;
                if (included)
                    hnw::camera::unproject((col - cx) * ix, yd, projection, has_dist, coeffs.data(),
                                           &rx, &ry, &rz);
                for (ssize_t f = 0; f < n; ++f) {
                    const auto offset = f * pixels + p;
                    T* rgb = dst + 3 * offset;
                    if (f == center) {
                        std::copy_n(data[f] + 3 * p, 3, rgb);
                        valid[offset] = included;
                        continue;
                    }
                    SamplePoint point;
                    const bool covered =
                        included &&
                        map_ray(rx, ry, rz, rot + 9 * f, projection, has_dist, coeffs.data(), fx,
                                fy, cx, cy, static_cast<int>(width), static_cast<int>(height),
                                point) &&
                        full_coverage<T>(point, roi, width, height);
                    valid[offset] = covered;
                    if (covered)
                        sample_channels(data[f], rgb, point, width, height, 3, true);
                    else
                        std::fill_n(rgb, 3, T{0});
                }
            }
        }
    }
    return py::make_tuple(stack, masks);
}

} // namespace

void bind_remap_ops(py::module_& m) {
    m.def("camera_model_remap_window_cpu", &remap_rgb_window<uint8_t>,
          py::arg("frames").noconvert(), py::arg("center"), py::arg("rotations").noconvert(),
          py::arg("mask").noconvert(), py::arg("fx"), py::arg("fy"), py::arg("cx"), py::arg("cy"),
          py::arg("dist_coeffs"), py::arg("projection"));
    m.def("camera_model_remap_window_cpu", &remap_rgb_window<uint16_t>,
          py::arg("frames").noconvert(), py::arg("center"), py::arg("rotations").noconvert(),
          py::arg("mask").noconvert(), py::arg("fx"), py::arg("fy"), py::arg("cx"), py::arg("cy"),
          py::arg("dist_coeffs"), py::arg("projection"));
    m.def("camera_model_remap_cpu", &camera_model_remap_cpu_dispatch, py::arg("image"),
          py::arg("out_height"), py::arg("out_width"), py::arg("fx_src"), py::arg("fy_src"),
          py::arg("cx_src"), py::arg("cy_src"), py::arg("fx_dst"), py::arg("fy_dst"),
          py::arg("cx_dst"), py::arg("cy_dst"), py::arg("rotation_dst_to_src"),
          py::arg("src_dist_coeffs") = py::none(), py::arg("dst_dist_coeffs") = py::none(),
          py::arg("src_projection") = hnw::camera::PROJECTION_PERSPECTIVE,
          py::arg("dst_projection") = hnw::camera::PROJECTION_PERSPECTIVE,
          "Apply a camera-model remap with fused grid generation and bilinear "
          "sampling using OpenMP.");
}
