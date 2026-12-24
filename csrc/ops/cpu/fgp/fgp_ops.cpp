#include "fgp_ops.h"

#include "common/compat.h"
#include "common/rgb_window.h"
#include "fgp_internal.h"
#include "window_mean.h"

namespace {

template <typename T, typename Sum>
py::array_t<T> rolling_mean_update(hnw::MutableCArray<Sum> total, const hnw::RgbFrames<T>& added,
                                   const hnw::RgbFrames<T>& removed, ssize_t count,
                                   const hnw::SpatialMasks& mask) {
    hnw::require_mutable_c_array(total, "rolling_mean_update", "total");
    if (total.ndim() != 3 || total.shape(2) != 3 || !total.size() ||
        reinterpret_cast<uintptr_t>(total.data()) % alignof(Sum))
        throw std::invalid_argument("rolling_mean_update: expected aligned RGB total");
    if (count < 1 || count > std::numeric_limits<Sum>::max() / std::numeric_limits<T>::max() ||
        added.size() > static_cast<size_t>(count))
        throw std::invalid_argument("rolling_mean_update: invalid count");
    const auto height = total.shape(0), width = total.shape(1);
    if (mask && (mask->ndim() != 2 || mask->shape(0) != height || mask->shape(1) != width))
        throw std::invalid_argument("rolling_mean_update: expected (H,W) mask");
    const auto incoming = hnw::rgb_pointers(added, height, width);
    const auto outgoing = hnw::rgb_pointers(removed, height, width);
    const auto check_input = [&](const py::array& input) {
        const auto a = reinterpret_cast<uintptr_t>(total.data());
        const auto b = reinterpret_cast<uintptr_t>(input.data());
        if (a < b + input.nbytes() && b < a + total.nbytes())
            throw std::invalid_argument("rolling_mean_update: input overlaps total");
    };
    for (const auto& frame : added)
        check_input(frame);
    for (const auto& frame : removed)
        check_input(frame);
    if (mask)
        check_input(*mask);

    py::array_t<T> result({height, width, ssize_t{3}});
    auto* out = result.mutable_data();
    auto* sum = total.mutable_data();
    const auto* valid = mask ? mask->data() : nullptr;
    {
        py::gil_scoped_release release;
        hnw::cpu::rgb_mean(incoming, valid, 0, height * width, out, sum, outgoing,
                           static_cast<uint32_t>(count));
    }
    return result;
}
} // namespace

void bind_fgp_ops(py::module_& m) {
    bind_fgp_accumulate_ops(m);
    bind_fgp_merge_ops(m);
    bind_sigma_clip_merge_ops(m);
    bind_huber_accumulate_ops(m);
    m.def("rolling_mean_update", &rolling_mean_update<uint8_t, uint16_t>,
          py::arg("total").noconvert(), py::arg("added").noconvert(),
          py::arg("removed").noconvert(), py::arg("count"), py::arg("mask").noconvert());
    m.def("rolling_mean_update", &rolling_mean_update<uint16_t, uint32_t>,
          py::arg("total").noconvert(), py::arg("added").noconvert(),
          py::arg("removed").noconvert(), py::arg("count"), py::arg("mask").noconvert());
}
