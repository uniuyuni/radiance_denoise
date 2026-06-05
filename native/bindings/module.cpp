#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "rdn/denoise.hpp"

namespace py = pybind11;

static py::array denoise_py(py::array image, double luminance, double color,
                            double gamma, py::object white, std::string device,
                            int subsample) {
    auto a = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(image);
    if (!a) throw std::runtime_error("image must be a real float array");
    auto info = a.request();

    int H, W, C;
    if (info.ndim == 2) {
        H = (int)info.shape[0];
        W = (int)info.shape[1];
        C = 1;
    } else if (info.ndim == 3) {
        H = (int)info.shape[0];
        W = (int)info.shape[1];
        C = (int)info.shape[2];
    } else {
        throw std::runtime_error("image must be 2D (H,W) or 3D (H,W,C)");
    }

    rdn::Params p;
    p.luminance = (float)luminance;
    p.color = (float)color;
    p.gamma = (float)gamma;
    p.white = white.is_none() ? 0.0f : (float)white.cast<double>();
    p.subsample = subsample;

    rdn::Device dev = rdn::Device::Auto;
    if (device == "cpu")
        dev = rdn::Device::Cpu;
    else if (device == "metal" || device == "gpu")
        dev = rdn::Device::Metal;
    else if (device != "auto")
        throw std::runtime_error("device must be 'auto', 'cpu', 'metal', or 'gpu'");

    py::array_t<float> out(info.shape);
    const float* in = (const float*)info.ptr;
    float* o = (float*)out.request().ptr;
    {
        py::gil_scoped_release release;
        rdn::denoise(in, o, H, W, C, p, dev);
    }
    return std::move(out);
}

PYBIND11_MODULE(_native, m) {
    m.doc() = "radiance_denoise native core (CPU/OpenMP now; Metal/CUDA backends planned)";
    m.def("denoise", &denoise_py, py::arg("image"), py::arg("luminance") = 50.0,
          py::arg("color") = 50.0, py::arg("gamma") = 2.2, py::arg("white") = py::none(),
          py::arg("device") = "auto", py::arg("subsample") = 4,
          "Perceptual-space, edge-aware denoise. Linear in, linear out. "
          "subsample=1 is the exact guided filter; >1 uses the fast guided filter.");
    m.def("metal_available", &rdn::metal_available);
}
