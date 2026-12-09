#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "dsp_core.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_cpp_engine, m) {
    m.doc() = "Optional C++ DSP engine for ppg_pipeline";

    py::class_<ppg_dsp::BiquadFilter>(m, "BiquadFilter")
        .def(py::init<double, double, double, double, double>(),
             py::arg("b0") = 1.0, py::arg("b1") = 0.0, py::arg("b2") = 0.0,
             py::arg("a1") = 0.0, py::arg("a2") = 0.0)
        .def("reset", &ppg_dsp::BiquadFilter::reset)
        .def("process_sample", &ppg_dsp::BiquadFilter::process_sample, py::arg("x"))
        .def("process_block", &ppg_dsp::BiquadFilter::process_block, py::arg("input"));

    py::class_<ppg_dsp::MultiAxisNLMS>(m, "MultiAxisNLMS")
        .def(py::init<std::size_t, double, double>(),
             py::arg("taps") = 16, py::arg("step_size") = 0.05, py::arg("eps") = 1e-6)
        .def("reset", &ppg_dsp::MultiAxisNLMS::reset)
        .def("process_sample", &ppg_dsp::MultiAxisNLMS::process_sample,
             py::arg("ppg_val"), py::arg("ax"), py::arg("ay"), py::arg("az"))
        .def("process_block", &ppg_dsp::MultiAxisNLMS::process_block,
             py::arg("ppg"), py::arg("ax"), py::arg("ay"), py::arg("az"));
}
