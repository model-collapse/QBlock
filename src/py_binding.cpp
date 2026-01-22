// Copyright 2024 QBlock Authors
// SPDX-License-Identifier: Apache-2.0
//
// Python bindings for QBlock index.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "bitq_index.h"
#include "data_types.h"
#include "lut.h"

namespace py = pybind11;

using namespace qblock;

PYBIND11_MODULE(qblock, m) {
  m.doc() = "QBlock: Efficient sparse vector retrieval with block-based quantization";

  // Parameter class.
  py::class_<Parameter>(m, "Parameter")
      .def(py::init<int, float, int, int, int, int, float, float, int>(),
           py::arg("l") = 1000,
           py::arg("a") = 0.0f,
           py::arg("b") = 100,
           py::arg("k") = 5,
           py::arg("threads") = 8,
           py::arg("window_size") = 100000,
           py::arg("doc_cut_alpha") = 1.0f,
           py::arg("doc_cut_alpha_2") = 1.0f,
           py::arg("window_group_size") = 1)
      .def("to_string", &Parameter::to_string)
      .def_readwrite("l", &Parameter::l)
      .def_readwrite("a", &Parameter::a)
      .def_readwrite("b", &Parameter::b)
      .def_readwrite("k", &Parameter::k)
      .def_readwrite("threads", &Parameter::threads)
      .def_readwrite("window_size", &Parameter::window_size)
      .def_readwrite("doc_cut_alpha", &Parameter::doc_cut_alpha)
      .def_readwrite("doc_cut_alpha_2", &Parameter::doc_cut_alpha_2)
      .def_readwrite("window_group_size", &Parameter::window_group_size);

  // QueryArguments class.
  py::class_<QueryArguments>(m, "QueryArguments")
      .def(py::init<int, int, int, float, int, int, bool, float, float, int, bool, int>(),
           py::arg("k"),
           py::arg("kprime"),
           py::arg("cut"),
           py::arg("heap_factor"),
           py::arg("ip_budget") = 0,
           py::arg("doc_limit") = 0,
           py::arg("alpha_mass") = true,
           py::arg("alpha") = 0.5f,
           py::arg("alpha2") = 0.0f,
           py::arg("threads") = 8,
           py::arg("dump_metric") = false,
           py::arg("time_budget_us") = 0)
      .def("to_string", &QueryArguments::to_string)
      .def_readwrite("k", &QueryArguments::k)
      .def_readwrite("kprime", &QueryArguments::kprime)
      .def_readwrite("cut", &QueryArguments::cut)
      .def_readwrite("heap_factor", &QueryArguments::heap_factor)
      .def_readwrite("ip_budget", &QueryArguments::ip_budget)
      .def_readwrite("doc_limit", &QueryArguments::doc_limit)
      .def_readwrite("alpha_mass", &QueryArguments::alpha_mass)
      .def_readwrite("alpha", &QueryArguments::alpha)
      .def_readwrite("alpha2", &QueryArguments::alpha2)
      .def_readwrite("threads", &QueryArguments::threads)
      .def_readwrite("dump_metric", &QueryArguments::dump_metric)
      .def_readwrite("time_budget_us", &QueryArguments::time_budget_us);

  // BitQIndex class.
  py::class_<BitQIndex>(m, "BitQIndex")
      .def(py::init<>())
      .def(py::init<Parameter>(), py::arg("parameter"))
      .def("load", &BitQIndex::Load,
           py::arg("filename"),
           py::arg("batch_size") = 0,
           "Load document vectors from CSR file")
      .def("search",
           [](BitQIndex& self,
              std::tuple<int, int> shape,
              py::array_t<uint32_t> indptr,
              py::array_t<uint32_t> indices,
              py::array_t<float> data,
              QueryArguments arguments) {
             auto indptr_buf = indptr.request();
             auto indices_buf = indices.request();
             auto data_buf = data.request();

             std::vector<uint32_t> indptr_vec(
                 static_cast<uint32_t*>(indptr_buf.ptr),
                 static_cast<uint32_t*>(indptr_buf.ptr) + indptr_buf.size);
             std::vector<uint32_t> indices_vec(
                 static_cast<uint32_t*>(indices_buf.ptr),
                 static_cast<uint32_t*>(indices_buf.ptr) + indices_buf.size);
             std::vector<float> data_vec(
                 static_cast<float*>(data_buf.ptr),
                 static_cast<float*>(data_buf.ptr) + data_buf.size);

             return self.Search(shape, indptr_vec, indices_vec, data_vec,
                                arguments);
           },
           py::arg("shape"),
           py::arg("indptr"),
           py::arg("indices"),
           py::arg("data"),
           py::arg("arguments"),
           "Search for nearest neighbors")
      .def("from_file", &BitQIndex::FromFile,
           py::arg("file_name"),
           "Load index from file")
      .def("to_file", &BitQIndex::ToFile,
           py::arg("file_name"),
           "Save index to file");

  // LUT loading functions.
  m.def("load_lut", &load_LUT,
        py::arg("filename"),
        "Load lookup table from CSV file");
  m.def("load_quant_map", &load_term_quant_map,
        py::arg("filename"),
        "Load quantization map from CSV file");

  // Version info.
  m.attr("__version__") = "1.0.0";
}
