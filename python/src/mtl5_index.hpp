#pragma once
// mtl5-python -- one Python index into one axis, shared by every container's
// __getitem__ and __setitem__ (tensors since #248, the dense vectors and
// matrices and NDArray since #268).
//
// An index is taken as a Python object, not as size_t, so that a negative one
// counts from the end as in NumPy, and an out-of-range one is an IndexError
// rather than nanobind's "incompatible function arguments" TypeError.

#include <nanobind/nanobind.h>

#include <cstddef>
#include <string>
#include <utility>

namespace mtl5py {

namespace nb = nanobind;

/// NumPy's bool scalar type, or null while NumPy is not imported (then no
/// NumPy bool can exist). Looked up in sys.modules, so indexing never imports
/// NumPy, and kept once found: numpy.bool_ cannot be subclassed, so a pointer
/// comparison identifies it. That replaces a type-name string comparison on
/// every axis of every t[i, j] (#254). Only a type is kept: a stub or a mock in
/// sys.modules['numpy'] whose bool_ is anything else is not cached, so it
/// cannot stand in for the real numpy.bool_ once NumPy is imported (#260).
/// Inline, so the whole extension shares one cache.
inline PyObject* numpy_bool_type() {
    static PyObject* cached = nullptr;
    if (cached) return cached;
    // A strong reference: the attribute lookup can run Python code (a module
    // __getattr__) that drops numpy from sys.modules, and with it the module.
    PyObject* found = PyDict_GetItemString(PyImport_GetModuleDict(), "numpy");  // borrowed
    if (!found) return nullptr;
    nb::object np = nb::borrow(found);
    PyObject* tp = PyObject_GetAttrString(np.ptr(), "bool_");  // new reference
    if (!tp) {
        PyErr_Clear();
        return nullptr;
    }
    if (!PyType_Check(tp)) {
        Py_DECREF(tp);
        return nullptr;
    }
    cached = tp;  // kept for the life of the process
    return cached;
}

/// One index into an axis of n entries, as a position in [0, n). A negative
/// index counts from the end (-1 is the last).
///
/// `what` starts the TypeError's message ("tensor indices must be integers"),
/// and `where()` names the axis in the IndexError's ("dimension 3", "axis 0
/// with size 3"). `where` is called only on that error path, so the common case
/// builds no string.
///
/// Python's bool and NumPy's bool scalar both have __index__ (NumPy's with a
/// DeprecationWarning), so they are refused by type: v[True] would otherwise
/// read entry 1. NumPy's type is numpy.bool since NumPy 2, numpy.bool_ before,
/// and both names refer to the one type.
template <typename Where>
std::size_t py_index(nb::handle h, std::size_t n, const char* what, Where&& where) {
    nb::object i;
    if (PyLong_CheckExact(h.ptr())) {
        i = nb::borrow(h);  // the common case: a plain int needs no checks
    } else {
        if (PyBool_Check(h.ptr()))
            throw nb::type_error((std::string(what) + ", not bool").c_str());
        PyObject* np_bool = numpy_bool_type();
        if (np_bool && reinterpret_cast<PyObject*>(Py_TYPE(h.ptr())) == np_bool)
            throw nb::type_error((std::string(what) + ", not numpy.bool").c_str());
        i = nb::steal(PyNumber_Index(h.ptr()));
    }
    if (!i.is_valid()) {
        PyErr_Clear();
        throw nb::type_error((std::string(what) + ", not " +
                              std::string(nb::type_name(h.type()).c_str())).c_str());
    }
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(i.ptr(), &overflow);
    const auto d = static_cast<long long>(n);
    // An index beyond long long is named without its value: str() of a huge
    // int raises ValueError past 4300 digits, which would replace the
    // IndexError.
    if (overflow != 0)
        throw nb::index_error(("index out of range for " + std::string(where())).c_str());
    if (v < -d || v >= d)
        throw nb::index_error(("index " + std::to_string(v) + " out of range for " +
                               std::string(where())).c_str());
    return static_cast<std::size_t>(v < 0 ? v + d : v);
}

/// A position along a vector of n entries.
inline std::size_t vector_index(nb::handle h, std::size_t n) {
    return py_index(h, n, "vector indices must be integers",
                    [n] { return "axis 0 with size " + std::to_string(n); });
}

/// A (row, column) position in a matrix of r x c entries. The key is a tuple
/// of two integers; a list of two is accepted too, as the size_t-pair binding
/// it replaces did.
inline std::pair<std::size_t, std::size_t> matrix_index(nb::handle key, std::size_t r,
                                                        std::size_t c) {
    const bool tup = PyTuple_Check(key.ptr());
    if (!(tup || PyList_Check(key.ptr())) || PySequence_Size(key.ptr()) != 2)
        throw nb::type_error("a matrix is indexed by a tuple of two integers, m[i, j]");
    nb::object i = nb::steal(PySequence_GetItem(key.ptr(), 0));
    nb::object j = nb::steal(PySequence_GetItem(key.ptr(), 1));
    if (!i.is_valid() || !j.is_valid()) throw nb::python_error();
    const char* what = "matrix indices must be integers";
    return {py_index(i, r, what, [r] { return "axis 0 with size " + std::to_string(r); }),
            py_index(j, c, what, [c] { return "axis 1 with size " + std::to_string(c); })};
}

}  // namespace mtl5py
