/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Runtime selection of the cuSPARSE SpMV that PDLP calls for A*x and A^T*y (experimental), and two
// defaults that need no timing.
//
// This header holds the part that does not depend on cuSPARSE or on cuOpt types: the environment
// controls and a small timing core that measures candidate calls with CUDA graphs and picks the
// fastest. The cuSPARSE calls themselves live in cusparse_view.cu
// (cusparse_view_t::select_spmv_impls). Keeping the core free of cuOpt types lets a stand-alone
// benchmark include this file and exercise exactly the code PDLP runs.
//
// clang-format off
// Environment controls (read once per process). A value is a number: 0 switches a control off, any
// other number on; "true" or "on" are not understood.
//   CUOPT_SPMV_REDO_PREPROCESS   default 1. Redo the CSR_ALG2 preprocess of the PDHG matrices after
//                                their CSR pointers were re-pointed (newer cuSPARSE drops it there).
//                                0: do not.
//   CUOPT_SPMV_MIXED_SPMVOP      default 1. Mixed precision (FP32 matrix): call SpMVOp with host
//                                scalars instead of CSR_ALG2, after a one-time check of its result
//                                against the CSR_ALG2 call. 0: keep CSR_ALG2.
//   CUOPT_SPMV_SELECT            0 or unset: no timing-based selection (the two defaults above still
//                                apply). 1: time the candidate cuSPARSE calls of each matrix side
//                                and use the fastest.
//   CUOPT_SPMV_SELECT_LOG        1: print the library path and the time of every candidate
//                                (otherwise one short line per side).
//   CUOPT_SPMV_SELECT_MIN_NNZ    FP64 path only: sides with fewer nonzeros keep the shipped call
//                                (default 1000000).
//   CUOPT_SPMV_SELECT_MARGIN     a candidate replaces the shipped call only if it is at least this
//                                fraction faster (default 0.03).
//   CUOPT_SPMV_SELECT_ALG2       0: never try SpMVOp ALG2 (default 1: tried when its workspace
//                                fits).
//   CUOPT_SPMV_SELECT_TARGET_MS  length of one timing replay in ms (default 0.5).
// clang-format on

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::pdlp::spmv_select {

struct options_t {
  bool enabled{false};         // timing-based selection (CUOPT_SPMV_SELECT)
  bool redo_preprocess{true};  // C1: preprocess again after the CSR pointers were re-pointed
  bool mixed_spmvop{true};     // mixed precision: SpMVOp with host scalars instead of CSR_ALG2
  bool log{false};
  int64_t min_nnz{1000000};
  double margin{0.03};
  bool allow_alg2{true};
  double target_ms{0.5};
  int replays{3};
  int min_k{8};
  int max_k{256};
};

inline double env_double(const char* name, double fallback)
{
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0') { return fallback; }
  char* end    = nullptr;
  double value = std::strtod(v, &end);
  return (end != v) ? value : fallback;
}

inline options_t read_options()
{
  options_t o;
  o.enabled         = env_double("CUOPT_SPMV_SELECT", 0.0) != 0.0;
  o.redo_preprocess = env_double("CUOPT_SPMV_REDO_PREPROCESS", 1.0) != 0.0;
  o.mixed_spmvop    = env_double("CUOPT_SPMV_MIXED_SPMVOP", 1.0) != 0.0;
  o.log             = env_double("CUOPT_SPMV_SELECT_LOG", 0.0) != 0.0;
  o.min_nnz         = static_cast<int64_t>(env_double("CUOPT_SPMV_SELECT_MIN_NNZ", 1000000.0));
  o.margin          = env_double("CUOPT_SPMV_SELECT_MARGIN", 0.03);
  o.allow_alg2      = env_double("CUOPT_SPMV_SELECT_ALG2", 1.0) != 0.0;
  o.target_ms       = env_double("CUOPT_SPMV_SELECT_TARGET_MS", 0.5);
  return o;
}

inline const options_t& options()
{
  static const options_t o = read_options();
  return o;
}

// One candidate: a name and a function that enqueues ONE SpMV on the stream. The call must be
// capturable into a CUDA graph (every call PDLP makes inside its iteration graph is).
struct candidate_t {
  std::string name;
  std::function<void(cudaStream_t)> call;
};

struct timing_t {
  std::vector<double> us;  // time per call in microseconds, +infinity if the candidate failed
  int k{0};                // calls per timing graph
  double overhead_ms{0.0};
};

constexpr double kFailed = std::numeric_limits<double>::infinity();

namespace detail {
inline void check(cudaError_t e, const char* what)
{
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("spmv_select: ") + what + ": " + cudaGetErrorString(e));
  }
}
}  // namespace detail

namespace detail {
struct event_guard_t {
  cudaEvent_t e{nullptr};
  ~event_guard_t()
  {
    if (e != nullptr) { cudaEventDestroy(e); }
  }
};
struct graphs_guard_t {
  std::vector<cudaGraph_t> graphs;
  std::vector<cudaGraphExec_t> execs;
  explicit graphs_guard_t(size_t n) : graphs(n, nullptr), execs(n, nullptr) {}
  ~graphs_guard_t()
  {
    for (auto e : execs) {
      if (e != nullptr) { cudaGraphExecDestroy(e); }
    }
    for (auto g : graphs) {
      if (g != nullptr) { cudaGraphDestroy(g); }
    }
  }
};
}  // namespace detail

// Times every candidate. Each one is first called once eagerly (outside any capture, so lazy module
// loading and library initialisation do not end up inside a graph) and, if `validate` is given, its
// output is checked there (validate(i) is called after the eager call of candidate i has completed;
// it returns false for a wrong result, which removes the candidate). Then K calls are captured into
// a graph; the graphs are replayed interleaved (candidate 0, 1, 2, ..., then again) and the fastest
// replay of each is kept, which cancels slow drifts of the GPU clock. K is chosen from the eager
// time of candidate 0 so that a replay lasts about target_ms. A candidate whose call throws, whose
// output is rejected or that cannot be captured gets kFailed. Candidate 0 is the call the solver
// makes today: if it fails, nothing is timed and every entry is kFailed, so the caller keeps it.
// Any CUDA error that is not specific to one candidate is thrown.
inline timing_t time_candidates(cudaStream_t stream,
                                const std::vector<candidate_t>& cands,
                                const options_t& o,
                                const std::function<bool(size_t)>& validate = nullptr)
{
  const auto t_begin = std::chrono::steady_clock::now();
  const size_t n     = cands.size();
  timing_t t;
  t.us.assign(n, kFailed);
  if (n == 0) { return t; }

  detail::check(cudaStreamSynchronize(stream),
                "stream error before the selection");  // surface earlier errors
  detail::event_guard_t g0, g1;
  detail::check(cudaEventCreate(&g0.e), "cudaEventCreate");
  detail::check(cudaEventCreate(&g1.e), "cudaEventCreate");
  const cudaEvent_t e0 = g0.e;
  const cudaEvent_t e1 = g1.e;

  std::vector<char> ok(n, 1);
  for (size_t i = 0; i < n; ++i) {
    try {
      cands[i].call(stream);
    } catch (const std::exception&) {
      ok[i] = 0;
      cudaGetLastError();  // a library error of this candidate must not leak into the solver's
                           // later checks
      continue;
    }
    detail::check(cudaStreamSynchronize(stream), "eager warm-up");
    if (validate) {
      try {
        if (!validate(i)) { ok[i] = 0; }
      } catch (const std::exception&) {
        ok[i] = 0;
        cudaGetLastError();
      }
    }
  }
  if (!ok[0]) {
    return t;
  }  // the shipped call itself failed: the environment is not usable for timing

  // eager time of candidate 0 -> K
  constexpr int kEager = 4;
  detail::check(cudaEventRecord(e0, stream), "event");
  for (int i = 0; i < kEager; ++i) {
    cands[0].call(stream);
  }
  detail::check(cudaEventRecord(e1, stream), "event");
  detail::check(cudaEventSynchronize(e1), "eager timing");
  float eager_ms = 0.f;
  detail::check(cudaEventElapsedTime(&eager_ms, e0, e1), "event time");
  const double eager_us = std::max(1.0, 1000.0 * eager_ms / kEager);
  const int k =
    std::clamp(static_cast<int>(std::ceil(1000.0 * o.target_ms / eager_us)), o.min_k, o.max_k);
  t.k = k;

  detail::graphs_guard_t gg(n);
  for (size_t i = 0; i < n; ++i) {
    if (!ok[i]) { continue; }
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
      cudaGetLastError();
      ok[i] = 0;
      continue;
    }
    try {
      for (int j = 0; j < k; ++j) {
        cands[i].call(stream);
      }
    } catch (const std::exception&) {
      ok[i] = 0;
    }
    cudaGraph_t g        = nullptr;
    const cudaError_t ec = cudaStreamEndCapture(stream, &g);  // always end the capture
    if (ec != cudaSuccess || !ok[i] || g == nullptr) {
      if (g != nullptr) { cudaGraphDestroy(g); }
      cudaGetLastError();
      ok[i] = 0;
      continue;
    }
    gg.graphs[i] = g;
    if (cudaGraphInstantiate(&gg.execs[i], g, 0) != cudaSuccess) {
      cudaGetLastError();
      gg.execs[i] = nullptr;
      ok[i]       = 0;
    }
  }
  if (!ok[0]) {  // the shipped call could not be captured: nothing comparable
    t.us.assign(n, kFailed);
    return t;
  }

  for (size_t i = 0; i < n; ++i) {
    if (ok[i]) { cudaGraphLaunch(gg.execs[i], stream); }  // warm replay
  }
  detail::check(cudaStreamSynchronize(stream), "warm replay");
  for (int rep = 0; rep < o.replays; ++rep) {
    for (size_t i = 0; i < n; ++i) {
      if (!ok[i]) { continue; }
      detail::check(cudaEventRecord(e0, stream), "event");
      detail::check(cudaGraphLaunch(gg.execs[i], stream), "replay");
      detail::check(cudaEventRecord(e1, stream), "event");
      detail::check(cudaEventSynchronize(e1), "replay timing");
      float ms = 0.f;
      detail::check(cudaEventElapsedTime(&ms, e0, e1), "event time");
      t.us[i] = std::min(t.us[i], 1000.0 * static_cast<double>(ms) / k);
    }
  }
  t.overhead_ms =
    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_begin).count();
  return t;
}

// Index of the candidate to use. The reference (index `shipped`) stays unless another candidate is
// at least `margin` (fraction) faster; among the faster ones the fastest wins. A failed reference
// is replaced by the fastest working candidate (cusparse_view.cu never passes one: it aborts the
// selection when the shipped call itself fails).
inline int decide(const timing_t& t, int shipped, double margin)
{
  const int n = static_cast<int>(t.us.size());
  int best    = -1;
  for (int i = 0; i < n; ++i) {
    if (std::isfinite(t.us[i]) && (best < 0 || t.us[i] < t.us[best])) { best = i; }
  }
  if (best < 0) { return shipped; }
  if (!std::isfinite(t.us[shipped])) { return best; }
  if (best != shipped && t.us[best] <= (1.0 - margin) * t.us[shipped]) { return best; }
  return shipped;
}

}  // namespace cuopt::mathematical_optimization::pdlp::spmv_select
