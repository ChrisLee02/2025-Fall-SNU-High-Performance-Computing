#pragma once

#include <cstddef>
#include <vector>
#include <string>
#include <memory>
#include <cstdio>
#include <cuda_runtime.h>

#define CHECK_CUDA(call)                                                 \
  do {                                                                   \
    cudaError_t status_ = call;                                          \
    if (status_ != cudaSuccess) {                                        \
      fprintf(stderr, "CUDA error (%s:%d): %s:%s\n", __FILE__, __LINE__, \
              cudaGetErrorName(status_), cudaGetErrorString(status_));   \
      exit(EXIT_FAILURE);                                                \
    }                                                                    \
  } while (0)

class ModelLoader;

class Tensor {
public:
    Tensor();
    Tensor(const std::vector<size_t>& shape);
    Tensor(const std::vector<size_t>& shape, float* data, bool copy = true);
    ~Tensor();
    
    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;

    size_t ndim() const { return shape_.size(); }
    const std::vector<size_t>& shape() const { return shape_; }
    size_t size() const { return size_; }
    size_t size(int dim) const;
    
    float* data() { return data_; }
    const float* data() const { return data_; }
    
    void reshape(const std::vector<size_t>& new_shape);
    Tensor view(const std::vector<size_t>& new_shape) const;
    
    static Tensor load_from_file(const std::string& filename, ModelLoader* loader = nullptr);
    
    // Helpers for MPI
    void to_host(std::vector<float>& buffer) const;
    void from_host(const std::vector<float>& buffer);

    void zero();

private:
    std::vector<size_t> shape_;
    size_t size_;
    float* data_;
    bool owns_data_;
    
    void allocate();
    void deallocate();
    size_t compute_size() const;
};

namespace tensor_ops {
    void matmul(const Tensor& a, const Tensor& b, Tensor& c);
    void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c);
    void add(const Tensor& a, const Tensor& b, Tensor& c);
    void add_scalar(const Tensor& a, float b, Tensor& c);
    void mul(const Tensor& a, const Tensor& b, Tensor& c);
    void mul_scalar(const Tensor& a, float b, Tensor& c);
    void silu(const Tensor& x, Tensor& y);
    void softmax(const Tensor& x, Tensor& y, int dim);
    void rms_norm(const Tensor& x, const Tensor& weight, float eps, Tensor& y);
    void apply_rotary_pos_emb(Tensor& q, Tensor& k, const Tensor& cos, const Tensor& sin);
    void compute_rope_embeddings(size_t head_dim, size_t max_seq_len, float theta, Tensor& cos, Tensor& sin);
    void repeat_kv(const Tensor& x, size_t n_rep, Tensor& y);
    void causal_conv1d(const Tensor& x, const Tensor& weight, const Tensor* bias, Tensor& y);
}