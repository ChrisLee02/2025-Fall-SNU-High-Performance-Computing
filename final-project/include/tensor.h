#pragma once

#include <cstddef>
#include <vector>
#include <string>
#include <memory>
#include <cuda_runtime.h>

/* Macro for checking CUDA errors */
#define CHECK_CUDA(call)                                                 \
  do {                                                                   \
    cudaError_t status_ = call;                                          \
    if (status_ != cudaSuccess) {                                        \
      fprintf(stderr, "CUDA error (%s:%d): %s:%s\n", __FILE__, __LINE__, \
              cudaGetErrorName(status_), cudaGetErrorString(status_));   \
      exit(EXIT_FAILURE);                                                \
    }                                                                    \
  } while (0)


// Forward declaration
class ModelLoader;

class Tensor {
public:
    // Constructors
    Tensor();
    Tensor(const std::vector<size_t>& shape, int device_id = 0);
    Tensor(const std::vector<size_t>& shape, float* data, bool copy = true, int device_id = 0);
    ~Tensor();
    
    // Copy constructor and assignment
    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);
    
    // Move constructor and assignment
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;

    // Shape operations
    size_t ndim() const { return shape_.size(); }
    const std::vector<size_t>& shape() const { return shape_; }
    size_t size() const { return size_; }
    size_t size(int dim) const;
    int device_id() const { return device_id_; }
    
    // Data access
    float* data() { return data_; }
    const float* data() const { return data_; }
    float& operator[](size_t idx) { return data_[idx]; }
    const float& operator[](size_t idx) const { return data_[idx]; }
    
    // Element access
    float& at(size_t i);
    float& at(size_t i, size_t j);
    float& at(size_t i, size_t j, size_t k);
    float& at(size_t i, size_t j, size_t k, size_t l);
    
    const float& at(size_t i) const;
    const float& at(size_t i, size_t j) const;
    const float& at(size_t i, size_t j, size_t k) const;
    const float& at(size_t i, size_t j, size_t k, size_t l) const;
    
    // Reshape
    void reshape(const std::vector<size_t>& new_shape);
    Tensor view(const std::vector<size_t>& new_shape) const;
    
    // IO operations
    static Tensor load_from_file(const std::string& filename, int device_id = 0, ModelLoader* loader = nullptr);
    void save_to_file(const std::string& filename) const;
    
    // Tensor operations
    Tensor transpose(int dim0, int dim1) const;
    Tensor slice(int dim, size_t start, size_t end) const;
    Tensor copy() const;
    
    // Fill operations
    void fill(float value);
    void zero();
    void ones();
    
    // Device transfer
    Tensor to(int new_device_id, cudaStream_t stream = 0) const;

private:
    std::vector<size_t> shape_;
    size_t size_;
    float* data_;
    bool owns_data_;
    int device_id_;
    
    void allocate();
    void deallocate();
    size_t compute_size() const;
    size_t compute_stride(int dim) const;
};

void tensor_copy_peer(Tensor& dst, const Tensor& src, cudaStream_t stream = 0);

// Tensor operations
namespace tensor_ops {
    // Matrix operations
    void moe_grouped_matmul_transposed(const float* A_packed,
                                             float** B_ptrs,
                                             float* C_packed,
                                             const int* expert_offsets,
                                             const int* expert_counts,
                                             int topk_total,
                                             int K,
                                             int N,
                                             cudaStream_t stream);
    void moe_grouped_double_fused_gate_up(const float* A_packed,
                               float** B_gate_ptrs,   
                               float** B_up_ptrs,     
                               float* C_packed,       
                               const int* expert_offsets,
                               const int* expert_counts,
                               int topk_total,
                               int K,
                               int N,
                               cudaStream_t stream);
    void mlp_fused_gate_up(const Tensor& x,
                           const Tensor& w1, 
                           const Tensor& w3, 
                           Tensor& y, 
                           cudaStream_t stream);
    void matmul(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream = 0);
    void run_fused_short_conv(const Tensor& in_proj, 
                              const Tensor& conv_weight, 
                              const Tensor* conv_bias, 
                              Tensor& out, 
                              int kernel_size, 
                              cudaStream_t stream = 0);
    void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream = 0); // c = a @ b^T
    
    // Element-wise operations
    void add(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream = 0);
    void add_scalar(const Tensor& a, float b, Tensor& c, cudaStream_t stream = 0);
    void mul(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream = 0);
    void mul_scalar(const Tensor& a, float b, Tensor& c, cudaStream_t stream = 0);
    
    // Activation functions
    void silu(const Tensor& x, Tensor& y, cudaStream_t stream = 0); // SiLU(x) = x * sigmoid(x)
    void sigmoid(const Tensor& x, Tensor& y, cudaStream_t stream = 0);
    void softmax(const Tensor& x, Tensor& y, int dim, cudaStream_t stream = 0);
    
    // Normalization
    void rms_norm(const Tensor& x, const Tensor& weight, float eps, Tensor& y, cudaStream_t stream = 0);
    
    // RoPE (Rotary Position Embedding)
    void apply_rotary_pos_emb(Tensor& q, Tensor& k, const Tensor& cos, const Tensor& sin, cudaStream_t stream = 0);
    void compute_rope_embeddings(size_t head_dim, size_t max_seq_len, float theta, 
                                 Tensor& cos, Tensor& sin, cudaStream_t stream = 0);
    
    // Layout helpers
    void transpose_bsh_to_bhs(const Tensor& src, Tensor& dst, cudaStream_t stream = 0);
    void transpose_bshd_to_bhsd(const Tensor& src, Tensor& dst, cudaStream_t stream = 0);
    
    // Repeat KV for GQA (Grouped Query Attention)
    void repeat_kv(const Tensor& x, size_t n_rep, Tensor& y, cudaStream_t stream = 0);
    
    // Convolution
    void causal_conv1d(const Tensor& x, const Tensor& weight, const Tensor* bias,
                       Tensor& y, cudaStream_t stream = 0);
}
