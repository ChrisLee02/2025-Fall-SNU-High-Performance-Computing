#include <cuda_runtime.h>
#include <mpi.h>

#include "model.h"
#include <iostream>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <vector>
#include <cstring>
#include <cmath>
#include <unistd.h>

static int num_samples = 1;
static bool run_validation = false;
static bool run_warmup = false;

double get_time() {
  struct timespec tv;
  clock_gettime(CLOCK_MONOTONIC, &tv);

  return tv.tv_sec + tv.tv_nsec * 1e-9;
}

// Helper function to read int32 from file
int32_t read_int32(std::ifstream& file) {
    int32_t value;
    file.read(reinterpret_cast<char*>(&value), sizeof(int32_t));
    return value;
}

// Helper function to read float from file
float read_float(std::ifstream& file) {
    float value;
    file.read(reinterpret_cast<char*>(&value), sizeof(float));
    return value;
}

// Helper function to write int32 to file
void write_int32(std::ofstream& file, int32_t value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(int32_t));
}

// Helper function to write float to file
void write_float(std::ofstream& file, float value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(float));
}

void print_help() {
  int mpi_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  if (mpi_rank == 0) {
    fprintf(stdout,
            " Usage: ./main  [-n 'num_samples'] [-v] [-w] [-h]\n");
    fprintf(stdout, " Options:\n");
    fprintf(stdout, "  -n: Number of input samples (default: 1)\n");
    fprintf(stdout, "  -v: Enable validation (default: OFF)\n");
    fprintf(stdout, "  -w: Enable warm-up (default: OFF)\n");
    fprintf(stdout, "  -h: Print manual and options (default: OFF)\n");
  }
}

void parse_args(int argc, char **argv) {
  int args;
  while ((args = getopt(argc, argv, "n:vwh")) != -1) {
    switch (args) {
      case 'n': num_samples = atoi(optarg); break;
      case 'v': run_validation = true; break;
      case 'w': run_warmup = true; break;
      case 'h':
        print_help();
        exit(0);
        break;
      default:
        print_help();
        exit(0);
        break;
    }
  }
  
  int mpi_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  if (mpi_rank == 0) {
    fprintf(stdout, "\n=============================================\n");
    fprintf(stdout, " Model: LFM2-8B-A1B\n");
    fprintf(stdout, "---------------------------------------------\n");
    fprintf(stdout, " Validation: %s\n", run_validation ? "ON" : "OFF");
    fprintf(stdout, " Warm-up: %s\n", run_warmup ? "ON" : "OFF");
    fprintf(stdout, " Number of samples: %d\n", num_samples);
    fprintf(stdout, "=============================================\n\n");
  }
}

int main(int argc, char* argv[]) {
    int mpi_rank, mpi_size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    parse_args(argc, argv);
    
    // Configuration
    std::string model_file = "/mnt/ramdisk/model.bin";
    std::string input_file = "data/inputs.bin";
    std::string output_file = "data/outputs.bin";
    
    int *inputs = nullptr;
    float *outputs = nullptr;
    int32_t total_samples = 0;
    int32_t seq_length = 0;


    if (mpi_rank == 0) fprintf(stdout, "Initializing inputs and outputs...");

    std::ifstream infile(input_file, std::ios::binary);
    if (!infile) {
        fprintf(stderr, "Failed to open input file: %s\n", input_file.c_str());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    total_samples = read_int32(infile);
    seq_length = read_int32(infile);
    
    if (mpi_rank == 0) {
        fprintf(stdout, "Done!\n");
        fprintf(stdout, "Input file info:\n");
        fprintf(stdout, "  Total samples: %d\n", total_samples);
        fprintf(stdout, "  Sequence length: %d\n", seq_length);
        fprintf(stdout, "  Processing samples: %d\n", num_samples);
        fprintf(stdout, "\n");
    }

    // devide io range from node 0 to 3
    int node_samples = (num_samples / mpi_size);
    
    int node_start = mpi_rank * node_samples;
    int node_end;
    
    if (mpi_rank == mpi_size - 1) {
        node_end = num_samples;
    } else {
        node_end = (mpi_rank + 1) * node_samples;
    }
    node_samples = node_end - node_start;
    
    
    if (node_samples == 0) {
        MPI_Finalize();
        return 0;
    }
    
    
    cudaMallocHost(&inputs, (node_end - node_start) * seq_length * sizeof(int));
    // outputs -> will be gathered to node 0's outputs    
    CHECK_CUDA(cudaMallocHost(&outputs, num_samples * VOCAB_SIZE * sizeof(float)));

    // Load inputs
    long long header_offset = 2 * sizeof(int32_t);
    infile.seekg(header_offset + (long long)node_start * seq_length * sizeof(int32_t), std::ios::beg);
    for (int i = 0; i < node_samples; i++) {
        std::vector<int32_t> temp_input(seq_length);
        infile.read(reinterpret_cast<char*>(temp_input.data()), seq_length * sizeof(int32_t));
        
        if (!infile && i < num_samples - 1) {
            fprintf(stderr, "Warning: Could only read %d samples\n", i);
            break;
        }
        
        // Copy to pinned memory buffer
        for (int j = 0; j < seq_length; j++) {
            inputs[i * seq_length + j] = static_cast<int>(temp_input[j]);
        }
    }
    
    infile.close();


    // Load model
    if (mpi_rank == 0) fprintf(stdout, "Loading model from %s...", model_file.c_str());
    LFM2Model model(model_file, mpi_rank);

    /* Warm-up */
    if (run_warmup) {
        if(mpi_rank == 0) {
            fprintf(stdout, "Warming up...");
        }

        MPI_Barrier(MPI_COMM_WORLD);

        for (int i = 0; i < 2; ++i) {
            model.forward(inputs, outputs, node_samples, seq_length);
        }

        for (int d = 0; d < 4; ++d) {
            cudaSetDevice(d);
            cudaDeviceSynchronize();
        }

        MPI_Barrier(MPI_COMM_WORLD);
        
        if(mpi_rank == 0) {
            fprintf(stdout, "Done!\n\n");
        }
    }

    ////////////////////////////////////////////////////////////////////
    // MODEL COMPUTATION                                              //
    ////////////////////////////////////////////////////////////////////

    double st = 0.0, et = 0.0;

    if (mpi_rank == 0) {
        fprintf(stdout, "Generating...");
        fflush(stdout);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    if (mpi_rank == 0) st = get_time();

    /* Call the main computation */
    
    
    /* for(int i = 0; i < node_samples; i+=MAX_BATCH_SIZE) {
        model.forward(&inputs[i * seq_length], &outputs[i * VOCAB_SIZE], 
                      MAX_BATCH_SIZE, seq_length);
    }
    for(int i = 0; i<4; i++) {
        cudaSetDevice(i);
        CHECK_CUDA(cudaDeviceSynchronize());
    } */
    model.forward(inputs, outputs, node_samples, seq_length);
    

    // Gather results to rank 0
    const int send_count = node_samples * VOCAB_SIZE;
    if (mpi_rank == 0) {
        MPI_Gather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                   outputs, send_count, MPI_FLOAT,
                   0, MPI_COMM_WORLD);
    } else {
        MPI_Gather(outputs, send_count, MPI_FLOAT,
                   nullptr, 0, MPI_DATATYPE_NULL,
                   0, MPI_COMM_WORLD);
    }
    
    MPI_Barrier(MPI_COMM_WORLD);

    if (mpi_rank == 0) {
        et = get_time();
        /* Print the result */
        fprintf(stdout, "Done!\n");
        fprintf(stdout, "Elapsed time: %lf (sec)\n", et - st);
        fprintf(stdout, "Throughput: %lf (samples/sec)\n\n", 
                num_samples / (et - st));
    }

    ////////////////////////////////////////////////////////////////////
    // FINALIZATION                                                   //
    ////////////////////////////////////////////////////////////////////

    if (mpi_rank == 0) {
        /* Save outputs */
        fprintf(stdout, "Saving outputs to %s...", output_file.c_str());
        std::ofstream outfile(output_file, std::ios::binary);
        write_int32(outfile, num_samples);
        write_int32(outfile, VOCAB_SIZE);
        outfile.write(reinterpret_cast<const char*>(outputs), num_samples * VOCAB_SIZE * sizeof(float));
        outfile.close();
        fprintf(stdout, "Done!\n");

        if (run_validation) {
            std::string answer_file = "data/answers.bin";
            std::ifstream ansfile(answer_file, std::ios::binary);

            std::cout << "=" << std::string(58, '=') << std::endl;
            std::cout << "Validating against reference answers..." << std::endl;
            std::cout << "=" << std::string(58, '=') << std::endl;
            std::cout << std::endl;
        
            // Read answer file header
            int32_t ans_num_samples = read_int32(ansfile);
            int32_t ans_vocab_size = read_int32(ansfile);
        
            // Reopen outputs.bin to read for comparison
            std::ifstream outfile_read(output_file, std::ios::binary);
            int32_t out_num_samples = read_int32(outfile_read);
            (void)read_int32(outfile_read); // out_vocab_size - not used
        
            int num_compare = std::min(num_samples, std::min(ans_num_samples, out_num_samples));
            std::cout << "Comparing " << num_compare << " samples..." << std::endl;
            std::cout << "Threshold: 1e-3" << std::endl;
        
            const float THRESHOLD = 1e-3f;
            int total_values = 0;
            int mismatches = 0;

            int top1_matches = 0;
            int first_mismatch_idx = -1;
            float first_mismatch_output = 0.0f;
            float first_mismatch_answer = 0.0f;
            
            for (int sample_idx = 0; sample_idx < num_compare; sample_idx++) {
                std::vector<float> output_logits(VOCAB_SIZE);
                std::vector<float> answer_logits(VOCAB_SIZE);
                
                // Read logits from both files
                for (size_t i = 0; i < VOCAB_SIZE; i++) {
                    output_logits[i] = read_float(outfile_read);
                }
                
                for (int32_t i = 0; i < ans_vocab_size; i++) {
                    if (i < static_cast<int32_t>(VOCAB_SIZE)) {
                        answer_logits[i] = read_float(ansfile);
                    } else {
                        read_float(ansfile); // Skip extra values
                    }
                }
                
                // Compare values
                for (size_t i = 0; i < VOCAB_SIZE; i++) {
                    float diff = std::abs(output_logits[i] - answer_logits[i]);
                    total_values++;
                    
                    if (diff > THRESHOLD) {
                        if (first_mismatch_idx == -1) {
                            first_mismatch_idx = sample_idx * VOCAB_SIZE + i;
                            first_mismatch_output = output_logits[i];
                            first_mismatch_answer = answer_logits[i];
                        }
                        mismatches++;
                    }
                }
                
                // Check top-1 prediction
                int top1_output = std::max_element(output_logits.begin(), output_logits.end()) - output_logits.begin();
                int top1_answer = std::max_element(answer_logits.begin(), answer_logits.end()) - answer_logits.begin();
                
                if (top1_output == top1_answer) {
                    top1_matches++;
                }
            }
            
            outfile_read.close();
            ansfile.close();
            
            std::cout << std::endl;
            
            // Print top-1 accuracy
            float top1_accuracy = (float)top1_matches / num_compare * 100.0f;
            std::cout << "Top-1 Prediction Accuracy: " << top1_accuracy << "% " 
                      << "(" << top1_matches << "/" << num_compare << ")" << std::endl;
            
            // Final verdict
            if (mismatches == 0) {
                fprintf(stdout, "VALID\n");
            } else {
                fprintf(stdout, "INVALID\n");
                if (first_mismatch_idx != -1) {
                    int sample_num = first_mismatch_idx / VOCAB_SIZE;
                    int vocab_idx = first_mismatch_idx % VOCAB_SIZE;
                    fprintf(stdout, "First mismatch at sample[%d], vocab[%d] "
                            "(output[%d]=%.6f <-> answer[%d]=%.6f)\n",
                            sample_num, vocab_idx, first_mismatch_idx, first_mismatch_output,
                            first_mismatch_idx, first_mismatch_answer);
                }
                fprintf(stdout, "Total mismatches: %d/%d\n", mismatches, total_values);
            }
        }

    // Free pinned memory on all ranks
    CHECK_CUDA(cudaFreeHost(inputs));
    CHECK_CUDA(cudaFreeHost(outputs));
    }

    /* MPI Finalization */
    MPI_Finalize();
    return 0;
}
