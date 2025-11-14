# HPC HW5 report 
**2021-18641 이하동**

## problem 1
#### 병렬화 방식  
- 단일 GPU 상에서 CUDA를 이용해 행렬 곱 C = A × B (M×K, K×N)을 계산
- 2차원 블록 구조 하에서 공유 메모리로 A, B를 가져온 뒤 블록의 스레드가 행렬곱을 누적
- 타일링 및 각 스레드가 마이크로 타일을을 담당하도록 구현하였다
- 타일을 fetch하는 코드에서 float4 자료형을 이용하여 load를 병렬화

#### 최적화를 위한 방법 및 고려사항 
##### 공유 메모리 타일링
- A_Tile, B_Tile에 32×32 크기의 서브 블록을 공유 메모리에 로드한다.
- 동일 타일 내에서 여러 번 재사용되는 데이터를 글로벌 메모리에서 매번 읽지 않고 공유 메모리에서 읽어, 글로벌 메모리 대역폭 사용량을 줄인다.

##### 마이크로 타일링(레지스터 블로킹)
- 각 스레드가 C의 4×8 원소(accum[4][8])를 레지스터에 유지하면서 계산한다.
- 동일한 A_Tile, B_Tile 값을 사용해 여러 C 원소를 한 번에 업데이트하여, 레지스터 재사용성을 극대화하고 연산당 메모리 접근 비율을 줄였다.
- 각 스레드가 32개의 C 원소를 담당하므로 32×32 전체 타일을 32개의 스레드로 채울 수 있으며, 1 warp가 32 스레드로 구성되므로 효율적이다.

##### 벡터화된 글로벌 메모리 접근 (float4)
- 글로벌 메모리에서 A, B를 로드할 때 float4 형태로 4개 원소를 한 번에 읽고 쓴다.
- 하나의 스레드가 4개 연속된 열을 담당하게 하여 coalesced access를 유도한다.

##### 루프 언롤링
- 내부 내용이 단순한 루프에 대해서, 루프를 언롤링하는 것이 더 효율적
- #pragma unroll을 사용하여 루프 오버헤드를 줄이고 컴파일러가 레지스터 및 연산 스케줄링을 더 잘 할 수 있게 한다.

##### 타일 크기와 스레드 구성 선택
- TILE_SIZE = 32, MICRO_TILE_M = 4, MICRO_TILE_N = 8로 설정하여
- 스레드 수: 32 (1 warp)
- 각 스레드의 작업량: 32개의 C 요소

##### 메모리 복사
- B 행렬의 경우 일반적으로 상수 배열인 경우가 많으며 (AI의 경우 weight) 따라서 1회만 fetch 후 재사용
- A 행렬도 재사용하면 속도가 빨라지나, 일반적인 AI 추론 상황에서 바뀌는 경우가 많기에 재사용하지 않음.

#### matmul_single.cu의 각 부분에 대한 설명 (CUDA API 리스팅 및 각 API 설명)
##### matmul initialize
- 역할: CUDA 디바이스를 확인하고, 단일 GPU에서 사용할 디바이스 메모리를 할당한다.
- 흐름:
    - cudaGetDeviceCount로 사용 가능한 GPU 수를 확인한다.
    - 하나 이상의 GPU가 존재하는지 검사하고, 없으면 프로그램을 종료한다.
    - a_d, b_d, c_d에 대해 cudaMalloc으로 각각 M×K, K×N, M×N 크기의 디바이스 메모리를 할당한다.
    - B 캐시 포인터와 차원 정보를 초기화한다.

##### matmul
- 역할: 단일 GPU에서 matmul_kernel을 호출하고, 호스트와 디바이스 간 데이터를 전송한다.
- 흐름:
    - cached_B_ptr, cached_B_K, cached_B_N을 이용하여 이전 호출과 B, K, N이 동일한지 확인한다.
    - need_upload_B가 참일 때만 B를 디바이스로 복사하고, 그렇지 않을 때는 기존 디바이스 B 버퍼를 재사용한다.
    - A 전체를 매 호출마다 cudaMemcpy를 통해 a_d로 복사한다. (H→D)
    - need_upload_B일 경우, B 전체를 b_d로 복사한다. (H→D)
    - blockDim, gridDim을 설정한 뒤 matmul_kernel을 런치한다.
    - cudaDeviceSynchronize로 커널 종료를 기다린 후, c_d에서 C로 결과를 복사한다. (D→H)
##### matmul finalize
- 역할: 디바이스에서 사용한 메모리를 해제한다.
- 흐름:
    - cudaFree(a_d), cudaFree(b_d), cudaFree(c_d)를 호출하여 디바이스 메모리를 반환한다.

##### matmul_single.cu에서 사용한 주요 CUDA API와 설명
- cudaGetDeviceCount
    - 시스템에 장착된 CUDA 지원 GPU의 개수를 가져온다.
- cudaMalloc
    - 지정한 크기만큼 디바이스 메모리를 할당하고, 디바이스 포인터를 반환한다.
- cudaMemcpy
    - 호스트와 디바이스 간 또는 디바이스 간 메모리 복사를 수행한다.
    - cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost 등의 방향 플래그를 사용한다.
- cudaDeviceSynchronize
    - 현재 디바이스에서 실행 중인 모든 작업(커널, 비동기 복사 등)이 완료될 때까지 호스트를 블록한다.
- cudaFree
    - cudaMalloc으로 할당한 디바이스 메모리를 해제한다.

#### OpenCL에 비해 CUDA의 장점 1문장, CUDA에 비해 OpenCL의 장점 1문장 
- OpenCL에 비한 CUDA의 장점: NVIDIA GPU에 특화된 생태계와 라이브러리, 비교적 단순한 API와 툴체인 덕분에 고성능 최적화를 빠르게 구현하고 디버깅하기 쉽다.
- CUDA에 비한 OpenCL의 장점: 특정 벤더에 종속되지 않고 다양한 GPU 및 CPU, 기타 가속기에서 동일한 코드 기반으로 실행 가능하므로, 이식성과 하드웨어 선택의 자유도가 높다.

#### 최적화 방식을 정리 및, 각각에 대한 성능 실험 결과. 
- 공유 메모리 타일링, 마이크로 타일링, 글로벌 메모리의 벡터접근, 루프 언롤링 등의 최적화를 적용
- 타일 크기에 대한 성능 실험  
16 * 16
![alt text](image.png)
32 * 32
![alt text](image-1.png)
64 * 64
![alt text](image-2.png)
72 * 72
![alt text](image-3.png)

64 * 64에서 최적의 성능을 가짐
- 마이크로 타일에 대한 성능 실험
2 * 2
![alt text](image-4.png)
4 * 4
![alt text](image-5.png)
8 * 8 
![alt text](image-6.png)
4 * 8
![alt text](image-8.png)
8 * 4
![alt text](image-7.png)

타일 크기 64 * 64에 대해, 8 * 4의 마이크로 타일이 최적의 성능을 가짐.

- 벡터 접근의 경우 그 결과가 명백하여 생략
- 루프 언롤링을 일괄적으로 주석처리하였음에도 성능 저하는 미비 (4727 GFLOPS)

## problem 2
#### 병렬화 방식  
- 여러 개의 GPU를 동시에 사용하는 멀티 GPU 행렬 곱 C = A × B (M×K, K×N)을 계산
- M(행) 방향을 기준으로 행렬을 분할하여, 각 GPU가 서로 다른 행 구간 [Mbegin[i], Mend[i])에 해당하는 부분 행렬을 담당하도록 함
- 각 GPU는 자신이 담당하는 A의 sub-matrix (subM × K)와 공통의 B (K × N)을 이용해 C의 부분 행렬 (subM × N)을 계산
- 커널(matmul_kernel)은 단일 GPU 버전과 동일한 구조의 타일링/마이크로 타일링을 사용
- 각 GPU마다 하나의 CUDA stream을 사용하여, H→D 복사, 커널 실행, D→H 복사를 같은 스트림에 비동기로 큐잉하고, 서로 다른 GPU의 스트림은 병렬로 실행

#### 최적화를 위한 방법 및 고려사항 
##### M 차원 분할을 통한 작업 분배
- 전체 C의 M(행) 차원을 num_devices 개수만큼 균등하게 나누어 각 GPU에게 연산량을 분배
- Mbegin[i], Mend[i]를 이용해 각 GPU의 담당 범위를 계산하고, 마지막 GPU는 나머지 행을 포함하도록 조정
- 행 기준 분할을 사용하면 A의 각 sub-matrix가 메모리 상에서 연속된 구간이 되므로, H→D 복사가 단순하고 효율적임

##### 스트림과 비동기 복사
- 각 GPU마다 streams[i]를 생성하여, A 부분 행렬 복사 → (필요 시) B 복사 → matmul_kernel 실행 → C 부분 행렬 복사를 같은 스트림에 비동기로 enqueue
- cudaMemcpyAsync를 사용해 H→D/D→H 복사와 커널 실행을 스트림 내 순서만 보장하고, 서로 다른 GPU 간에는 병렬로 진행될 수 있도록 구성
- 마지막에 cudaStreamSynchronize로 각 스트림별 작업 완료를 확인하고, cudaDeviceSynchronize로 과제에서 요구하는 타이밍 측정용 동기화를 수행

##### 단일 GPU 커널의 재사용
- matmul_kernel은 problem 1에서 최적화한 커널과 동일한 구조를 사용
- TILE_SIZE = 64, MICRO_TILE_M = 8, MICRO_TILE_N = 4, float4를 이용한 벡터 로드, 공유 메모리 타일링, 마이크로 타일링 등을 그대로 사용하고, 멀티 GPU 확장은 호스트 코드에서만 처리
- 커널 최적화와 멀티 GPU 분산 로직을 분리함으로써, 코드 중복 없이 동일한 커널을 GPU 수만 늘려서 재사용
- B를 캐싱하는 것 역시 단일 CPU에서의 코드와 똑같이 활용

#### matmul_multi.cu의 각 부분에 대한 설명 (CUDA API 리스팅 및 각 API 설명)
##### matmul_initialize
- 역할: 멀티 GPU 환경을 초기화하고, 각 GPU에 필요한 디바이스 메모리와 스트림을 생성
- 흐름:
  - cudaGetDeviceCount로 사용 가능한 GPU 개수(num_devices)를 확인
  - GPU 개수가 1개 이상인지 확인하고, 0개면 프로그램 종료
  - 모든 GPU에 대해서
    - Mbegin[i] = (M / num_devices) * i, Mend[i] = (M / num_devices) * (i + 1) 으로 M 차원의 분할 구간 설정 (마지막 GPU는 Mend[num_devices - 1] = M 으로 보정)
    - cudaSetDevice(i)로 현재 디바이스를 지정
    - 해당 GPU가 담당하는 subM = Mend[i] - Mbegin[i]에 맞춰
      - a_d[i]에 subM × K 크기의 디바이스 메모리 할당 (cudaMalloc)
      - b_d[i]에 K × N 크기의 디바이스 메모리 할당
      - c_d[i]에 subM × N 크기의 디바이스 메모리 할당
    - streams[i]에 대해 cudaStreamCreate를 호출하여 전용 스트림 생성
  - cached_B 관련 변수(cached_B_ptr, cached_B_K, cached_B_N)를 초기화

##### matmul
- 역할: 여러 GPU로 A, B, C를 분할·전송하고 커널을 실행시켜 전체 행렬 곱을 계산
- 흐름:
  - need_upload_B를 계산하여 B를 새로 업로드해야 하는지 확인
    - cached_B_ptr, cached_B_K, cached_B_N과 현재 B, K, N을 비교
  - 모든 GPU에 대해서
    - cudaSetDevice(i)로 해당 GPU를 선택
    - A + Mbegin[i] * K 부터 (Mend[i] - Mbegin[i]) * K 개의 요소를 a_d[i]로 cudaMemcpyAsync로 복사 (H→D)
    - need_upload_B가 참이면, B 전체(K × N)를 b_d[i]로 cudaMemcpyAsync로 복사 (H→D)
    - cudaSetDevice(i)로 해당 GPU를 선택
    - blockDim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y), gridDim((N + TILE_SIZE - 1) / TILE_SIZE, ((Mend[i] - Mbegin[i]) + TILE_SIZE - 1) / TILE_SIZE)을 설정
    - matmul_kernel을 streams[i]에서 런치하여, 각 GPU가 자신의 subM × N 부분을 계산
    - cudaSetDevice(i)로 해당 GPU를 선택
    - c_d[i]에서 C + Mbegin[i] * N 위치로 (Mend[i] - Mbegin[i]) × N 만큼 cudaMemcpyAsync로 복사 (D→H)
  - need_upload_B가 참인 경우, cached_B_ptr, cached_B_K, cached_B_N을 현재 B, K, N으로 업데이트
  - 각 GPU에 대해 cudaStreamSynchronize(streams[i])를 호출하여 해당 스트림의 복사/커널 작업이 모두 끝났는지 확인
  - 마지막으로 cudaDeviceSynchronize를 호출하여 과제에서 요구하는 타이밍 측정용 동기화 지점을 맞춤

##### matmul_finalize
- 역할: 모든 GPU에서 사용한 디바이스 메모리 및 스트림을 해제
- 흐름:
  - 모든 GPU에 대해서
    - cudaSetDevice(i)로 해당 디바이스를 선택
    - a_d[i], b_d[i], c_d[i]가 유효하다면 cudaFree를 호출하여 메모리 해제
    - streams[i]에 대해 cudaStreamDestroy를 호출하여 스트림 파괴

##### matmul_single.cu에서 사용한 주요 CUDA API와 설명
- cudaGetDeviceCount(int* count)
  - 시스템에 장착된 CUDA GPU의 개수를 반환한다.
  - 멀티 GPU 프로그램에서 가장 먼저 호출하여 사용 가능한 디바이스 수를 확인한다.

- cudaGetDeviceProperties(cudaDeviceProp* prop, int device)
  - 특정 device ID의 GPU 이름, SM 개수, shared memory 용량 등 하드웨어 정보를 조회한다.

- cudaSetDevice(int device)
  - 현재 스레드가 명령을 내릴 대상 GPU를 설정한다.
  - 여러 GPU를 사용할 때는 모든 메모리 할당·복사·커널 실행 전에 반드시 호출해야 한다.

- cudaMalloc(void** devPtr, size_t size)
  - GPU 글로벌 메모리에 size 바이트만큼 공간을 할당하고 devPtr에 주소를 저장한다.
  - matmul_multi에서는 각 GPU의 a_d[i], b_d[i], c_d[i]를 분리하여 할당하는 데 사용한다.

- cudaFree(void* devPtr)
  - cudaMalloc으로 할당된 메모리를 해제한다.

- cudaStreamCreate(cudaStream_t* stream)
  - 비동기 작업을 실행하기 위한 스트림을 생성한다.
  - 멀티 GPU에서는 GPU당 하나씩 별도의 스트림을 만들어 독립적으로 H→D 복사와 커널 실행을 진행한다.

- cudaStreamDestroy(cudaStream_t stream)
  - 생성된 스트림을 파괴한다.

- cudaMemcpyAsync(void* dst, const void* src, size_t size, cudaMemcpyKind kind, cudaStream_t stream)
  - 스트림에서 비동기 메모리 복사를 수행한다.
  - H↔D 또는 D↔D 복사를 수행하며, 해당 스트림 내에서는 순차적이지만 다른 스트림과는 병렬적으로 수행될 수 있다.
  - matmul_multi에서는 각 GPU가 A 부분, B 전체, C 부분을 독립적으로 복사하는 데 사용한다.

- cudaStreamSynchronize(cudaStream_t stream)
  - 해당 스트림에서 제출된 모든 작업(복사 + 커널)이 종료될 때까지 호스트를 block한다.
  - 멀티 GPU에서는 각 GPU당 하나씩 있는 스트림을 동기화하여, 해당 GPU의 계산이 끝났는지 확인한다.

- cudaDeviceSynchronize()
  - 현재 선택된 GPU(device)에서 실행 중인 모든 스트림의 작업이 끝날 때까지 대기.
  
#### 최적화 방식을 정리 및, 각각에 대한 성능 실험 결과. 
- 커널 최적화의 경우 single과 동일하게 진행하였으므로 생략
- GPU를 수평확장한 것이 제대로 되었는지 확인하기 위해 single에서와 동일한 커널 (약 4800 GFLOPS)에 대해 GPU 개수를 1~4로 바꿔가며 multi에서의 성능을 측정하였음.

![alt text](image-12.png)
![alt text](image-11.png)
![alt text](image-10.png)
![alt text](image-9.png)

FLOPS가 선형적으로 증가, GPU 단위의 수평확장 병렬화가 성공적임을 확인하였다.