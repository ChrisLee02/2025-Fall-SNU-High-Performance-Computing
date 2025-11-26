# HPC HW6 report 
**2021-18641 이하동**

#### 병렬화 방식  
- 여러 개의 GPU를 동시에 사용하는 멀티 GPU 행렬 곱 C = A × B (M×K, K×N)을 계산
- M(행) 방향을 기준으로 행렬을 분할하여, 각 GPU가 서로 다른 행 구간 [Mbegin[i], Mend[i])에 해당하는 부분 행렬을 담당하도록 함
- 각 GPU는 자신이 담당하는 A의 sub-matrix (subM × K)와 공통의 B (K × N)을 이용해 C의 부분 행렬 (subM × N)을 계산
- 커널(matmul_kernel)은 단일 GPU 버전과 동일한 구조의 타일링/마이크로 타일링을 사용
- 각 GPU마다 8개의 CUDA stream을 사용하여, H→D 복사, 커널 실행, D→H 복사를 하나의 스트림에 큐잉하여 파이프라이닝
- MPI를 활용하여 노드 4개에 A행렬을 행 기준으로 분할
- Scatter, Broadcast로 A와 B를 분산저장, Gather로 C 계산 결과를 0번 노드로 모음

#### 최적화를 위한 방법 및 고려사항 
##### M 차원 분할을 통한 작업 분배
- 전체 C를 node 개수만큼 균등하게 나눠 노드마다 연산량을 분배
- 로컬 C의 M(행) 차원을 num_devices 개수만큼 균등하게 나누어 각 GPU에게 연산량을 분배
- Mbegin[i], Mend[i]를 이용해 각 GPU의 담당 범위를 계산하고, 마지막 GPU는 나머지 행을 포함하도록 조정
- 행 기준 분할을 사용하면 A의 각 sub-matrix가 메모리 상에서 연속된 구간이 되므로, H→D 복사가 단순하고 효율적임

##### 스트림과 비동기 복사
- B는 처음에 각 GPU로 복사 (0번 스트림 사용)
- 각 GPU마다 8개의 스트림을 생성하여, A 부분 행렬 복사 → matmul_kernel 실행 → C 부분 행렬 복사를 하나의 스트림에 넣고.
- 마지막에 cudaDeviceSynchronize로 각 스트림별 작업 완료를 확인

##### 멀티 GPU 커널의 재사용
- matmul_kernel은 과제 5번에서 최적화한 커널과 동일한 구조를 사용
- TILE_SIZE = 64, MICRO_TILE_M = 8, MICRO_TILE_N = 4, float4를 이용한 벡터 로드, 공유 메모리 타일링, 마이크로 타일링 등을 그대로 사용하고, 멀티 GPU 확장은 호스트 코드에서만 처리
- 커널 최적화와 멀티 GPU 분산 로직을 분리함으로써, 코드 중복 없이 동일한 커널을 GPU 수만 늘려서 재사용
- B를 캐싱하는 것 역시 단일 CPU에서의 코드와 똑같이 활용

#### matmul.cu의 각 부분에 대한 설명 (CUDA API 리스팅 및 각 API 설명)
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
    - streams[i]에 대해 cudaStreamCreate를 호출하여 전용 스트림을 8개 생성

##### matmul
- 역할: 여러 GPU로 A, B, C를 분할·전송하고 커널을 실행시켜 전체 행렬 곱을 계산
- 흐름:
  - 모든 GPU에 대해서
    - cudaSetDevice(i)로 해당 GPU를 선택
    - B를 복사
    - cudaSetDevice(i)로 해당 GPU를 선택
    - A의 subM을 다시 8조각으로 나눠 업로드 - 커널 실행 - C의 subM을 다운로드하도록 스트림에 삽입하는 코드를 각 스트림에 대해 실행
  - 마지막으로 cudaDeviceSynchronize를 호출하여 과제에서 요구하는 타이밍 측정용 동기화 지점을 맞춤

##### matmul_finalize
- 역할: 모든 GPU에서 사용한 디바이스 메모리 및 스트림을 해제
- 흐름:
  - 모든 GPU에 대해서
    - cudaSetDevice(i)로 해당 디바이스를 선택
    - a_d[i], b_d[i], c_d[i]가 유효하다면 cudaFree를 호출하여 메모리 해제
    - streams[i]에 대해 cudaStreamDestroy를 호출하여 스트림 파괴

#### 주요 cuda api
- cudaGetDeviceCount(int* count)
  - 시스템에 장착된 CUDA GPU의 개수를 반환한다.
  - 멀티 GPU 프로그램에서 가장 먼저 호출하여 사용 가능한 디바이스 수를 확인한다.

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
  
- cudaDeviceSynchronize()
  - 현재 선택된 GPU(device)에서 실행 중인 모든 스트림의 작업이 끝날 때까지 대기.


#### 최적화 방식을 정리 및, 각각에 대한 성능 실험 결과. 
- 커널 최적화 및 멀티 GPU에 대한 실험은 과제5에서 확인하였으므로 생략
- 노드에 대해 확장이 제대로 이루어지는지 확인하기 위해 run.sh의 node 인자를 1부터 늘려가며 테스트함.

1개 노드
![alt text](image-4.png)

2개 노드
![alt text](image-1.png)

3개 노드
![alt text](image-2.png)

MPI 통신 오버헤드가 병렬화로부터 오는 이점을 다 잡아먹어버림.
따라서 최종 제출 코드에서는 MPI 관련 코드를 모두 제거한 후 제출하였음.