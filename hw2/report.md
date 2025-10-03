# HPC HW2 report 
**2021-18641 이하동**

## problem 1
srun -p class1 -N 1 lscpu로 계산 노드의 cpu 정보를 가져옴.

**a)**  
Intel(R) Xeon(R) Silver 4216 CPU

**b)**  
2

**c)**  
base clock frequency: 2.10GHz
boost clock frequency: 3.20GHz
- 일반적인 작업에 대해 모든 코어에 대한 최소 frequency를 안정적으로 보장하기 위해 base clock frequency를 정의하고, 일시적으로 부하가 큰 상황에 대해 추가 발열과 전력을 감수한 채로 더 높은 퍼포먼스를 제공하기 위해 boost clock frequency를 정의.
- 큰 부하가 주어졌으며 동시에 충분한 전력 및 냉각이 제공되는 상태일 때 boost clock frequency로 동작한다.

**d)**  
\# of Physical cores = Cores per socket = 16  
\# of Logical cores = Cores per socket * Threads per core = 16 * 2  = 32 

CPU의 FP32 theoretical peak performance은 FP32 연산 유닛에 대한 것이고, 이는 물리 코어 단위로 존재하기 때문이다. 

**e)**  
- Intel 공식 홈페이지에 따르면 a)의 cpu에서 코어 당 AVX512 FMA 유닛은 1개이다.
- AVX512 FMA 유닛의 벡터 폭이 512bit이므로, 한 번에 16개의 FP32 데이터를 처리한다.
- FMA instruction은 a*b+c를 한 단위로 처리한다. (2 FLOPs/instruction) 

따라서 하나의 코어가 한 clock cycle에 처리하는 FP32 연산량은
1 * 16 * 2 = 32 FLOPs (FLOPs/cycle)

**f)**  
2개의 소켓, 소켓 당 16개의 core, core 당 32 FLOPs/cycle, base clock frequency = 2.10GHz 이므로

2 * 16 * 32 * 2.10 GFLOPS = 2150.4 GFLOPS 

## problem 2

#### 병렬화 방식


#### 스레드 개수에 따른 성능 측정


#### 이론적 peak performance과의 비교 및 개선방안


