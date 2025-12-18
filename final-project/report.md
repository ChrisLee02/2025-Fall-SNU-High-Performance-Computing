# HPC Final project report 
**2021-18641 이하동**

#### Applied optimizations
1. CPU baseline to cuda porting
CPU 베이스라인 코드를 cuda로 옮기는 작업을 가장 먼저 실행하였습니다. cpu 베이스라인 코드의 로직을 그대로 cuda 커널로 옮긴 후 기존 뼈대 코드에 대해 빌드하여 실행하였을 때,
기존 cpu 베이스라인의 Throughput: 0.081154 (samples/sec) 에서 Throughput: 0.468119 (samples/sec)으로 성능 개선이 이뤄졌습니다.

2. Utilize 4 nodes
4개 노드에 대한 Data Parellelism을 적용, 주어진 샘플을 4등분하여 각 노드에서 처리하도록 하였습니다.
각 노드 내부에서는 Pipeline Parellelism을 적용, 레이어를 GPU마다 6개씩 담당하여 마이크로배치를 처리하도록 하였습니다.
메모리 할당을 제대로 관리하지 못해 Throughput: 7.053369 으로 성능 개선이 이뤄졌습니다.

3. Memory pool & pipeline parellelism
하나의 노드 내에서 마이크로배치를 쪼개고 event를 이용하여 파이프라이닝이 이뤄지게 하였습니다.
메모리를 private 멤버 변수로 주소를 저장하고, 생성자에서 CudaMalloc을 호출하게 하여 런타임 메모리 malloc/free가 일어나지 않게 하였습니다.
Throughput: 30.589227로 성능 개선이 이뤄졌습니다.

4. Profiling with Nsight System & Optimize MoE block
Nsight System을 이용하여 프로파일링한 결과, MoE block에서 런치된 커널이 대부분의 시간을 차지하는 것을 확인하였습니다.
CPU 코드를 거의 그대로 옮겨놨던 커널을 수정하여 행렬곱을 이용해 최적화된 형태의 커널로 변경하였고, Throughput: 140으로 성능 개선이 이뤄졌습니다.

5. Adjust Batch size
배치 사이즈와 마이크로배치 사이즈를 키웠고, 140 -> 667 -> 782, Throughput: 782로 성능 개선이 이뤄졌습니다.

6. 행렬곱 커널 최적화
기존에 사용하던 과제에서의 행렬곱 커널이 지나치게 경직되어 타일 사이즈의 튜닝이 불가능하고 프리페칭이 불가능하여, 이를 가능하게 행렬곱 커널을 다시 짰습니다.
Throughput: 1163으로 성능 개선이 이뤄졌습니다.

7. 보고서는 1163에서 마무리 지었으나, 이후 추가적인 최적화를 적용하여 최종 Throughput과는 약간의 차이가 있을 수 있습니다.

#### screenshots
![alt text](image.png)
![alt text](image-1.png)
![alt text](image-2.png)