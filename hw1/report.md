## problem 1.1
**a)**  
stdio.h -> /usr/include/stdio.h, 875 Lines
![alt text](image.png)
math.h -> /usr/include/math.h, 1341 Lines
![alt text](image-1.png)

**b)**  
![alt text](image-2.png)
![alt text](image-3.png)
![alt text](image-4.png)

**c)**  
scanf, printf, sqrt 의 실제 구현은 전처리 결과에 포함되지 않는다.
실제 구현은 외부 바이너리 파일(libc, libm 등)에 존재하며, 전처리 단계에서는 함수들의 선언부만이 포함된다. 
실제 구현은 preprocess가 아닌 linking 단계에서 결합된다.

## problem 1.2
![alt text](image-5.png)
**a)**  
gcc -c sqrt.c
-c 옵션은 컴파일까지만 수행하고 링크하지 않아서 sqrt.o라는 오브젝트 파일이 생성된다.

> "-c  Compile or assemble the source files, but do not link. The linking stage simply is not done. The ultimate output is in the form of an object file for each source file."

**b)**  
파일 형식:ELF 64-bit LSB relocatable, x86-64, version 1 (SYSV), not stripped  
(ELF relocatable object 파일 형식으로 생성됨.)  
방법: file sqrt.o를 이용

## problem 1.3
**a)**  
math.h에 선언된 sqrt 함수의 실제 구현은 libm 바이너리에 포함됨.  
이를 명시적으로 gcc의 인자로 포함시키지 않아 링크 단계에서 sqrt의 구현부를 찾지 못하여 에러가 발생함.  
해결방법은 -lm으로 libm을 명시적으로 링킹

**b)**  
![alt text](image-7.png)

## problem 2.1
**a)**  

**b)**  

**c)**  

**d)**  
