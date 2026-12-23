# KernelForge seekhne ka sequence (Hinglish)

Har step mein pehle guess likho, phir run karo, phir compare karo. Guess galat nikla to wahi asli learning hai.

1. **CPU se shuru karo.** `kf_bench` ka CPU build chalao aur `qa/check.py` se verify karo. GPU ki zaroorat nahi. Samjho ki `matmul` ka `A[i,p]` flat array mein `i*K + p` par hota hai.
2. **Checker ko todo.** `qa/tests/test_check.py` kholo. Dekho ki galat stride ya swapped axes kaise pakde jaate hain. Agar tumhara check galat answer ko pass kar de, to wo check kisi kaam ka nahi.
3. **Thread se block tak.** Thread, warp (32 threads), block aur grid. Ek warp ke threads ek saath chalte hain, isliye memory access pattern sabse important hai.
4. **Transpose.** Naive mein read ya write mein se ek hamesha strided hota hai. Tiled version chhota tile shared memory mein laata hai. Phir padding dekho: 32 ki jagah 33 columns, taaki ek column ke elements alag banks mein jaayein.
5. **Matmul.** Wahi data baar-baar global memory se mat padho, tile ko shared memory mein reuse karo. 31x37x17 jaise odd shapes zaroor test karo, bugs kinaaron par hi milte hain.
6. **Reduce.** Har stage mein values aadhi hoti hain. Warp shuffle mein warp ke andar shared memory aur barrier ki zaroorat nahi padti. FP32 addition ka order badla to last digits badal sakte hain, ye bug nahi hai.
7. **Vector fusion.** Do kernels ko ek banao to beech wala buffer bach jaata hai. Fayda memory traffic ka hai, sirf launch count ka nahi.
8. **Measure karo.** Warmup, 30 samples, median, p95. Baseline same shape, same scope, same run ka hona chahiye.
9. **Kaaran saabit karo.** Time sirf "kitna" batata hai. "Kyun" ke liye `ncu` ya `nsys` chahiye.

Uske baad [experiments.md](experiments.md) ke 5 exercises karo aur [interview-questions.md](interview-questions.md) se revise karo.

**Rule:** jo khud measure nahi kiya, use resume ya interview mein apna number mat bolo.
