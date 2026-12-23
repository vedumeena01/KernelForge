# KernelForge ke T4 results kaise samjhein

[Case study](../docs/KernelForge_T4_Profile.pdf) · [Measurements](../docs/T4_RESULTS.md) · [CUDA code](../src/gpu.cu)

## 1. Kernel time 43% kam hua, total time sirf 4–9% kyun?

4,194,304 FP32 numbers ka sum nikalna tha. Forward run mein tree reduction ne 393.616 µs liye aur warp shuffles ne 223.968 µs. Speedup ke liye purana time naye time se divide karo. Time saved ke liye difference ko purane time se divide karo.

- Speedup = 393.616 / 223.968 ≈ 1.76×
- Time saved = (393.616 − 223.968) / 393.616 ≈ 43.1%
- Transfers ke saath total = 3.768 ms se 3.618 ms, yaani lagbhag 4% kam. Reverse order mein 8.9% kam.

Input GPU par bhejne mein hi lagbhag 3.35 ms lage. Nsight Systems ke alag trace mein host-to-device copy ka share 93.9% tha. Ye recorded GPU activities ka share hai. Agar input pehle se GPU par ho to kitna farak padega, iska alag benchmark karna hoga.

**Code mein dekho** — `partial<false>` shared memory mein partial sums rakhta hai. 256-thread block ke liye 1 initial barrier aur 8 reduction barriers hain. `partial<true>` mein warp ke threads shuffle se values exchange karte hain. Har warp ka ek partial sum shared memory mein jaata hai. Ek block barrier ke baad pehla warp final sum banata hai. Nsight Compute mein pehle launch ka instruction count 55.2% kam tha. Ye poore program ki timing ka percentage nahi hai.

## 2. Tile mein ek extra column kyun dala?

32 × 32 tile ke ek column ko jab threads saath padhte hain, successive addresses ka stride 32 floats hota hai. Is layout mein alag threads ek hi shared-memory bank ko access karte hain. 33 columns allocate karne se row stride badalta hai. Logical output shape wahi rehti hai.

2,049 × 2,047 input par shared-memory bank conflict counter 4,061,248 se 0 hua. Padded kernel unpadded tile ke comparison mein 1.92× tha. Naive kernel phir bhi thoda tez tha. Agar isi input aur GPU ke liye in teen options mein se choose karna ho, to naive choose karo. Kisi aur shape ke liye pehle measure karo.

## 3. Fused vector kernel ko kab choose karoge?

Unfused version pehle `tmp = 2a` banata hai, phir `tmp + b`. Fused version ek hi launch mein `2a + b` karta hai. Trace mein 10 iterations ke liye 20 launches se 10 reh gaye. GPU computation tez hui, lekin measured total time 1.6–3.4% badha. Application ke liye final decision se pehle representative workload par repeat karo.

## 4. Verification ka scope kya hai?

245 CUDA checks mein 186 positive cases, 56 invalid-input checks aur 3 behavior checks the. Compute Sanitizer ke 52 runs ka matlab 13 variants × 4 tools hai. Har variant ka ek small shape tha. Nsight Compute aur Nsight Systems ne saat-saat cases cover kiye. Matrix multiplication ke liye is capture mein profiler data nahi hai.

Project root mein `python scripts/verify_t4.py` se saved measurements cross-check karo. Phir bina notes ke ek speedup calculate karo, ek slower result samjhao aur batao ki agla experiment kya hoga.
