# Final Project — Orthogonalizing 4 Vectors

## Objective
Extended the Modified Gram-Schmidt algorithm using MPI in Python to orthonormalize 
four distributed vectors. Rank 0 prints out the norms and dot products of the vectors are modifief Gram-Schmidt in
order to verify ortho-normality.
The code works for 3 or 4 initial vectors by changing the list "vectors" in main.

## Results

**1 Process**
```bash
mpiexec -n 1 python orthogonalize.py
```
- Norms: 1.000000, 1.000000, 1.000000, 1.000000
- Dot products: 2.60e-17, -4.34e-18, 7.46e-17, -1.81e-16, 5.29e-17, -2.17e-18
- Global vector length: N = 165

**3 Processes**
```bash
mpiexec -n 3 python orthogonalize.py
```
- Norms: 1.000000, 1.000000, 1.000000, 1.000000
- Dot products: -2.08e-17, 1.04e-17, 3.47e-18, 1.60e-16, -3.47e-18, 6.94e-18
- Global vector length: N = 377

**5 Processes**
```bash
mpiexec -n 5 python orthogonalize.py
```
- Norms: 1.000000, 1.000000, 1.000000, 1.000000
- Dot products: 8.67e-17, 4.94e-17, 1.21e-17, 4.16e-17, -1.17e-17, 6.94e-18
- Global vector length: N = 664

## Conclusion
The algorithm successfully produces an orthonormal basis for all three configurations. The norms are equal to 1 and all pairwise dot products are approximately zero, confirming orthonormality.