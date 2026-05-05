# Identification of Source Terms in the Ginzburg-Landau Equation from Final Data

Code repository for the inverse Ginzburg-Landau problem in 2D and 3D.

> Authors: Roberto Morales and Javier Ramírez-Ganga

## Codes

The codes are implemented in Python using [FEniCS](https://fenicsproject.org/). The numerical scheme uses an iterative method to identify a space-time dependent source term in the Ginzburg-Landau equation from final-time observations. The codes are available in [2D](/2D) and [3D](/3D).

## Manuscript

The preprint is available on arXiv: [arXiv:2511.07345](https://arxiv.org/abs/2511.07345)

## Abstract

In this article, we study an inverse problem consisting in the identification of a space-time dependent source term in the Ginzburg-Landau equation from final-time observations. We adopt a weak-solution framework and analyze Tikhonov's functional, deriving an explicit gradient formula via an adjoint system and proving its Lipschitz continuity. We then establish existence and uniqueness results for quasi-solutions, and validate the theory with numerical experiments based on iterative methods.
