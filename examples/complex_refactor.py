"""Solve a frequency sweep with a fixed complex sparsity pattern."""
import numpy as np
from scipy.sparse import csc_matrix

from native_lu import splu


def main():
    a = csc_matrix([[2 + 1j, 1j], [-1, 3 - 1j]])
    b = np.array([1, 1j])
    with splu(a) as lu:
        for omega in (1, 2, 4):
            a.data[0] = 2 + omega * 1j
            lu.refactor(a.data)
            for op, matrix in (("N", a), ("T", a.T), ("H", a.conj().T)):
                x = lu.solve(b, trans=op)
                residual = np.linalg.norm(matrix @ x - b, np.inf)
                assert residual < 1e-12
                print(f"omega={omega} {op} x={x} residual={residual:.3g}")


if __name__ == "__main__":
    main()
