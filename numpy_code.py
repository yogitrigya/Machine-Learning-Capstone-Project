import numpy as np

print("=== Array Initialization ===")
vec = np.arange(1, 6)
grid = np.arange(1, 7).reshape(2, 3)
print("Vector:", vec)
print("2D Grid:\n", grid)
print("Zero Matrix:\n", np.zeros((2, 3), dtype=int))
print("Identity-filled Ones:\n", np.ones((2, 2), dtype=int))
print("Stepped Range:", np.arange(0, 10, 2))
print("Linear Grid:", np.linspace(0, 1, 5))

print("\n=== Indexing Operations ===")
print("Initial element:", vec[0])
print("Row 1, Col 2 item:", grid[1][2])

print("\n=== Slicing Operations ===")
print("Subset [1:4]:", vec[1:4])
print("Top row:", grid[0])
print("Middle column:", grid[:, 1])

print("\n=== Broadcasting Mechanics ===")
row_vec = np.array([1, 2, 3])
scalar_val = 2
print("Scalar shift:", row_vec + scalar_val)
col_vec = np.array([10, 20, 30])[:, np.newaxis]
print("2D Broadcast:\n", col_vec + row_vec)

print("\n=== Statistical Summaries ===")
metrics = np.array([10, 20, 30, 40, 50])
print("Average:", metrics.mean())
print("Median:", np.median(metrics))
print("Std Dev:", metrics.std())
print("Total:", metrics.sum())
print("Maximum:", metrics.max())
print("Minimum:", metrics.min())

print("\n=== Linear Algebra Operations ===")
left_mat = np.array([[1, 2], [3, 4]])
right_mat = np.array([[5, 6], [7, 8]])
print("Addition:\n", np.add(left_mat, right_mat))
print("Hadamard Product:\n", np.multiply(left_mat, right_mat))
print("Matrix Product:\n", left_mat @ right_mat)
print("Transposed:\n", np.transpose(left_mat))
print("Matrix Inverse:\n", np.linalg.inv(left_mat))
print("Determinant:", round(np.linalg.det(left_mat), 4))

print("\nNumPy module tasks completed.")
