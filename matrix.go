package reedsolomon

import "errors"

// matrix is a dense row-major matrix over GF(2^8).
type matrix [][]byte

var errSingular = errors.New("reedsolomon: matrix is singular")

func newMatrix(rows, cols int) matrix {
	m := make(matrix, rows)
	buf := make([]byte, rows*cols)
	for r := range m {
		m[r] = buf[r*cols : (r+1)*cols : (r+1)*cols]
	}
	return m
}

// buildEncodingMatrix returns the n x k systematic encoding matrix:
// the k x k identity on top of an m x k Cauchy matrix.
//
// Cauchy entry (i, j) is 1 / (x_i + y_j) with x_i = k+i and y_j = j. Since the
// x's and y's are all distinct, every square submatrix of a Cauchy matrix is
// invertible, and consequently any k rows of [I; C] form an invertible
// matrix. That is exactly the property that lets us recover the data from
// any k surviving shards.
func buildEncodingMatrix(k, m int) matrix {
	enc := newMatrix(k+m, k)
	for i := range k {
		enc[i][i] = 1
	}
	for i := range m {
		for j := range k {
			enc[k+i][j] = galInv(byte(k+i) ^ byte(j))
		}
	}
	return enc
}

// invert returns the inverse of the square matrix m using Gauss-Jordan
// elimination. m is not modified.
func (m matrix) invert() (matrix, error) {
	n := len(m)
	// Work on the augmented matrix [m | I].
	work := newMatrix(n, 2*n)
	for r := range n {
		copy(work[r], m[r])
		work[r][n+r] = 1
	}

	for col := range n {
		// Find a pivot.
		pivot := -1
		for r := col; r < n; r++ {
			if work[r][col] != 0 {
				pivot = r
				break
			}
		}
		if pivot < 0 {
			return nil, errSingular
		}
		work[col], work[pivot] = work[pivot], work[col]

		// Scale the pivot row so the pivot becomes 1.
		if p := work[col][col]; p != 1 {
			inv := galInv(p)
			mulSlice(inv, work[col], work[col])
		}

		// Eliminate this column from every other row.
		for r := range n {
			if r != col && work[r][col] != 0 {
				mulSliceXor(work[r][col], work[col], work[r])
			}
		}
	}

	out := make(matrix, n)
	for r := range out {
		out[r] = work[r][n:]
	}
	return out, nil
}
