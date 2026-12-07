//go:build !amd64 || purego

package reedsolomon

const hasAVX2 = false

func mulAddAVX2(tables []byte, inputs [][]byte, out []byte, off, n int) {
	panic("reedsolomon: AVX2 kernel not available")
}
